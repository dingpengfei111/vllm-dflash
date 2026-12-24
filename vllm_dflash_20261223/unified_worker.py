from collections import Counter
import copy
import json
from pathlib import Path

import torch
from vllm.config.compilation import CUDAGraphMode
from vllm.v1.worker.gpu import model_runner
from vllm.v1.worker.gpu.spec_decode.dflash import speculator
from vllm.v1.worker.gpu_worker import Worker

from fixed_readout import configure_fixed, install
from joint_worker import enable_legacy
from steady_worker import mark


def capture_views(model, width, capture, views):
    assert model.num_speculative_steps == 7 and model.draft_block_steps == [7]
    assert not model.speculative_config.narrow_dflash_draft_block
    assert model.dp_size == 1 and not model.sample_from_anchor and model.draft_watermarker is None
    views['full' if width == 7 else 'wide'] = model
    capture(model)
    if width == 7:
        return
    slim = copy.copy(model)
    slim.num_speculative_steps = width
    slim.num_query_per_req = width + 1
    slim.draft_block_steps = [width]
    slim._sample_cols = {width: torch.arange(width, dtype=torch.int32, device=model.device).repeat(model.max_num_reqs)}
    slim._set_num_draft_steps(width)
    slim.draft_tokens = model.draft_tokens[:, :width]
    slim.init_cudagraph_manager(CUDAGraphMode.FULL_DECODE_ONLY)
    views['narrow'] = slim
    capture(slim)
    prefix = copy.copy(model)
    assert install(prefix, configure_fixed)
    prefix.init_cudagraph_manager(CUDAGraphMode.FULL_DECODE_ONLY)
    views['prefix'] = prefix
    capture(prefix)
    assert len({id(view.query_cudagraph_manager) for view in views.values()}) == 3
    for view in views.values():
        assert view.model is model.model and view.block_tables is model.block_tables
        assert view.draft_tokens.data_ptr() == model.draft_tokens.data_ptr()


class UnifiedWorker(Worker):
    def load_model(self, **kwargs):
        super().load_model(**kwargs)
        self.calls = Counter()
        enable_legacy(self.calls)

    def init_device(self):
        super().init_device()
        width = self.vllm_config.additional_config['budget']
        assert (width == 0) == (self.vllm_config.speculative_config is None)
        spec = speculator.DFlashSpeculator
        capture, propose, sample_draft = spec.capture, spec.propose, spec.sample_draft
        dispatch = speculator.dispatch_cg_and_sync_dp
        runner = model_runner.GPUModelRunner
        execute, sample = runner.execute_model, runner.sample
        views, shapes, row, pending = {}, {}, {}, []

        def record_shape(model, hidden_states, *args, **kwargs):
            if torch.cuda.is_current_stream_capturing():
                arm = next(name for name, view in views.items() if view is model)
                head = kwargs['num_steps']
                assert len(hidden_states) % head == 0
                shapes[f'{arm}:{len(hidden_states) // head}'] = [model.num_draft_steps, head]
            return sample_draft(model, hidden_states, *args, **kwargs)

        def capture_all(model):
            capture_views(model, width, capture, views)
            assert shapes and all(view.query_cudagraph_manager.graphs for view in views.values())

        def record_dispatch(manager, count, tokens, *args, **kwargs):
            desc, sync = dispatch(manager, count, tokens, *args, **kwargs)
            if row:
                assert desc.cg_mode.name == 'FULL' and manager is views[row['arm']].query_cudagraph_manager
                backbone, head = shapes[f"{row['arm']}:{desc.num_reqs}"]
                assert tokens == (backbone + 1) * count
                row.update(backbone=backbone, head=head, padded=desc.num_reqs)
            return desc, sync

        def flush():
            torch.cuda.synchronize()
            for entry in pending:
                for part in ('target', 'sample', 'draft'):
                    if part in entry:
                        start, finish = entry.pop(part)
                        entry[part + '_ms'] = start.elapsed_time(finish)
            assert pending and self.calls
            Path('execution.json').write_text(json.dumps(dict(shapes=shapes, steps=pending, budget=width,
                                                            kernel_calls=sum(self.calls.values()))))
            pending.clear()

        def observe(model, scheduler_output, *args, **kwargs):
            row.clear()
            scheduled = scheduler_output.num_scheduled_tokens
            first = next(iter(scheduled), '')
            if pending and first.startswith('cmpl-flush-'):
                flush()
            if not first.startswith(('cmpl-test_', 'cmpl-diag_', 'cmpl-prime_')):
                return execute(model, scheduler_output, *args, **kwargs)
            label = first.split('-')[1]
            assert all(name.startswith('cmpl-' + label + '-') for name in scheduled)
            row.update(label=label, arm=label.split('_')[1], count=len(scheduled), timed=label.startswith('diag_'))
            if row['timed']:
                start = mark()
            result = execute(model, scheduler_output, *args, **kwargs)
            if row['timed']:
                row['target'] = start, mark()
            return result

        def inspect_sample(model, hidden_states, input_batch, *args, **kwargs):
            if not row:
                return sample(model, hidden_states, input_batch, *args, **kwargs)
            assert input_batch.num_reqs == row['count']
            row.update(verified=int(input_batch.num_draft_tokens),
                       prefill=int(input_batch.is_prefilling_np[:input_batch.num_reqs].sum()))
            if row['timed']:
                start = mark()
            result = sample(model, hidden_states, input_batch, *args, **kwargs)
            if row['timed']:
                row['sample'] = start, mark()
            if not width:
                pending.append(row.copy())
            return result

        def route(model, input_batch, *args, **kwargs):
            if not row or kwargs.get('dummy_run') or kwargs.get('is_profile'):
                return propose(model, input_batch, *args, **kwargs)
            planned = int(kwargs['num_speculative_tokens'])
            assert planned in (0, width) and model is self.model_runner.speculator
            active = views[row['arm']]
            row['planned'] = planned
            if row['timed']:
                start = mark()
            propose(active, input_batch, *args, **kwargs)
            if row['timed']:
                row['draft'] = start, mark()
            assert ('head' in row) == bool(planned)
            pending.append(row.copy())
            return model.draft_tokens[:input_batch.num_reqs]

        runner.execute_model, runner.sample = observe, inspect_sample
        if width:
            spec.capture, spec.propose, spec.sample_draft = capture_all, route, record_shape
            speculator.dispatch_cg_and_sync_dp = record_dispatch
