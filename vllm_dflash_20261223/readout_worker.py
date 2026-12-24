import json
from pathlib import Path

import torch
from vllm.v1.worker.gpu_worker import Worker

from steady_worker import mark


class ReadoutWorker(Worker):
    def init_device(self):
        super().init_device()
        from vllm.v1.worker.gpu.spec_decode.dflash import speculator

        spec = speculator.DFlashSpeculator
        capture = spec.capture
        generate = spec._generate_draft
        sample = spec.sample_draft
        propose = spec.propose
        dispatch = speculator.dispatch_cg_and_sync_dp
        trace = Path('paths.jsonl').open('x')
        pending = []
        shapes = {}
        current = {}
        prefix_manager = None

        def sample_rows(model, hidden_states, *args, **kwargs):
            if torch.cuda.is_current_stream_capturing():
                width = kwargs['num_steps']
                assert len(hidden_states) % width == 0
                count = len(hidden_states) // width
                arm = 'prefix' if model.query_cudagraph_manager is prefix_manager else (
                    'wide' if model.num_draft_steps == 7 else 'thin')
                shapes[arm, count] = (model.num_draft_steps, width)
            return sample(model, hidden_states, *args, **kwargs)

        def prefix(model, num_reqs, num_tokens, metadata, slots, across_dp, mode):
            assert model.num_draft_steps == 7 and num_tokens == num_reqs * 8
            states = model._run_model(num_tokens, metadata, slots, across_dp, mode)

            def first_three(buffer):
                return buffer[:num_reqs * 7].view(num_reqs, 7)[:, :3].reshape(-1)

            hidden = states[first_three(model.sample_indices)]
            tokens = model.sample_draft(
                hidden, first_three(model.sample_pos) - 1, first_three(model.sample_idx_mapping),
                model.temperature, model.seeds, model._sample_cols[3][:num_reqs * 3],
                model.draft_logits, num_steps=3)
            model.draft_tokens[:num_reqs, :3] = tokens.view(num_reqs, 3)

        def capture_all(model):
            nonlocal prefix_manager
            assert model.draft_block_steps == [3, 7] and not model.sample_from_anchor
            capture(model)
            original = model.query_cudagraph_manager
            prefix_manager = speculator.DFlashCudaGraphManager(
                model.vllm_config, model.device, original.cudagraph_mode, decode_query_lens={8: 64})
            try:
                model.query_cudagraph_manager = prefix_manager
                spec._generate_draft = prefix
                capture(model)
            finally:
                spec._generate_draft = generate
                model.query_cudagraph_manager = original
            with Path('shapes.json').open('w') as output:
                json.dump({f'{arm}:{size}': values for (arm, size), values in shapes.items()}, output)

        def record(manager, num_reqs, num_tokens, *args, **kwargs):
            desc, sync = dispatch(manager, num_reqs, num_tokens, *args, **kwargs)
            if current:
                arm = current['arm']
                assert desc.cg_mode.name == 'FULL' and (manager is prefix_manager) == (arm == 'prefix')
                backbone, head = shapes[arm, desc.num_reqs]
                assert num_tokens == (backbone + 1) * num_reqs
                current.update(mode=desc.cg_mode.name, padded=desc.num_reqs, backbone=backbone, head=head)
            return desc, sync

        def flush():
            if any('marks' in entry for entry in pending):
                torch.cuda.synchronize()
            for entry in pending:
                if 'marks' in entry:
                    start, end = entry.pop('marks')
                    entry['ms'] = start.elapsed_time(end)
                print(json.dumps(entry), file=trace)
            trace.flush()
            pending.clear()

        def control(model, input_batch, *args, **kwargs):
            if kwargs.get('dummy_run') or kwargs.get('is_profile') or not input_batch.num_reqs:
                return propose(model, input_batch, *args, **kwargs)
            label = input_batch.req_ids[0].split('-')[1]
            if label == 'flush':
                flush()
            arm = label.partition('_')[0]
            if arm not in ('wide', 'prefix', 'thin'):
                return propose(model, input_batch, *args, **kwargs)
            count = int(input_batch.num_reqs)
            planned = int(kwargs['num_speculative_tokens'])
            assert planned in (0, 3) and count <= 64
            assert all(name.startswith(f'cmpl-{label}-') for name in input_batch.req_ids[:count])
            current.update(label=label, arm=arm, count=count, planned=planned,
                           verified=int(input_batch.num_draft_tokens), prefill=int(input_batch.is_prefilling_np[:count].sum()))
            original = model.query_cudagraph_manager
            steps = model.draft_block_steps
            if arm != 'thin':
                model.draft_block_steps = [7]
            if arm == 'prefix':
                model.query_cudagraph_manager = prefix_manager
            try:
                timed = '_diag' in label
                if timed:
                    start = mark()
                result = propose(model, input_batch, *args, **kwargs)
                if timed:
                    current['marks'] = start, mark()
                assert ('head' in current) == bool(planned)
                pending.append(current.copy())
                return result
            finally:
                model.draft_block_steps = steps
                model.query_cudagraph_manager = original
                current.clear()

        spec.capture = capture_all
        spec.sample_draft = sample_rows
        speculator.dispatch_cg_and_sync_dp = record
        spec.propose = control
