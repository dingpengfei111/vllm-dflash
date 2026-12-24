import json
from pathlib import Path

import torch
from vllm.v1.worker.gpu_worker import Worker

from fixed_readout import install, project


def configure_probe(model, width, columns):
    native, propose = model._generate_draft, model.propose
    run_model = model._run_model
    output = Path('candidates.jsonl').open('x', buffering=1)
    buffer = torch.empty((model.max_num_reqs, 4, width), dtype=model.draft_tokens.dtype, device=model.device)
    events, active = {}, {}
    order = ('wide', 'prefix', 'prefix', 'wide')

    def generate(num_reqs, *args, **kwargs):
        if not torch.cuda.is_current_stream_capturing():
            return native(num_reqs, *args, **kwargs)
        assert model.num_draft_steps == 7 and not kwargs
        marks = []

        def mark():
            event = torch.cuda.Event(enable_timing=True, external=True)
            event.record()
            marks.append(event)

        mark()
        states = run_model(*args)
        mark()
        method = ('get_draft_top_tokens' if model.draft_logits is None and model.use_local_argmax_reduction
                  else 'compute_draft_logits')
        head = getattr(model, method)

        def timed_head(hidden, *params, **options):
            assert len(hidden) == num_reqs * (width if arm == 'prefix' else 7)
            mark()
            logits = head(hidden, *params, **options)
            mark()
            return logits

        model._run_model = lambda *unused: states
        setattr(model, method, timed_head)
        try:
            for index, arm in enumerate(order):
                mark()
                if arm == 'wide':
                    native(num_reqs, *args)
                else:
                    project(model, width, columns, states, num_reqs)
                mark()
                buffer[:num_reqs, index].copy_(model.draft_tokens[:num_reqs, :width])
            model.draft_tokens[:num_reqs, :width].copy_(buffer[:num_reqs, 2])
        finally:
            del model._run_model
            delattr(model, method)
        assert len(marks) == 18
        events[num_reqs] = marks
        active['head'] = method

    def capture():
        manager = model.query_cudagraph_manager
        replay = manager.run_fullgraph

        def record(desc):
            active['padded'] = desc.num_reqs
            return replay(desc)

        original_capture()
        manager.run_fullgraph = record
        Path('capture.json').write_text(json.dumps(dict(width=width, buckets=sorted(events), order=order,
                                                        head=active['head'])))

    def inspect(input_batch, *args, **kwargs):
        active.pop('padded', None)
        result = propose(input_batch, *args, **kwargs)
        count = input_batch.num_reqs
        if kwargs.get('dummy_run') or kwargs.get('is_profile') or not count or not kwargs.get('num_speculative_tokens'):
            return result
        assert kwargs['num_speculative_tokens'] == width and model.num_draft_steps == 7
        padded = active['padded']
        assert count <= padded
        marks = events[padded]
        candidates = buffer[:count].cpu().tolist()
        times = []
        for index in range(4):
            start, gathered, projected, end = marks[2 + index * 4:6 + index * 4]
            times.append([start.elapsed_time(gathered), gathered.elapsed_time(projected),
                          projected.elapsed_time(end), start.elapsed_time(end)])
        print(json.dumps(dict(ids=list(input_batch.req_ids[:count]), slots=input_batch.idx_mapping_np[:count].tolist(),
                              prefill=input_batch.is_prefilling_np[:count].tolist(), padded=padded,
                              backbone_ms=marks[0].elapsed_time(marks[1]), times=times, candidates=candidates)), file=output)
        return result

    original_capture = model.capture
    model.capture, model._generate_draft, model.propose = capture, generate, inspect


class ProbeWorker(Worker):
    def init_device(self):
        super().init_device()
        if not install(self.model_runner.speculator, configure_probe):
            raise RuntimeError('Expected a fixed-width DFlash speculator')
