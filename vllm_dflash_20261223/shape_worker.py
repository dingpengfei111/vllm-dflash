import json
from pathlib import Path
from statistics import median

import torch
import torch.nn.functional as functional
from vllm.v1.worker.gpu_worker import Worker

from fixed_readout import configure_fixed, install
from readout_probe_worker import configure_probe


TARGETS = (64, 80, 96, 112, 120, 128)


def padded_head(head, hidden, target, *args, **kwargs):
    size = hidden.shape[0]
    if target == size:
        return head(hidden, *args, **kwargs)
    extended = functional.pad(hidden, (0, 0, 0, target - size))
    return head(extended, *args, **kwargs)[:size]


def scan(model, width):
    from vllm.model_executor.determinism import batch_invariant as backend

    assert width == 3 and model.dtype == torch.bfloat16
    grid = model.vllm_config.compilation_config.decode_cudagraph_capture_request_sizes
    sizes = [count * width for count in grid if count <= 64]
    extra = {1, 16, 32, 47, 49, 63, 64, 65, 80, 96, 112, 120, 127, 128, 129, 160, 224, 256, 257, 280, 448}
    pairs = [(size, size) for size in sorted(set(sizes) | extra)]
    pairs.extend((size, target) for size in sizes for target in TARGETS if target > size)
    generator = torch.Generator(device=model.device).manual_seed(20261224)
    hidden = torch.randn(448, model.hidden_size, device=model.device, dtype=model.dtype, generator=generator)
    head = model.compute_draft_logits
    dispatch = {}
    kernel = backend.matmul_kernel_persistent
    original = kernel.run

    def observe(*args, **kwargs):
        rows, vocab, inner = args[4:7]
        if inner == 4096 and vocab == 151936:
            fields = ('BLOCK_SIZE_M', 'BLOCK_SIZE_N', 'BLOCK_SIZE_K', 'num_warps', 'num_stages', 'SEGMENTS')
            dispatch[str(rows)] = {name: kwargs[name] for name in fields}
        return original(*args, **kwargs)

    records = []
    stream = torch.cuda.Stream(device=model.device)
    stream.wait_stream(torch.cuda.current_stream())
    kernel.run = observe
    try:
        with torch.cuda.stream(stream):
            reference = head(hidden, 0)
            assert reference.shape == (448, 151936)
            for repeat, cases in enumerate((pairs, pairs[::-1])):
                for size, target in cases:
                    source = hidden[:size]
                    padded_head(head, source, target, 0)
                    graph = torch.cuda.CUDAGraph()
                    with torch.cuda.graph(graph, stream=stream):
                        output = padded_head(head, source, target, 0)
                    graph.replay()
                    assert torch.equal(output, reference[:size]), (size, target)
                    stamps = [torch.cuda.Event(enable_timing=True) for _ in range(10)]
                    for index, stamp in enumerate(stamps):
                        if index:
                            graph.replay()
                        stamp.record()
                    stamps[-1].synchronize()
                    times = [start.elapsed_time(stop) for start, stop in zip(stamps, stamps[1:])]
                    records.append(dict(size=size, target=target, repeat=repeat, ms=times))
                    del output, graph
    finally:
        kernel.run = original
    assert set(dispatch) == {str(target) for size, target in pairs}, list(dispatch)
    routes = {}
    for size in sizes:
        options = [target for source, target in pairs if source == size]
        costs = {target: [median(row['ms']) for row in records if row['size'] == size and row['target'] == target]
                 for target in options}
        eligible = [target for target in options if all(new < 0.95 * old for new, old in zip(
            costs[target], costs[size], strict=True))]
        best = min(eligible, key=lambda target: sum(costs[target]), default=size)
        routes[str(size)] = best
    Path('scan.json').write_text(json.dumps(dict(records=records, dispatch=dispatch, routes=routes)))
    return routes


def attach(model, width, routes):
    sample = model.sample_draft
    head = model.compute_draft_logits
    projecting = False

    def select(*args, **kwargs):
        nonlocal projecting
        projecting = kwargs.get('num_steps') == width
        try:
            return sample(*args, **kwargs)
        finally:
            projecting = False

    def compute(hidden, *args, **kwargs):
        size = len(hidden)
        target = routes.get(str(size), size) if projecting else size
        if torch.cuda.is_current_stream_capturing() and projecting:
            observed[str(size)] = target
        return padded_head(head, hidden, target, *args, **kwargs)

    observed = {}
    model.sample_draft = select
    model.compute_draft_logits = compute
    return observed


def configure(model, width, columns, diagnostic):
    assert width == 3
    if diagnostic:
        configure_probe(model, width, columns)
    else:
        configure_fixed(model, width, columns)
    original = model.capture

    def capture():
        routes = scan(model, width) if diagnostic else model.vllm_config.additional_config['prefix_rows']
        assert all(int(size) <= target and (target == int(size) or target in TARGETS)
                   for size, target in routes.items())
        observed = attach(model, width, routes)
        if diagnostic:
            generate = model._generate_draft
            project_head = model.compute_draft_logits

            def probe(*args, **kwargs):
                try:
                    return generate(*args, **kwargs)
                finally:
                    model.compute_draft_logits = project_head

            model._generate_draft = probe
        original()
        assert observed == routes, (observed, routes)
        Path('projected.json').write_text(json.dumps(observed))

    model.capture = capture


class ShapeWorker(Worker):
    diagnostic = False

    def init_device(self):
        super().init_device()
        if not install(self.model_runner.speculator,
                       lambda model, width, columns: configure(model, width, columns, self.diagnostic)):
            raise RuntimeError('Expected a fixed DFlash schedule')


class ShapeProbeWorker(ShapeWorker):
    diagnostic = True
