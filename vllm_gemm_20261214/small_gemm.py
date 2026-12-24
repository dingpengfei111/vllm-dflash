import json
from statistics import median

import torch
import triton
import triton.language as tl

from common import now, save

SHAPES = ((6144, 4096), (4096, 4096), (24576, 4096), (4096, 12288), (151936, 4096))
CANDIDATES = [(16, 64, 1, 3), (16, 128, 1, 4), (16, 128, 2, 4),
              (32, 64, 2, 4), (32, 128, 2, 4), (32, 128, 4, 4),
              (64, 64, 4, 4), (64, 128, 4, 3), (128, 64, 4, 4)]


@triton.jit
def skinny_kernel(inputs, weights, outputs, rows, width: tl.constexpr, depth: tl.constexpr,
                  columns: tl.constexpr, block_k: tl.constexpr):
    row_ids = tl.arange(0, 16)
    col_ids = tl.program_id(0) * columns + tl.arange(0, columns)
    offsets = tl.arange(0, block_k)
    input_ptrs = inputs + tl.where(row_ids < rows, row_ids, 0)[:, None] * depth + offsets[None, :]
    weight_ptrs = weights + col_ids[None, :] * depth + offsets[:, None]
    accumulator = tl.zeros((16, columns), dtype=tl.float32)
    for step in range(depth // block_k):
        activations = tl.load(input_ptrs + step * block_k)
        values = tl.load(weight_ptrs + step * block_k)
        accumulator = tl.dot(activations, values, accumulator)
    output_ptrs = outputs + row_ids[:, None] * width + col_ids[None, :]
    tl.store(output_ptrs, accumulator.to(tl.bfloat16), mask=row_ids[:, None] < rows)


def skinny(inputs, weight, config):
    columns, block_k, warps, stages = config
    width, depth = weight.shape
    rows = inputs.numel() // depth
    outputs = torch.empty((*inputs.shape[:-1], width), dtype=inputs.dtype, device=inputs.device)
    skinny_kernel[(width // columns,)](inputs, weight, outputs, rows, width, depth, columns, block_k,
                                       num_warps=warps, num_stages=stages)
    return outputs


def measure(function, repeats):
    begin = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    function()
    begin.record()
    for repeat in range(repeats):
        function()
    end.record()
    end.synchronize()
    return begin.elapsed_time(end) * 1000 / repeats


@torch.inference_mode()
def search(folder):
    import vllm
    from vllm.model_executor.determinism import batch_invariant as official
    assert torch.cuda.device_count() == 1 and torch.cuda.get_device_capability() == (8, 0)
    assert vllm.__version__.split('+')[0] == '0.34.0'
    torch.manual_seed(20261214)
    official.init_batch_invariance()
    save(folder / 'protocol.json', dict(gpu=torch.cuda.get_device_name(), torch=torch.__version__,
         vllm=vllm.__version__, triton=triton.__version__, started=now(), candidates=CANDIDATES))
    choices = {}
    with (folder / 'bench.jsonl').open('x') as output:
        for width, depth in SHAPES:
            weight = torch.randn((width, depth), device='cuda', dtype=torch.bfloat16)
            inputs = torch.randn((16, depth), device='cuda', dtype=torch.bfloat16)
            refs = {rows: official.linear_batch_invariant(inputs[:rows], weight) for rows in (1, 2, 3, 4, 5, 6, 7, 8, 16)}
            timings = []
            for config in [None, *CANDIDATES]:
                def apply(rows):
                    if config is None:
                        return official.linear_batch_invariant(inputs[:rows], weight)
                    return skinny(inputs[:rows], weight, config)

                differences = {rows: (apply(rows) != ref).sum().item() for rows, ref in refs.items()}
                speeds = {}
                if not any(differences.values()):
                    for rows in (1, 4, 8):
                        speeds[rows] = median(measure(lambda: apply(rows), 5 if width > 100000 else 16) for trial in range(5))
                    timings.append((sum(speeds.values()), config))
                print(json.dumps(dict(width=width, depth=depth, config=config, differences=differences, us=speeds)),
                      file=output, flush=True)
            cost, best = min(timings, key=lambda entry: entry[0])
            choices[f'{width}x{depth}'] = dict(config=best, speedup=timings[0][0] / cost, exact=len(timings)-1)
            print(width, depth, choices[f'{width}x{depth}'], flush=True)
            save(folder / 'choices.json', choices)
            del weight, refs
