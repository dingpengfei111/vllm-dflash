import torch
import triton
import triton.language as tl


@triton.jit
def tiled_kernel(inputs, weights, outputs, rows, width: tl.constexpr, depth: tl.constexpr,
                 block_m: tl.constexpr, block_n: tl.constexpr, block_k: tl.constexpr):
    row = tl.program_id(1) * block_m + tl.arange(0, block_m)
    column = tl.program_id(0) * block_n + tl.arange(0, block_n)
    offset = tl.arange(0, block_k)
    input_ptr = inputs + tl.where(row < rows, row, 0)[:, None] * depth + offset[None, :]
    weight_ptr = weights + column[None, :] * depth + offset[:, None]
    accumulator = tl.zeros((block_m, block_n), dtype=tl.float32)
    for step in range(depth // block_k):
        activations = tl.load(input_ptr + step * block_k)
        values = tl.load(weight_ptr + step * block_k)
        accumulator = tl.dot(activations, values, accumulator)
    result = outputs + row[:, None] * width + column[None, :]
    tl.store(result, accumulator.to(tl.bfloat16), mask=row[:, None] < rows)


def tiled(inputs, weights, config):
    block_m, block_n, block_k, warps, stages = config
    width, depth = weights.shape
    rows = inputs.numel() // depth
    assert width % block_n == depth % block_k == 0
    result = torch.empty((*inputs.shape[:-1], width), dtype=inputs.dtype, device=inputs.device)
    grid = (width // block_n, triton.cdiv(rows, block_m))
    tiled_kernel[grid](inputs, weights, result, rows, width, depth, block_m, block_n, block_k,
                       num_warps=warps, num_stages=stages)
    return result
