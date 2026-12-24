import argparse
import json
from pathlib import Path
import sys


MICRO = Path(__file__).resolve().parents[1] / 'vllm_spec_20261214/micro'


def main():
    parser = argparse.ArgumentParser(description='Synthetic BF16 GEMM, fixed N=6144 and K=4096')
    parser.add_argument('--rows', type=int, default=64, choices=range(1, 129), metavar='1..128')
    args = parser.parse_args()
    import torch
    import triton

    if not torch.cuda.is_available() or torch.cuda.get_device_capability()[0] < 8:
        parser.error('A CUDA GPU with compute capability >= 8.0 is required')
    sys.path.insert(0, str(MICRO))
    from tiled import tiled

    choices = json.loads((MICRO / 'search/attempt1/invariant/choices.json').read_text())
    bucket = max(16, 1 << (args.rows - 1).bit_length())
    config = choices[f'6144x4096x{bucket}']['config']
    torch.manual_seed(42)
    inputs = torch.randn(args.rows, 4096, device='cuda', dtype=torch.bfloat16)
    weights = torch.randn(6144, 4096, device='cuda', dtype=torch.bfloat16)

    def baseline():
        return inputs @ weights.T

    def candidate():
        return tiled(inputs, weights, config)

    reference, result = baseline().float(), candidate().float()
    relative = torch.linalg.vector_norm(result - reference) / torch.linalg.vector_norm(reference)
    if not relative.item() <= 0.01:
        raise ValueError(f'Relative L2 error: {relative.item()}')
    print(f'{torch.cuda.get_device_name()} | M={args.rows}, N=6144, K=4096 | relative L2={relative.item():.3g}')
    for label, function in [('torch.mm', baseline), ('tiled', candidate)]:
        elapsed = triton.testing.do_bench(function, warmup=25, rep=100, return_mode='median')
        print(f'{label}: {elapsed * 1000:.2f} us (median)')


if __name__ == '__main__':
    main()
