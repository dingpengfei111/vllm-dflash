import json
from pathlib import Path
import sys

from common import save, sha

ROOT = Path(__file__).resolve().parents[1]
MICRO = ROOT / 'micro'
SEARCH = MICRO / 'search/attempt1/invariant'


def configure(options, modes):
    if modes[0] != 'fast' or len(modes) > 2:
        raise ValueError(modes)
    spec = options['speculative_config']
    if modes[1:] == ['adaptive']:
        assert spec['method'] in ('eagle3', 'dspark', 'dflash', 'suffix')
        spec['enable_adaptive_verification'] = True
        return
    if len(modes) == 2:
        maximum = spec['num_speculative_tokens']
        middle, high = map(int, modes[1].split('x'))
        assert maximum >= middle >= high >= 0
        assert spec['method'] in ('draft_model', 'eagle3', 'dflash') and options['max_num_seqs'] == 8
        spec['num_speculative_tokens_per_batch_size'] = [(1, 2, maximum), (3, 4, middle), (5, 8, high)]


def optimize(options, configs, counts, modes):
    import torch
    from vllm.model_executor.determinism import batch_invariant as official
    from vllm.model_executor.layers import linear, vocab_parallel_embedding

    assert modes[0] == 'fast' and official._batch_invariant_MODE
    assert torch.cuda.get_device_capability() == (8, 0)
    checks = {MICRO / 'tiled.py': json.loads((SEARCH / 'protocol.json').read_text())['tiled_sha256'],
              SEARCH / 'choices.json': json.loads((SEARCH / 'complete.json').read_text())['choices_sha256']}
    assert all(sha(path) == digest for path, digest in checks.items())
    sys.path.insert(0, str(MICRO))
    from tiled import tiled
    choices = json.loads((SEARCH / 'choices.json').read_text())
    tiles = {tuple(map(int, name.split('x'))): tuple(item['config']) for name, item in choices.items()
             if item['config'] and item['speedup'] > 1.05 and item['eligible'] == 4}
    previous = linear.linear_batch_invariant
    limit = min(128, options['max_num_seqs'] * (1 + options['speculative_config']['num_speculative_tokens']))
    save(Path.cwd() / 'kernel.json', dict(limit=limit, hashes={str(path): digest for path, digest in checks.items()},
                                         tiles={str(key): value for key, value in tiles.items()}))

    def dispatch(inputs, weight, bias=None):
        width, depth = weight.shape
        rows = inputs.numel() // depth
        if (0 < rows <= limit and (rows > 8 or (width, depth) not in configs) and bias is None
                and inputs.is_cuda and weight.device == inputs.device and inputs.dtype == weight.dtype == torch.bfloat16
                and inputs.is_contiguous() and weight.is_contiguous() and inputs.shape[-1] == depth):
            bucket = max(16, 1 << (rows - 1).bit_length())
            tile = tiles.get((width, depth, bucket))
            if tile:
                counts[(width, depth, bucket)] += 1
                return tiled(inputs, weight, tile)
        return previous(inputs, weight, bias)

    linear.linear_batch_invariant = dispatch
    vocab_parallel_embedding.linear_batch_invariant = dispatch
