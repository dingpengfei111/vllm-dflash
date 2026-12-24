from collections import Counter
import json
import os
from pathlib import Path
import sys

from common import now, save, sha

ROOT = Path(__file__).resolve().parent
HISTORY = ROOT.parent / 'vllm_phase_20261214'
sys.path.append(str(HISTORY))
from selective import summarize


def install(configs, counts, limit):
    import torch
    from small_gemm import skinny
    from vllm.model_executor.layers import linear, vocab_parallel_embedding
    from vllm.model_executor.determinism import batch_invariant as official
    assert official._batch_invariant_MODE
    assert torch.cuda.get_device_capability() == (8, 0)
    original = official.linear_batch_invariant

    def dispatch(inputs, weight, bias=None):
        shape = tuple(weight.shape)
        config = configs.get(shape)
        rows = inputs.numel() // weight.shape[1]
        if (config is not None and 1 <= rows <= limit and bias is None and inputs.is_cuda
                and inputs.dtype == weight.dtype == torch.bfloat16 and inputs.is_contiguous()
                and weight.is_contiguous() and inputs.shape[-1] == weight.shape[1]):
            counts[shape] += 1
            return skinny(inputs, weight, config)
        return original(inputs, weight, bias)

    linear.linear_batch_invariant = dispatch
    vocab_parallel_embedding.linear_batch_invariant = dispatch


def evaluate(folder, previous):
    import torch
    import vllm
    from small_gemm import SHAPES, CANDIDATES
    from vllm.model_executor.determinism import batch_invariant as official
    label = folder.name
    tuned = label.startswith('tuned')
    assert label in ('tuned', 'tuned_repeat', 'invariant', 'default')
    assert int(os.environ['VLLM_BATCH_INVARIANT']) == int(label != 'default')
    choices_path = ROOT / 'micro/attempt1/search/choices.json'
    choices = json.loads(choices_path.read_text())
    configs = {}
    for width, depth in SHAPES:
        config = choices[f'{width}x{depth}']['config']
        if config is not None:
            assert tuple(config) in CANDIDATES and width % config[0] == depth % config[1] == 0
            configs[width, depth] = tuple(config)
    counts = Counter()
    original = vllm.LLM

    def create_engine(**kwargs):
        engine = original(**kwargs)
        assert bool(official._batch_invariant_MODE) == (label != 'default')
        if tuned:
            install(configs, counts, 8)
        prompts = json.loads((previous.ROOT / 'inputs.json').read_text())['synthetic_1k']
        params = vllm.SamplingParams(temperature=0, max_tokens=3, detokenize=False)
        for size in (1, 2, 4, 8):
            assert engine.reset_prefix_cache()
            engine.generate([dict(prompt_token_ids=req['input_ids']) for req in prompts[:size]], params, use_tqdm=False)
        if tuned:
            assert set(counts) == set(configs), counts
        counts.clear()
        torch.cuda.synchronize()
        save(folder / 'warmup.json', dict(ended=now(), sizes=[1, 2, 4, 8], max_tokens=3))
        return engine

    save(folder / 'policy.json', dict(label=label, started=now(), tuned=tuned, choices_sha256=sha(choices_path),
        official_impl_sha256=sha(official.__file__), max_rows=8 if tuned else 0))
    vllm.LLM = create_engine
    previous.run(folder)
    save(folder / 'dispatch.json', {str(shape): value for shape, value in counts.items()})
    summarize(folder, previous)
