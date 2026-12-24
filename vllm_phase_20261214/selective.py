from collections import Counter
from functools import wraps
import json
import os
from pathlib import Path
from statistics import median

from common import now, save


class PhaseSettings:
    def __init__(self, original):
        self.original = original
        self.VLLM_BATCH_INVARIANT = False

    def __getattr__(self, name):
        return getattr(self.original, name)


def install(policy, counts):
    from vllm.v1.worker.gpu.model_runner import GPUModelRunner
    from vllm.v1.attention.backends import flash_attn
    from vllm.model_executor.layers import linear, layernorm, vocab_parallel_embedding
    from vllm.model_executor.determinism import batch_invariant
    assert not batch_invariant._batch_invariant_MODE
    settings = PhaseSettings(linear.envs)
    for module in (linear, vocab_parallel_embedding, layernorm, flash_attn):
        assert module.envs is settings.original
        module.envs = settings
    gather = GPUModelRunner.gather_batch_req_state

    @wraps(gather)
    def classify(*args, **kwargs):
        result = gather(*args, **kwargs)
        batch = result[0]
        if batch is not None:
            flags = batch.is_prefilling_np
            phase = 'prefill' if flags.all() else 'mixed' if flags.any() else 'decode'
            enabled = policy == 'local_all' or phase == policy or phase == 'mixed'
            settings.VLLM_BATCH_INVARIANT = enabled
            counts[f'{phase}/{"bi" if enabled else "default"}'] += 1
        return result

    GPUModelRunner.gather_batch_req_state = classify


def summarize(folder, previous):
    from analyze import load_results
    data = load_results(folder)
    reference = previous.ROOT / 'attempt1'
    rows = [json.loads(line) for line in (folder / 'results.jsonl').read_text().splitlines()]
    seconds = sum(row['seconds'] for row in rows)
    tokens = sum(len(row['tokens']) for row in data.values())
    metrics = dict(generations=len(data), seconds=seconds, tokens=tokens, tokens_per_sec=tokens / seconds)
    for baseline in ('default', 'invariant'):
        other = load_results(reference / baseline)
        metrics[f'changed_vs_previous_{baseline}'] = sum(row['tokens'] != other[key]['tokens'] for key, row in data.items())
        assert all(row['cached'] == other[key]['cached'] for key, row in data.items())
    metrics['qa_correct'] = sum(row['correct'] for key, row in data.items() if key[0] == 'qa')
    metrics['qa_total'] = sum(key[0] == 'qa' for key in data)
    for mode, ref in [('warm', 'cold'), ('reset', 'cold'), ('warm_again', 'warm')]:
        sample = [key for key in data if key[2] == mode]
        changes = [key for key in sample if data[key]['tokens'] != data[key[0], key[1], ref, key[3]]['tokens']]
        metrics[f'{mode}_vs_{ref}'] = dict(count=len(sample), changed=len(changes), by_group=dict(Counter(key[0] for key in changes)))
    for mode in ('cold', 'warm'):
        sample = [key for key in data if key[2] == mode and key[1] > 1]
        changes = [key for key in sample if data[key]['tokens'] != data[key[0], 1, mode, key[3]]['tokens']]
        metrics[f'{mode}_vs_b1'] = dict(count=len(sample), changed=len(changes), by_group=dict(Counter(key[0] for key in changes)))
        for field in ('ttft_ms', 'tpot_ms'):
            metrics[f'{mode}_{field}'] = median(row[field] for key, row in data.items() if key[2] == mode and row[field] is not None)
    save(folder / 'summary.json', metrics)
    summary = {path.parent.name: json.loads(path.read_text()) for path in folder.parent.glob('*/summary.json')}
    save(folder.parent / 'summary.json', summary)


def run_stage(folder, previous):
    import vllm
    policy = folder.name
    assert policy in ('default', 'invariant', 'prefill', 'decode', 'local_all')
    assert int(os.environ['VLLM_BATCH_INVARIANT']) == int(policy == 'invariant')
    counts = Counter()
    selective = policy in ('prefill', 'decode', 'local_all')
    save(folder / 'policy.json', dict(started=now(), policy=policy, selective=selective,
         mixed='bi' if selective else policy, selective_scope=['linear', 'lm_head', 'rmsnorm', 'flash_attention_metadata'] if selective else [],
         global_aten_overrides=policy == 'invariant'))
    if selective:
        original = vllm.LLM

        def create_engine(**kwargs):
            engine = original(**kwargs)
            install(policy, counts)
            return engine

        vllm.LLM = create_engine
    previous.run(folder)
    if selective:
        save(folder / 'steps.json', dict(counts))
        assert all(any(key.startswith(phase + '/') for key in counts) for phase in ('prefill', 'decode', 'mixed'))
    summarize(folder, previous)
