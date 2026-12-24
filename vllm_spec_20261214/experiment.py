from collections import Counter
from functools import wraps
import argparse
import json
import os
from pathlib import Path
import sys
import time
from unittest.mock import patch

ROOT = Path(__file__).resolve().parent
HOME = ROOT.parent
GEMM = HOME / 'vllm_gemm_20261214'
sys.path[:0] = [str(GEMM), str(HOME / 'labram_serving_gemm_20261209_retry1/code'), str(ROOT / 'kernels')]
from common import now, save, sha


def options_for(label, target, draft):
    options = json.loads((HOME / 'offline/options.json').read_text())
    options['model'] = str(target)
    method, *parts = label.split('-')
    if method == 'base':
        return options
    length = int(parts[0])
    config = dict(method=method, num_speculative_tokens=length,
                  rejection_sample_method='standard')
    config['model'] = str(draft)
    options['speculative_config'] = config
    if len(parts) > 1:
        from tuning import configure
        configure(options, parts[1:])
    return options


def metrics(engine):
    values = {}
    for metric in engine.get_metrics():
        name = metric.name.removeprefix('vllm:spec_decode_num_')
        if name in ('drafts', 'draft_tokens', 'accepted_tokens'):
            values[name] = values.get(name, 0) + int(metric.value)
        elif name == 'accepted_tokens_per_pos':
            for index, value in enumerate(metric.values, 1):
                key = f'accepted_{index}'
                values[key] = values.get(key, 0) + int(value)
    return values


def build(options, counts, replays, label):
    import torch
    import vllm
    from validate import install
    from vllm.v1.worker.gpu.cudagraph_utils import ModelCudaGraphManager
    from vllm.v1.worker.gpu.model_runner import GPUModelRunner
    assert vllm.__version__.split('+')[0] == '0.34.0' and torch.cuda.device_count() == 1
    choices = json.loads((GEMM / 'micro/attempt1/search/choices.json').read_text())
    configs = {tuple(map(int, name.split('x'))): tuple(value['config']) for name, value in choices.items()}
    original = GPUModelRunner.load_model
    replay = ModelCudaGraphManager.run_fullgraph

    @wraps(original)
    def load_model(*args, **kwargs):
        result = original(*args, **kwargs)
        install(configs, counts, 8)
        if len(label.split('-')) > 2:
            from tuning import optimize
            optimize(options, configs, counts, label.split('-')[2:])
        return result

    @wraps(replay)
    def count_replays(manager, desc):
        result = replay(manager, desc)
        replays[desc.num_tokens] += 1
        return result

    ModelCudaGraphManager.run_fullgraph = count_replays
    with patch.object(GPUModelRunner, 'load_model', load_model):
        engine = vllm.LLM(**options)
    config = engine.llm_engine.vllm_config
    assert config.compilation_config.cudagraph_mode.name == 'FULL_DECODE_ONLY'
    if 'speculative_config' in options:
        spec = options['speculative_config']
        assert config.speculative_config.method == spec['method']
        assert config.speculative_config.num_speculative_tokens == spec['num_speculative_tokens']
        assert config.speculative_config.enable_adaptive_verification == spec.get('enable_adaptive_verification', False)
        assert config.speculative_config.rejection_sample_method == 'standard'
    return engine


def run(folder, target, draft, inputs):
    os.environ.update(VLLM_BATCH_INVARIANT='1', VLLM_USE_BREAKABLE_CUDAGRAPH='0',
                      VLLM_ENABLE_V1_MULTIPROCESSING='0', HF_HUB_OFFLINE='1')
    label = folder.name
    split = 'test'
    groups = json.loads(inputs.read_text())
    requests = groups[split]
    if len(groups['dev']) < 8 or len(requests) != 16 or len({item['id'] for item in requests}) != 16:
        raise ValueError('Expected at least 8 warmup and exactly 16 distinct test requests')
    options = options_for(label, target, draft)
    folder.mkdir(mode=0o700, parents=True)
    os.chdir(folder)
    import torch
    import vllm
    limits = 192
    sizes = [1, 4, 8]
    save(folder / 'protocol.json', dict(started=now(), split=split, label=label, options=options,
         version=vllm.__version__, torch=torch.__version__, gpu=torch.cuda.get_device_name(0),
         sizes=sizes, limit=limits, temperature=0, inputs_sha256=sha(inputs),
         invariant=os.environ['VLLM_BATCH_INVARIANT']))
    counts, replays = Counter(), Counter()
    engine = build(options, counts, replays, label)
    prompts = [dict(prompt_token_ids=req['tokens']) for req in groups['dev']]
    warmup = vllm.SamplingParams(temperature=0, max_tokens=12, detokenize=False)
    for size in (1, 4, 8, 2, 1):
        assert engine.reset_prefix_cache()
        engine.generate(prompts[:size], warmup, use_tqdm=False)
    torch.cuda.synchronize()
    save(folder / 'warmup.json', dict(ended=now(), counts={str(key): val for key, val in counts.items()},
                                    replays=dict(replays), metrics=metrics(engine)))
    counts.clear()
    replays.clear()
    params = vllm.SamplingParams(temperature=0, max_tokens=limits, detokenize=False, ignore_eos=False)
    records = []
    with (folder / 'results.jsonl').open('x') as stream:
        for size in sizes:
            for start in range(0, len(requests), size):
                batch = requests[start:start + size]
                prompts = [dict(prompt_token_ids=req['tokens']) for req in batch]
                assert engine.reset_prefix_cache()
                before = metrics(engine)
                torch.cuda.synchronize()
                began = time.perf_counter()
                outputs = engine.generate(prompts, params, use_tqdm=False)
                torch.cuda.synchronize()
                elapsed = time.perf_counter() - began
                after = metrics(engine)
                delta = {name: value - before.get(name, 0) for name, value in after.items()}
                results = []
                for req, response in zip(batch, outputs, strict=True):
                    assert list(response.prompt_token_ids) == req['tokens'] and response.finished
                    completion = response.outputs[0]
                    stats = response.metrics
                    ids = list(completion.token_ids)
                    results.append(dict(id=req['id'], tokens=ids, finish=completion.finish_reason,
                        cached=response.num_cached_tokens, ttft_ms=stats.first_token_latency * 1000,
                        tpot_ms=1000 * (stats.last_token_ts - stats.first_token_ts) / max(len(ids) - 1, 1)))
                record = dict(size=size, start=start, seconds=elapsed, results=results, metrics=delta)
                print(json.dumps(record), file=stream, flush=True)
                records.append(record)
                save(folder / 'progress.json', dict(at=now(), calls=len(records), size=size, start=start))
    report = {}
    for size in sizes:
        selected = [row for row in records if row['size'] == size]
        seconds = sum(row['seconds'] for row in selected)
        tokens = sum(len(item['tokens']) for row in selected for item in row['results'])
        totals = sum((Counter(row['metrics']) for row in selected), Counter())
        report[size] = dict(tokens=tokens, seconds=seconds, tps=tokens/seconds, metrics=dict(totals))
    save(folder / 'summary.json', dict(ended=now(), sizes=report, replays=dict(replays),
                                      counts={str(key): value for key, value in counts.items()}))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Run one offline arm on a dedicated SM80 GPU')
    parser.add_argument('arm', choices=['base', 'dflash-7', 'dflash-7-fast', 'dflash-7-fast-5x3'])
    for field in ('target', 'draft', 'inputs', 'output'):
        parser.add_argument('--' + field, required=True, type=Path)
    args = parser.parse_args()
    if not __debug__ or not args.target.is_dir() or not args.draft.is_dir():
        parser.error('Run without -O and provide local target and draft directories')
    run(args.output.resolve() / args.arm, args.target.resolve(), args.draft.resolve(), args.inputs.resolve())
