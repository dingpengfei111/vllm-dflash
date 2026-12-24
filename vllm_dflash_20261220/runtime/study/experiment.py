from collections import Counter
import copy
import json
import os
from pathlib import Path
import random
import runpy
import sys
import time
from unittest.mock import patch

ROOT = Path(__file__).resolve().parent
previous = runpy.run_path(str(ROOT.parent / 'load/experiment.py'))
base, flow = previous['base'], previous['flow']
from common import now, save, sha


def tasks(kind, group, trial, size, inputs):
    if kind == 'burst':
        return previous['trace'](group, trial, inputs)
    order = random.Random(20261220 + trial)
    if kind == 'steady':
        keys = []
        while len(keys) < 4 * size:
            block = list(inputs[group])
            order.shuffle(block)
            keys.extend(block)
        return [(key, 0) for key in keys[:4 * size]]
    old = ['test00', 'test04', 'test05', 'test06', 'test07', 'test11', 'test13', 'test08']
    order.shuffle(old)
    extra = [(f'{group}-{(trial + index) % 8}', 600) for index in range(size)]
    return [(key, 0) for key in old] + extra


def cases(kind, plain):
    if kind == 'burst':
        grid = [('natural', 64), ('mixed', 64)]
        modes = ['guard', 'stop']
    elif kind == 'steady':
        grid = [(group, size) for size in (24, 16, 32, 17, 33) for group in ('natural', 'mixed')]
        modes = ['full', 'cap', 'narrow', 'pause']
    else:
        grid = [('none', 0)] + [(group, size) for group in ('short', '2k', '8k') for size in (1, 4)]
        modes = ['stop', 'pause', 'narrow']
    for trial in range(3):
        for index, (group, size) in enumerate(grid if trial != 1 else grid[::-1]):
            offset = (index + trial) % len(modes)
            for mode in (['plain'] if plain else modes[offset:] + modes[:offset]):
                yield dict(group=group, size=size, trial=trial, mode=mode)


def run(folder):
    os.fstat(int(os.environ['EXPERIMENT_GPU_LOCK_FD']))
    os.environ['VLLM_USE_BREAKABLE_CUDAGRAPH'] = '0'
    import torch
    import vllm
    from vllm.config.compilation import CUDAGraphMode
    from vllm.sampling_params import RequestOutputKind
    from vllm.v1.worker.gpu.spec_decode.dflash.speculator import DFlashSpeculator

    kind, budget, slots = folder.parent.name.split('_')
    budget, slots = int(budget), int(slots)
    plain = folder.name == 'plain'
    label, options = base['settings']('plain' if plain else 'd7')
    options.update(max_num_seqs=slots, max_num_batched_tokens=budget)
    if kind == 'insert':
        options.update(max_model_len=8448, kv_cache_memory_bytes=10 * 1024**3)
    if not plain:
        options['speculative_config']['num_speculative_tokens_per_batch_size'][-1] = (5, slots, 3)
    options['compilation_config']['decode_cudagraph_capture_request_sizes'].extend(range(68, slots + 1, 4))
    inputs = flow.prompts()
    expected = {group: base['references'](group) for group in ('natural', 'mixed')}
    if kind == 'insert':
        for index in range(8):
            inputs['long'][f'2k-{index}'] = inputs['long'][f'4k-{index}'][:2048]
            inputs['long'][f'short-{index}'] = inputs['natural'][f'test{index:02d}']
    plan = list(cases(kind, plain))
    save(folder / 'protocol.json', dict(started=now(), kind=kind, options=options, plan=plan,
         uuid=os.environ['CUDA_VISIBLE_DEVICES'], version=vllm.__version__, limits=previous['LIMITS']))
    capture_full = DFlashSpeculator.capture
    propose_full = DFlashSpeculator.propose
    views = {}
    replays = Counter()

    def capture(model):
        capture_full(model)
        assert model.num_speculative_steps == 7 and not model.sample_from_anchor and model.dp_size == 1
        assert model.draft_watermarker is None and model.acceptance_estimator is None
        slim = copy.copy(model)
        slim.num_speculative_steps = 1
        slim.num_query_per_req = 2
        slim.sample_col = torch.zeros_like(model.sample_col[:model.max_num_reqs])
        slim.draft_tokens = model.draft_tokens[:, :1]
        slim.init_cudagraph_manager(CUDAGraphMode.FULL_DECODE_ONLY)
        capture_full(slim)
        assert slim.query_cudagraph_manager.graphs and model.query_cudagraph_manager.graphs
        views.update(full=model, narrow=slim)

    with patch.object(DFlashSpeculator, 'capture', capture):
        engine = flow.build(label, options, Counter(), replays)
    api = engine.llm_engine
    scheduler = api.engine_core.engine_core.scheduler
    controller = flow.Admission(scheduler)
    assert scheduler.max_num_scheduled_tokens == budget and scheduler.max_num_active_reqs == slots
    regular = controller.regular
    tables = {'plain': None}
    if not plain:
        assert len(regular) == slots + 1
        for mode, limit in [('full', 3), ('cap', 1), ('narrow', 1), ('pause', 0)]:
            tables[mode] = [0] + [limit] * slots
        for mode in ('guard', 'stop'):
            tables[mode] = [value if index <= 16 else int(mode == 'guard' and index <= 32)
                            for index, value in enumerate(regular)]
    save(folder / 'capacity.json', dict(slots=slots, budget=budget, capacity=controller.capacity, tables=tables))
    steps, records, internal = [], {}, {}
    schedule_original = scheduler.schedule

    def schedule(*args, **kwargs):
        scheduled_at = clock()
        waiting = len(scheduler.waiting)
        output = schedule_original(*args, **kwargs)
        prefill = 0
        for request, count in output.num_scheduled_tokens.items():
            item = internal[request]
            item.setdefault('scheduled', scheduled_at)
            consumed = min(count, item['remaining'])
            prefill += consumed
            item['remaining'] -= consumed
            if consumed and not item['remaining']:
                item['last_prefill_step'] = len(steps)
        steps.append(dict(at=scheduled_at, waiting=waiting, scheduled=len(output.num_scheduled_tokens),
                          total=output.total_num_scheduled_tokens, prefill=prefill,
                          verify=sum(map(len, output.scheduled_spec_decode_tokens.values()))))
        return output

    def propose(model, batch, *args, **kwargs):
        assert model is views['full']
        limit = kwargs['num_speculative_tokens']
        slim = limit == 1 and mode in ('guard', 'narrow')
        active = views['narrow'] if slim else model
        steps[-1].update(draft_reqs=int(batch.num_reqs), requested=limit, width=active.num_speculative_steps if limit else 0)
        propose_full(active, batch, *args, **kwargs)
        return model.draft_tokens[:batch.num_reqs]

    def clock():
        return (time.monotonic() - start) * 1000

    def measure(case, ordinal):
        nonlocal start, mode
        group, size, mode = case['group'], case['size'], case['mode']
        sequence = tasks(kind, group, case['trial'], size, inputs)
        limit = 192 if kind == 'insert' else flow.LIMITS[group]
        params = vllm.SamplingParams(temperature=0, max_tokens=limit, detokenize=False,
                                     output_kind=RequestOutputKind.DELTA)
        assert engine.reset_prefix_cache()
        controller.regular = tables[mode]
        controller.reset('batch', slots)
        records.clear()
        internal.clear()
        steps.clear()
        replays.clear()
        live = set()
        before = flow.spec.metrics(engine)
        torch.cuda.synchronize()
        start = time.monotonic()
        while len(records) < len(sequence) or live:
            elapsed = clock()
            assert elapsed < 180000
            while len(records) < len(sequence) and (kind != 'steady' or len(live) < size):
                index = len(records)
                key, due = sequence[index]
                if elapsed < due:
                    break
                if kind == 'steady' and index >= size:
                    due = elapsed
                source = group if kind != 'insert' else ('natural' if index < 8 else 'long')
                prompt = inputs[source][key]
                request = f'{ordinal}-{index}'
                item = dict(key=key, due=due, prompt=len(prompt), remaining=len(prompt), issued=clock(),
                            tokens=[], events=[])
                records[request] = item
                req_id = api.add_request(request, dict(prompt_token_ids=prompt, cache_salt=request), params)
                internal[req_id] = item
                live.add(request)
            if not live:
                time.sleep(max(0, (sequence[len(records)][1] - clock()) / 1000))
                continue
            responses = api.step()
            arrived = clock()
            steps[-1].update(returned=arrived, live=len(live), issued=len(records))
            for response in responses:
                item = records[response.request_id]
                completion, = response.outputs
                if completion.token_ids:
                    item.setdefault('first', arrived)
                    item['tokens'].extend(completion.token_ids)
                    item['events'].append((arrived, len(completion.token_ids)))
                if response.finished:
                    live.remove(response.request_id)
                    item.update(end=arrived, finish=completion.finish_reason, cached=response.num_cached_tokens)
        assert not api.has_unfinished_requests()
        while scheduler.has_requests():
            assert clock() < 180000 and not api.step()
        torch.cuda.synchronize()
        seconds = clock() / 1000
        metrics = {key: value - before.get(key, 0) for key, value in flow.spec.metrics(engine).items()}
        assert not controller.stats['preemptions']
        for index, item in enumerate(records.values()):
            assert not item['cached'] and not item['remaining'] and item['scheduled'] <= item['first']
            item['prefill_return'] = steps[item['last_prefill_step']]['returned']
            if kind != 'insert' or index < 8:
                reference = expected['natural' if kind == 'insert' else group][item['key']]
                assert reference == (item['tokens'], item['finish'])
        if kind == 'steady':
            assert controller.stats['peak_running'] == size
        return dict(**case, seconds=seconds, results=list(records.values()), steps=steps,
                    stats=dict(controller.stats), graphs=dict(replays), metrics=metrics)

    start, mode = 0, None
    scheduler.schedule = schedule
    with patch.object(DFlashSpeculator, 'propose', propose), (folder / 'results.jsonl').open('x') as stream:
        warm = list({case['mode']: case for case in reversed(plan)}.values())
        for ordinal, case in enumerate(warm + plan):
            row = measure(case, ordinal)
            done = max(0, ordinal + 1 - len(warm))
            if done:
                print(json.dumps(row), file=stream, flush=True)
            save(folder / 'progress.json', dict(at=now(), done=done, total=len(plan), case=case, seconds=row['seconds']))
    save(folder / 'complete.json', dict(ended=now(), sha256=sha(folder / 'results.jsonl')))


if __name__ == '__main__':
    run(Path(sys.argv[1]))
