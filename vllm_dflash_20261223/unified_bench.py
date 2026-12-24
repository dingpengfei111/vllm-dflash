import json
from pathlib import Path
import sys

import mixed_bench as mixed
from mixed_bench import ROOT, bench, now, read, save, sha, steady


COUNTS = (8, 16, 24, 32, 48, 64)
ORDERS = (('k1', 'plain', 'k3', 'full', 'k5'), ('k3', 'full', 'k5', 'plain', 'k1'),
          ('k5', 'plain', 'k1', 'full', 'k3'))
ARMS = ('wide', 'narrow', 'prefix')


def budget(stage):
    return {'plain': 0, 'full': 7, 'k1': 1, 'k3': 3, 'k5': 5}[stage.split('_')[0]]


def command(stage, port):
    width = budget(stage)
    args = mixed.command('plain' if not width else 'full' if width == 7 else 'wide', port)
    if width in (1, 3, 5):
        index = args.index('--speculative-config') + 1
        config = json.loads(args[index])
        assert not config['narrow_dflash_draft_block']
        config['num_speculative_tokens_per_batch_size'][0][-1] = width
        args[index] = json.dumps(config)
    args[-3] = 'unified_worker.UnifiedWorker'
    args[-1] = json.dumps(dict(budget=width))
    return args + ['--max-num-active-seqs', '64']


def design(stage, lane):
    width = budget(stage)
    arms = ARMS if width in (1, 3, 5) else ('full',) if width else ('plain',)
    counts = COUNTS[lane * 2:] + COUNTS[:lane * 2]
    for phase in ('prime', 'diag', 'test'):
        for index, count in enumerate(counts[::-1] if phase == 'prime' else counts):
            offset = (COUNTS.index(count) + lane) % len(arms)
            for arm in arms[offset:] + arms[:offset]:
                yield dict(phase=phase, count=count, arm=arm, label=f'{phase}_{arm}_c{count}',
                           total=count * (4 if phase == 'test' else 5 if phase == 'prime' else 1),
                           cap=32 if phase == 'diag' else 64, offset=lane * 5)


def serve(folder, card, lock, data, hashes, state):
    lane = ORDERS.index(tuple(state['planned']))
    cases = folder.parent / 'cases.json'
    if not cases.exists():
        save(cases, {name: list(design(name, lane)) for name in ORDERS[lane]})
    paths = [Path(__file__), ROOT / 'unified_worker.py', ROOT / 'UNIFIED_PLAN.md',
             ROOT.parent / 'vllm_dflash_20261220/runtime/study/experiment.py',
             ROOT / 'runtime/lib/python3.11/site-packages/vllm/v1/worker/gpu/model_runner.py',
             ROOT / 'runtime/lib/python3.11/site-packages/vllm/v1/worker/gpu/spec_decode/dflash/speculator.py']
    mixed.serve(folder, card, lock, data, {**hashes, **{str(path): sha(path) for path in paths}}, state)


async def run_client(folder, port, secret, data):
    client = bench.Client(f'http://127.0.0.1:{port}', secret, data['examples'])
    cases = read(folder.parent / 'cases.json')[folder.name.split('_')[0]]
    expected = steady.reference()
    history, kernels = [], {}

    def checkpoint(label):
        current = {str(path.relative_to(folder)): path.stat().st_mtime_ns for path in (folder / 'triton').rglob('*.cubin')}
        assert current
        history.append(dict(label=label, total=len(current), changed=[name for name in current if current[name] != kernels.get(name)]))
        kernels.update(current)

    try:
        save(folder / 'health.json', await client.ready())
        warm = await steady.load(client, 'warm', 64, 64, 16)
        steady.verify(warm, expected, 16)
        completed = len(warm)
        before = await steady.settled(client, completed)
        checkpoint('warm')
        with (folder / 'results.jsonl').open('x') as output:
            for case in cases:
                records = await steady.load(client, case['label'], case['count'], case['total'], case['cap'], case['offset'])
                steady.verify(records, expected, case['cap'])
                completed += len(records)
                after = await steady.settled(client, completed)
                assert not after['num_preemptions_total'] and not after['prefix_cache_hits_total']
                checkpoint(case['label'])
                if case['phase'] != 'prime':
                    print(json.dumps(dict(**case, results=records, before=before, after=after)), file=output, flush=True)
                if case['phase'] == 'test' or history[-1]['changed']:
                    print(now(), folder.name, case['label'], completed, 'new kernels', len(history[-1]['changed']), flush=True)
                before = after
        await steady.load(client, 'flush', 1, 1, 4)
        save(folder / 'jit.json', history)
        trace = read(folder / 'execution.json')
        assert {row['label'] for row in trace['steps']} == {case['label'] for case in cases}
        save(folder / 'digest.json', {name: sha(folder / name) for name in ('jit.json', 'execution.json', 'kernel.json')})
    finally:
        await client.session.close()


if __name__ == '__main__':
    name, gpu, lane = sys.argv[1:]
    assert name.isidentifier() and int(lane) in range(3)
    steady.command, steady.http.serve, steady.run_client = command, serve, run_client
    steady.run(ROOT / name, int(gpu), list(ORDERS[int(lane)]))
