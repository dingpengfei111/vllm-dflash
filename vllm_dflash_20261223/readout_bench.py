import json
from pathlib import Path
import sys

import e7_batch as bench
import graph_control as graph
import steady
from launch import ROOT, read, save, sha, now
from variant_e7 import MODELS


ARMS = ('wide', 'prefix', 'thin')
SHAPES = {'wide': (7, 7), 'prefix': (7, 3), 'thin': (3, 3)}
COUNTS = (16, 32, 64)


def order(index):
    offset = index % 3
    arms = ARMS[offset:] + ARMS[:offset]
    return arms[::-1] if index % 6 >= 3 else arms


def command(stage, port):
    args = graph.command('v3_on', port)
    args[-1] = 'readout_worker.ReadoutWorker'
    return args


def serve(folder, card, lock, data, hashes, state):
    draft = MODELS['v1']
    assert sha(draft / 'model.safetensors') == read(draft / 'verified.json')['sha256']
    paths = [Path(__file__), ROOT / 'readout_worker.py', ROOT / 'graph_control.py',
             draft / 'verified.json', draft / 'config.json']
    bench.serve(folder, card, lock, data, {**hashes, **{str(path): sha(path) for path in paths}}, state)


def check_steps(steps, arm):
    active = [entry for entry in steps if entry['planned']]
    assert active and all(entry['verified'] <= entry['count'] * 3 for entry in steps)
    assert all(entry['planned'] == 3 and entry['mode'] == 'FULL' and entry['arm'] == arm
               and (entry['backbone'], entry['head']) == SHAPES[arm] for entry in active)


async def run_client(folder, port, secret, data):
    client = bench.Client(f'http://127.0.0.1:{port}', secret, data['examples'])
    group = folder.name.split('_')[0]
    closed = group == 'closed'
    expected = steady.reference()
    completed = 0

    async def flush():
        nonlocal completed
        await steady.load(client, 'flush', 1, 1, 4)
        completed += 1
        return await steady.settled(client, completed)

    try:
        save(folder / 'health.json', await client.ready())
        diagnostics = []
        for arm in ARMS:
            await steady.load(client, arm + '_prime', 32, 32, 12)
            completed += 32
            for count in (COUNTS if closed else (8,)):
                rows = await steady.load(client, f'{arm}_diag{count}', count, count, 32)
                steady.verify(rows, expected, 32)
                diagnostics.extend(rows)
                completed += count
        save(folder / 'diagnostic.json', diagnostics)
        before = await flush()
        traces = bench.lines(folder / 'paths.jsonl')
        for arm in ARMS:
            check_steps([entry for entry in traces if entry['label'].startswith(arm + '_diag')], arm)
        print(now(), group, 'diagnostic OK', flush=True)
        with (folder / 'results.jsonl').open('x') as output:
            if closed:
                cases = [(repeat, count) for repeat in range(3) for count in COUNTS[repeat:] + COUNTS[:repeat]]
            else:
                cases = [(shard, case) for shard in bench.SHARDS[group] for case in data['plans'][shard]
                         if case['name'] in bench.SERVICE]
            for index, (block, case) in enumerate(cases):
                arms = order(block) if closed else order(index + (3 if group == 'odd' else 0))
                for arm in arms:
                    if closed:
                        label = f'{arm}_r{block}c{case}'
                        items = await steady.load(client, label, case, 3 * case, 64, block * 5)
                        steady.verify(items, expected, 64)
                        seconds = (max(item['end_ms'] for item in items) - min(item['sent_ms'] for item in items)) / 1000
                        row = dict(repeat=block, count=case, seconds=seconds, results=items)
                    else:
                        label = f"{arm}_s{block}_{case['name']}"
                        row = await bench.replay(client, dict(case, name=label), 192)
                        row.update(shard=block, case=case['name'])
                        reference = bench.reference(block)[case['name']]
                        assert not bench.compare(dict(enumerate(reference)), dict(enumerate(row['results'])))
                    completed += len(row['results'])
                    after = await steady.settled(client, completed)
                    assert not after['num_preemptions_total'] and not after['prefix_cache_hits_total']
                    row.update(label=label, arm=arm, before=before, after=after)
                    print(json.dumps(row), file=output, flush=True)
                    print(now(), label, round(row['seconds'], 3), flush=True)
                    before = after
                before = await flush()
        save(folder / 'trace_digest.json', {name: sha(folder / name) for name in
                                          ('paths.jsonl', 'shapes.json', 'diagnostic.json')})
    finally:
        await client.session.close()


if __name__ == '__main__':
    work, gpu, group = sys.argv[1:]
    assert work.isidentifier() and group in ('even', 'odd', 'closed')
    steady.command = command
    steady.http.serve = serve
    steady.run_client = run_client
    steady.run(ROOT / work, int(gpu), [group])
