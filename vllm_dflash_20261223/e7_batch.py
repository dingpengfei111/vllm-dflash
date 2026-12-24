import json
import sys
from pathlib import Path

from audit import compare, lines
import pilot
import steady
from pilot import ROOT, E7, Client, SERVICE, aggregate, now, read, replay, save, sha
from review import FOLDERS

SERVE = steady.http.serve
SHARDS = {'even': (0, 2), 'odd': (1, 3)}
ORDERS = {'even': ('off', 'k5', 'on'), 'odd': ('on', 'k5', 'off')}


def command(stage, port):
    return pilot.command(stage.split('_')[0], port) + ['--worker-cls', 'e7_batch_worker.BatchWorker']


def reference(shard):
    folder = E7 / FOLDERS[shard] / 'plain'
    assert sha(folder / 'results.jsonl') == read(folder / 'complete.json')['sha256']
    return {row['case']: row['results'] for row in lines(folder / 'results.jsonl')}


def serve(folder, card, lock, data, hashes, state):
    paths = [Path(__file__), ROOT / 'e7_batch_worker.py', ROOT / 'pilot.py', ROOT / 'audit.py', E7 / 'review.py']
    paths.extend(E7 / name / 'plain/results.jsonl' for name in FOLDERS)
    SERVE(folder, card, lock, data, {**hashes, **{str(path): sha(path) for path in paths}}, state)


async def run_client(folder, port, secret, data):
    client = Client(f'http://127.0.0.1:{port}', secret, data['examples'])
    shards = SHARDS[folder.name.split('_')[1]]
    expected = {shard: reference(shard) for shard in shards}
    try:
        save(folder / 'health.json', await client.ready())
        warm = dict(name='warm', keys=['code-36', 'code-37', 'code-38', 'code-39', 'doc-3', 'arena-10'],
                    due=[0, 0, 0, 0, 80, 80])
        await replay(client, warm, 20)
        completed = len(warm['keys'])
        before = await steady.settled(client, completed)
        save(folder / 'before.json', before)
        with (folder / 'results.jsonl').open('x') as output:
            for shard in shards:
                for case in data['plans'][shard]:
                    if case['name'] not in SERVICE:
                        continue
                    label = f"s{shard}_{case['name']}"
                    row = await replay(client, dict(case, name=label), 192)
                    completed += len(row['results'])
                    after = await steady.settled(client, completed)
                    row.update(shard=shard, case=case['name'], before=before, after=after)
                    print(json.dumps(row), file=output, flush=True)
                    differences = compare(dict(enumerate(expected[shard][case['name']])),
                                          dict(enumerate(row['results'])))
                    if differences:
                        save(folder / 'mismatch.json', dict(label=label, differences=differences))
                        raise RuntimeError('Output differs from plain reference')
                    assert not after['num_preemptions_total'] and not after['prefix_cache_hits_total']
                    print(now(), folder.name, label, aggregate([row])['passed'], round(row['seconds'], 3), flush=True)
                    before = after
        save(folder / 'after.json', before)
        await replay(client, dict(name='flush', keys=['code-5'], due=[0]), 6)
        assert (folder / 'batches.jsonl').stat().st_size > 0
        save(folder / 'trace_digest.json', dict(sha256=sha(folder / 'batches.jsonl')))
    finally:
        await client.session.close()


if __name__ == '__main__':
    work, gpu, group = sys.argv[1:4]
    assert work.isidentifier() and group in SHARDS
    arms = sys.argv[4:] or ORDERS[group]
    assert set(arms) <= set(ORDERS[group]) and len(set(arms)) == len(arms)
    steady.command = command
    steady.http.serve = serve
    steady.run_client = run_client
    steady.run(ROOT / work, int(gpu), [f'{arm}_{group}' for arm in arms])
