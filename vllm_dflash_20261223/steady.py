import asyncio
import json
import sys
import time
import traceback

import launch
from launch import ROOT, HOME, E7, PROTOCOL, PYTHON, http, Client, read, save, sha, now, snapshot

KEYS = ('arena-15', 'code-5', 'arena-4', 'code-1', 'arena-2', 'code-3', 'arena-18', 'code-7',
        'arena-21', 'code-2', 'arena-17', 'code-6', 'arena-26', 'code-0', 'arena-5', 'code-4')
REFERENCE = E7 / 'reuse_0/plain/results.jsonl'
ORDERS = ((16, 32, 64), (32, 64, 16), (64, 16, 32))


def command(stage, port):
    budget, arm = stage.split('_')[:2]
    assert budget in ('v1', 'v3') and arm in ('off', 'on')
    args = launch.command(arm, port)
    index = args.index('--speculative-config') + 1
    config = json.loads(args[index])
    assert config['num_speculative_tokens'] == 7
    config['num_speculative_tokens_per_batch_size'] = [[1, 64, int(budget[1:])]]
    args[index] = json.dumps(config)
    args[-1] = 'steady_worker.SteadyWorker'
    return args


def reference():
    assert sha(REFERENCE) == read(REFERENCE.parent / 'complete.json')['sha256']
    with REFERENCE.open() as source:
        case = next(row for row in map(json.loads, source) if row['case'] == 'q2')
    return {item['key']: item for item in case['results']}


def verify(items, expected, cap):
    for item in items:
        prior = expected[item['key']]
        assert item['http'] == 200 and item['done'] and not item['cached']
        assert item['tokens'] == prior['tokens'][:cap], item['id']
        assert item['finish'] == ('length' if len(prior['tokens']) > cap else prior['finish']), item['id']
        assert sum(size for stamp, size in item['chunks']) == len(item['tokens'])


async def load(client, label, concurrency, total, cap, offset=0):
    tasks = iter(launch.task(KEYS[(index + offset) % len(KEYS)], label, index) for index in range(total))
    results = []
    start = time.monotonic()

    async def lane():
        for task in tasks:
            results.append(await client.stream(task, start, cap))

    await asyncio.gather(*(lane() for slot in range(concurrency)))
    assert len(results) == total
    return results


async def settled(client, expected):
    for attempt in range(100):
        values = await client.metrics()
        if (values['request_success_total'] == expected and not values['num_requests_running']
                and not values['num_requests_waiting']):
            return values
        await asyncio.sleep(0.1)
    raise RuntimeError(('metrics not settled', expected, values['request_success_total']))


async def run_client(folder, port, secret, data):
    client = Client(f'http://127.0.0.1:{port}', secret, data['examples'])
    expected = reference()
    try:
        save(folder / 'health.json', await client.ready())
        await load(client, 'warm', 64, 64, 10)
        completed = 64
        diagnostics = []
        for count in ORDERS[0]:
            items = await load(client, f'diag{count}', count, count, 32)
            diagnostics.extend(items)
            completed += count
        await load(client, 'flush', 1, 1, 4)
        save(folder / 'diag_responses.json', diagnostics)
        verify(diagnostics, expected, 32)
        assert (folder / 'diagnostic.jsonl').stat().st_size > 0
        await load(client, 'prime', 64, 64, 16)
        completed += 65
        before = await settled(client, completed)
        with (folder / 'results.jsonl').open('x') as output:
            for repeat, order in enumerate(ORDERS):
                for count in order:
                    items = await load(client, f'run{repeat}c{count}', count, 4 * count, 64, repeat * 5)
                    completed += len(items)
                    after = await settled(client, completed)
                    row = dict(repeat=repeat, count=count, results=items, before=before, after=after)
                    print(json.dumps(row), file=output, flush=True)
                    verify(items, expected, 64)
                    elapsed = max(item['end_ms'] for item in items) - min(item['sent_ms'] for item in items)
                    print(now(), folder.name, repeat, count, 'full tok/s',
                          round(1000 * sum(len(item['tokens']) for item in items) / elapsed, 1), flush=True)
                    before = after
    finally:
        await client.session.close()


def run(work, gpu, stages):
    assert __debug__ and sys.executable == str(PYTHON)
    build = read(ROOT / 'build.json')
    assert sha(E7 / 'inputs.json') == build['inputs']
    http.ROOT, http.command, http.run_client = ROOT, command, run_client
    work.mkdir(mode=0o700)
    status = work / 'status.json'
    files = [ROOT / name for name in ('steady.py', 'steady_worker.py', 'launch.py', 'build.json')]
    files += [E7 / 'inputs.json', PROTOCOL, REFERENCE, HOME / 'vllm_online_20261216/transport.py',
              HOME / 'vllm_online_20261216/run.py']
    hashes = {str(path): sha(path) for path in files}
    hashes.update({str(ROOT / 'runtime/lib/python3.11/site-packages' / name): digest
                   for name, digest in build['patched'].items()})
    state = dict(planned=stages, finished=[], queued=now())
    try:
        card = next(card for card in snapshot() if card['index'] == gpu)
        assert card['total_mib'] >= 80000 and not card['processes']
        lock, card = http.claim(status, state, card['uuid'])
        with lock:
            for stage in stages:
                for attempt in range(3):
                    for check in range(90):
                        current = next(item for item in snapshot() if item['uuid'] == card['uuid'])
                        if not current['processes'] and http.device(current):
                            break
                        time.sleep(1)
                    else:
                        raise RuntimeError('GPU not idle')
                    assert all(sha(launch.Path(path)) == digest for path, digest in hashes.items())
                    name = stage if not attempt else f'{stage}_retry{attempt}'
                    state.update(stage=name, state='starting')
                    save(status, state)
                    try:
                        http.serve(work / name, current, lock, read(E7 / 'inputs.json'), hashes, state)
                    except RuntimeError as error:
                        if 'GPU contention' not in str(error) or attempt == 2:
                            raise
                        save(work / name / 'interrupted.json', dict(error=str(error), at=now()))
                        continue
                    state['finished'].append(name)
                    break
        state['state'] = 'completed'
    except BaseException:
        state.update(state='failed', error=traceback.format_exc())
        raise
    finally:
        save(status, dict(state, ended=now()))


if __name__ == '__main__':
    assert sys.argv[1].isidentifier() and len(sys.argv) >= 4
    run(ROOT / sys.argv[1], int(sys.argv[2]), sys.argv[3:])
