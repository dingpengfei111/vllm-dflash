import asyncio
import json
import sys
import time

from audit import lines, compare
import launch
from launch import ROOT, E7, PROTOCOL, PYTHON, http, Client, read, save, sha, now

sys.path.insert(0, str(E7))
from review import SERVICE, aggregate


def command(stage, port):
    args = read(PROTOCOL)['args']
    args[0] = str(PYTHON)
    args[args.index('--port') + 1] = str(port)
    index = args.index('--scheduler-cls')
    del args[index:index + 2]
    index = args.index('--speculative-config') + 1
    config = json.loads(args[index])
    assert config['num_speculative_tokens_per_batch_size'] == [[1, 2, 7], [3, 4, 5], [5, 64, 3]]
    if stage == 'k5':
        del config['num_speculative_tokens_per_batch_size']
        config['num_speculative_tokens'] = 5
    else:
        assert stage in ('on', 'off')
        config['narrow_dflash_draft_block'] = stage == 'on'
    args[index] = json.dumps(config)
    return args


async def replay(client, case, limit):
    tasks = [launch.task(key, case['name'], index) | dict(due_ms=due)
             for index, (key, due) in enumerate(zip(case['keys'], case['due'], strict=True))]
    start = time.monotonic() + 0.025
    results = await asyncio.gather(*(client.stream(task, start, limit) for task in tasks))
    assert all(not item['cached'] and item['sent_ms'] >= item['due_ms'] - 1 for item in results)
    return dict(case=case['name'], results=results, telemetry={},
                seconds=max(item['end_ms'] for item in results) / 1000)


async def run_client(folder, port, secret, data):
    client = Client(f'http://127.0.0.1:{port}', secret, data['examples'])
    reference = E7 / 'reuse_0/plain'
    assert sha(reference / 'results.jsonl') == read(reference / 'complete.json')['sha256']
    expected = {row['case']: row['results'] for row in lines(reference / 'results.jsonl')}
    try:
        save(folder / 'health.json', await client.ready())
        warm = dict(name='warm', keys=['code-36', 'code-37', 'code-38', 'code-39', 'doc-3', 'arena-10'],
                    due=[0, 0, 0, 0, 80, 80])
        await replay(client, warm, 20)
        save(folder / 'before.json', await client.metrics())
        with (folder / 'results.jsonl').open('x') as output:
            for case in data['plans'][0]:
                if case['name'] not in SERVICE:
                    continue
                row = await replay(client, case, 192)
                print(json.dumps(row), file=output, flush=True)
                reference_rows = {index: item for index, item in enumerate(expected[row['case']])}
                observed = {index: item for index, item in enumerate(row['results'])}
                differences = compare(reference_rows, observed)
                if differences:
                    save(folder / 'mismatch.json', dict(case=row['case'], differences=differences))
                    raise RuntimeError('Output differs from historical plain reference')
                print(folder.name, row['case'], aggregate([row]), flush=True)
        save(folder / 'after.json', await client.metrics())
    finally:
        await client.session.close()


def run(work, gpu):
    assert __debug__ and sys.executable == str(PYTHON)
    assert sha(E7 / 'inputs.json') == read(ROOT / 'build.json')['inputs']
    http.ROOT, http.command, http.run_client = ROOT, command, run_client
    work.mkdir(mode=0o700)
    status = work / 'status.json'
    files = [ROOT / name for name in ('pilot.py', 'launch.py', 'audit.py', 'build.json')]
    files += [E7 / 'inputs.json', E7 / 'review.py', PROTOCOL, E7 / 'reuse_0/plain/results.jsonl',
              launch.HOME / 'vllm_online_20261216/transport.py', launch.HOME / 'vllm_online_20261216/run.py']
    hashes = {str(path): sha(path) for path in files}
    stages = ['off', 'on', 'k5']
    state = dict(planned=stages, finished=[], shard=0, queued=now())
    try:
        card = next(card for card in launch.snapshot() if card['index'] == gpu)
        assert card['total_mib'] >= 80000 and not card['processes']
        lock, card = http.claim(status, state, card['uuid'])
        with lock:
            for stage in stages:
                state.update(stage=stage)
                for attempt in range(30):
                    card = next(item for item in launch.snapshot() if item['index'] == gpu)
                    if not card['processes'] and http.device(card):
                        break
                    time.sleep(1)
                else:
                    raise RuntimeError('GPU not idle')
                assert all(sha(path) == digest for path, digest in hashes.items())
                http.serve(work / stage, card, lock, read(E7 / 'inputs.json'), hashes, state)
                state['finished'].append(stage)
        state['state'] = 'completed'
    except BaseException:
        state['state'] = 'failed'
        raise
    finally:
        save(status, dict(state, ended=now()))


if __name__ == '__main__':
    assert sys.argv[1].isidentifier()
    run(ROOT / sys.argv[1], int(sys.argv[2]))
