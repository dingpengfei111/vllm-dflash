import json
import sys
from pathlib import Path

import steady
from steady import ROOT, Client, load, now, reference, save, settled, sha, verify

BASE = steady.command
SERVE = steady.http.serve
ARMS = ('wideF', 'thinF', 'wideE', 'thinE', 'limit')
ORDERS = ((16, 32, 64), (64, 32, 16), (32, 16, 64), (64, 16, 32))


def order(repeat, count):
    arms = ARMS if count == 64 else ARMS[:4]
    offset = (repeat // 2 * 2 + count // 16) % len(arms)
    rotated = arms[offset:] + arms[:offset]
    return rotated if repeat % 2 == 0 else rotated[::-1]


def command(stage, port):
    args = BASE(stage, port)
    args[-1] = 'graph_worker.GraphWorker'
    args[args.index('--max-num-seqs') + 1] = '65'
    index = args.index('--speculative-config') + 1
    config = json.loads(args[index])
    assert config['narrow_dflash_draft_block']
    config['num_speculative_tokens_per_batch_size'].append([65, 65, 7])
    args[index] = json.dumps(config)
    index = args.index('--compilation-config') + 1
    config = json.loads(args[index])
    config['max_decode_cudagraph_capture_tokens'] = 512
    args[index] = json.dumps(config)
    return args


def serve(folder, card, lock, data, hashes, state):
    paths = (Path(__file__), ROOT / 'graph_worker.py')
    SERVE(folder, card, lock, data, {**hashes, **{str(path): sha(path) for path in paths}}, state)


def check_paths(steps, arm, budget, count):
    width = budget if arm.startswith('thin') else 7
    assert steps and all(step['budget'] == budget and step['arm'] == arm for step in steps)
    assert all(step['count'] <= count and step['verified'] <= step['count'] * budget for step in steps)
    active = [step for step in steps if step['planned']]
    for step in active:
        assert step['width'] == width and step['rows'] == step['count'] * (width + 1)
        eager = arm.endswith('E') or (arm == 'limit' and step['rows'] > 64 * (budget + 1))
        assert step['mode'] == ('NONE' if eager else 'FULL'), step
    assert any(step['count'] == count and step['verified'] == count * budget for step in active)


async def run_client(folder, port, secret, data):
    client = Client(f'http://127.0.0.1:{port}', secret, data['examples'])
    expected = reference()
    budget = int(folder.name[1])
    try:
        save(folder / 'health.json', await client.ready())
        await load(client, 'warm', 64, 64, 12)
        completed = 64
        diagnostics = []
        for arm in ARMS:
            await load(client, f'{arm}_prime', 64, 64, 12)
            completed += 64
            for count in ((64,) if arm == 'limit' else (16, 32, 64)):
                items = await load(client, f'{arm}_diag{count}', count, count, 32)
                verify(items, expected, 32)
                diagnostics.extend(items)
                completed += count
        save(folder / 'diag_responses.json', diagnostics)
        await load(client, 'flush', 1, 1, 4)
        completed += 1
        traces = (folder / 'paths.jsonl').read_text().splitlines()
        steps = list(map(json.loads, traces))
        for count in ORDERS[0]:
            for arm in order(0, count):
                check_paths([step for step in steps if step['label'] == f'{arm}_diag{count}'], arm, budget, count)
        print(now(), folder.name, 'diagnostic checks passed', flush=True)
        before = await settled(client, completed)
        with (folder / 'results.jsonl').open('x') as output:
            for repeat, counts in enumerate(ORDERS):
                for count in counts:
                    for arm in order(repeat, count):
                        label = f'{arm}_run{repeat}c{count}'
                        items = await load(client, label, count, 4 * count, 64, repeat * 5)
                        completed += len(items)
                        after = await settled(client, completed)
                        row = dict(arm=arm, repeat=repeat, count=count, results=items, before=before, after=after)
                        print(json.dumps(row), file=output, flush=True)
                        verify(items, expected, 64)
                        elapsed = max(item['end_ms'] for item in items) - min(item['sent_ms'] for item in items)
                        print(now(), folder.name, label, round(1000 * sum(len(item['tokens']) for item in items) / elapsed, 1), flush=True)
                        before = after
                    await load(client, 'flush', 1, 1, 4)
                    completed += 1
                    before = await settled(client, completed)
    finally:
        await client.session.close()


if __name__ == '__main__':
    assert sys.argv[1].isidentifier() and sys.argv[3] in ('1', '3')
    steady.command = command
    steady.http.serve = serve
    steady.run_client = run_client
    steady.run(ROOT / sys.argv[1], int(sys.argv[2]), [f'v{sys.argv[3]}_on'])
