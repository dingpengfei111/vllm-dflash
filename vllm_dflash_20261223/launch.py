import asyncio
import json
import os
from pathlib import Path
import sys
import time
import traceback
import uuid

ROOT = Path(__file__).resolve().parent
HOME = ROOT.parent
E7 = HOME / 'vllm_dflash_20261220/runtime/study/prefill/continuous/serving'
sys.path.insert(0, str(HOME / 'vllm_online_20261216'))
import run as http
from shared import read, save, sha, now, snapshot
from transport import Client, MODEL

SCHEDULE = [[1, 1, 7], [2, 2, 3], [3, 3, 1], [4, 64, 0]]
CASES = ['code-2', 'code-5', 'arena-15', 'arena-4', 'arena-2', 'arena-18', 'doc-5']
PROTOCOL = E7 / 'reuse_0/dynamic/protocol.json'
PYTHON = ROOT / 'runtime/bin/python'


def command(stage, port):
    args = read(PROTOCOL)['args']
    args[0] = str(PYTHON)
    args[args.index('--port') + 1] = str(port)
    index = args.index('--scheduler-cls')
    del args[index:index + 2]
    index = args.index('--speculative-config')
    if stage == 'plain':
        del args[index:index + 2]
    else:
        config = json.loads(args[index + 1])
        config.update(num_speculative_tokens_per_batch_size=SCHEDULE,
                      narrow_dflash_draft_block=stage == 'on')
        args[index + 1] = json.dumps(config)
        args.extend(['--worker-cls', 'trace_worker.TraceWorker'])
    return args


def task(key, label, index):
    return dict(key=key, id=f'{label}-{index}', salt=uuid.uuid4().hex, due_ms=0)


async def cancel_wave(client, label, start):
    anchor = asyncio.create_task(client.stream(task('arena-15', label, 0), start, 192))
    streams = []
    try:
        await asyncio.sleep(0.055)
        for index, key in enumerate(['arena-4', 'arena-2', 'arena-18'], 1):
            info = task(key, label, index)
            body = dict(model=MODEL, prompt=client.data[key]['text'], temperature=0,
                        add_special_tokens=False, return_token_ids=True, stream=True,
                        max_tokens=192, cache_salt=info['salt'], request_id=info['id'])
            stream = await client.session.post(client.url + '/v1/completions',
                                               headers=client.headers, json=body)
            streams.append(stream)
            assert stream.status == 200
            async for line in stream.content:
                if line.startswith(b'data: ') and line.strip() != b'data: [DONE]':
                    choices = json.loads(line[6:])['choices']
                    if any(choice.get('token_ids') for choice in choices):
                        break
            else:
                raise RuntimeError('No token before cancellation')
            await asyncio.sleep(0.045)
        assert not anchor.done() and not any(stream.content.at_eof() for stream in streams)
    finally:
        for stream in streams:
            stream.close()
    await asyncio.sleep(0.090)
    replacement = await client.stream(task('code-2', label, 4), start, 192)
    return [await anchor, replacement]


async def run_client(folder, port, secret, data):
    client = Client(f'http://127.0.0.1:{port}', secret, data['examples'])
    try:
        save(folder / 'health.json', await client.ready())
        await client.stream(task('code-1', 'warm', 0), time.monotonic(), 12)
        save(folder / 'before.json', await client.metrics())
        with (folder / 'results.jsonl').open('x') as output:
            for label, keys in [('single', CASES[:1]), ('two', CASES[:2]),
                                ('three', CASES[:3]), ('mixed', CASES),
                                ('cancel1', []), ('cancel2', [])]:
                start = time.monotonic()
                if keys:
                    results = await asyncio.gather(*(client.stream(task(key, label, index), start, 192)
                                                     for index, key in enumerate(keys)))
                else:
                    results = await cancel_wave(client, label, start)
                assert not any(item['cached'] for item in results)
                print(json.dumps(dict(case=label, results=results)), file=output, flush=True)
                print(folder.name, label, [(item['key'], len(item['tokens']), item['finish'])
                                           for item in results], flush=True)
        await asyncio.sleep(1)
        save(folder / 'after.json', await client.metrics())
    finally:
        await client.session.close()


def run(work, gpu, stages):
    assert __debug__ and sys.executable == str(PYTHON)
    assert all(stage in ('plain', 'off', 'on') for stage in stages)
    work.mkdir(mode=0o700)
    state = dict(started=now(), planned=stages, finished=[], supervisor=os.getpid())
    status = work / 'status.json'
    http.ROOT, http.command, http.run_client = ROOT, command, run_client
    files = [ROOT / 'launch.py', ROOT / 'trace_worker.py', E7 / 'inputs.json', PROTOCOL,
             HOME / 'vllm_online_20261216/transport.py', HOME / 'vllm_online_20261216/run.py']
    files += list((ROOT / 'upstream/vllm').rglob('*.py'))
    hashes = {str(path): sha(path) for path in files}
    data = read(E7 / 'inputs.json')
    try:
        card = next(item for item in snapshot() if item['index'] == gpu)
        assert card['total_mib'] >= 80000 and not card['processes']
        lock, card = http.claim(status, state, card['uuid'])
        with lock:
            for stage in stages:
                for attempt in range(30):
                    current = next(item for item in snapshot() if item['uuid'] == card['uuid'])
                    if not current['processes'] and http.device(current):
                        break
                    time.sleep(1)
                else:
                    raise RuntimeError('GPU not idle')
                state.update(stage=stage, state='starting')
                save(status, state)
                http.serve(work / stage, current, lock, data, hashes, state)
                state['finished'].append(stage)
        state['state'] = 'completed'
    except BaseException:
        state.update(state='failed', error=traceback.format_exc())
        raise
    finally:
        save(status, dict(state, ended=now()))


if __name__ == '__main__':
    assert sys.argv[1].isidentifier() and len(sys.argv) >= 4
    run(ROOT / sys.argv[1], int(sys.argv[2]), sys.argv[3:])
