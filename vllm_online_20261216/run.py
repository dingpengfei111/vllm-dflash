import asyncio
from collections import deque
import fcntl
import json
import os
from pathlib import Path
import secrets
import signal
import socket
import subprocess
import sys
import time
import traceback

from shared import ROOT, HOME, PREVIOUS, PYTHON, KV, environment, now, payloads, read, save, sha, snapshot
from transport import Client, MODEL, reference


def device(card):
    if 'A100' not in card['name'] or card['total_mib'] < 40000:
        return False
    if not card['processes']:
        return card['used_mib'] < 512 and card['utilization'] <= 8
    return (card['total_mib'] >= 80000 and len(card['processes']) == 1 and card['used_mib'] < 2048
            and card['utilization'] <= 10)


def claim(status, state, fixed=None):
    if 'HTTP_GPU_FD' in os.environ:
        lock = os.fdopen(os.dup(int(os.environ['HTTP_GPU_FD'])), 'a')
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        for attempt in range(20):
            card = next(item for item in snapshot() if os.path.samefile(
                f'/proc/self/fd/{lock.fileno()}', HOME / 'ai_infra_projects' / (item['uuid'] + '.lock')))
            if fixed and card['uuid'] != fixed:
                raise RuntimeError('Reserved a different GPU')
            if device(card) and not card['processes']:
                return lock, card
            time.sleep(1)
        raise RuntimeError('Reserved GPU is busy')
    deadline = time.monotonic() + 3600
    while time.monotonic() < deadline:
        devices = snapshot()
        state.update(state='waiting', checked=now())
        save(status, state)
        for entry in sorted(devices, key=lambda item: (len(item['processes']), item['index'] != 5)):
            if entry['processes'] or not device(entry) or fixed and entry['uuid'] != fixed:
                continue
            lock = (HOME / 'ai_infra_projects' / (entry['uuid'] + '.lock')).open('a')
            try:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
                current = next(card for card in snapshot() if card['uuid'] == entry['uuid'])
                if not current['processes'] and device(current):
                    return lock, current
            except BlockingIOError:
                pass
            lock.close()
        time.sleep(10)
    raise TimeoutError('No idle A100')


def command(stage, port):
    settings = read(PREVIOUS / ('reference' if stage == 'reference' else 'main') / 'protocol.json')['options']
    if stage == 'eight':
        settings['kv_cache_memory_bytes'] = 8 * 1024**3
    args = [str(PYTHON), '-B', '-m', 'vllm.entrypoints.cli.main', 'serve', settings['model'],
            '--host', '127.0.0.1', '--port', str(port), '--served-model-name', MODEL,
            '--enable-prompt-tokens-details', '--disable-uvicorn-access-log', '--async-scheduling']
    for key, value in settings.items():
        if key in ('model', 'disable_log_stats', 'enforce_eager'):
            continue
        name = key.replace('_', '-')
        if isinstance(value, bool):
            args.append(('--' if value else '--no-') + name)
        else:
            args.extend(['--' + name, json.dumps(value) if isinstance(value, dict) else str(value)])
    if stage != 'reference':
        args.extend(['--worker-cls', 'serving_kv.TunedWorker', '--scheduler-cls', 'serving_kv.OnlineScheduler'])
    return args


def background_load(card, background):
    if not background:
        return 0
    raw = subprocess.check_output(['nvidia-smi', 'pmon', '-i', str(card['index']), '-s', 'um', '-c', '1'],
                                  env=environment(), timeout=8, text=True)
    for line in raw.splitlines():
        fields = line.split()
        if len(fields) > 4 and fields[1].isdigit() and int(fields[1]) in background:
            return max([int(field) for field in fields[3:5] if field.isdigit()] or [0])
    return 0


async def monitor(folder, server, card):
    original = {app['pid'] for app in card['processes']}
    recent = deque(maxlen=5)
    with (folder / 'monitor.jsonl').open('x') as stream:
        while True:
            if server.poll() is not None:
                raise RuntimeError(f'vLLM exited {server.returncode}, see {folder}/server.log')
            devices = await asyncio.to_thread(snapshot)
            current = next(item for item in devices if item['uuid'] == card['uuid'])
            foreign = set()
            for proc in current['processes']:
                try:
                    if os.getpgid(proc['pid']) != server.pid:
                        foreign.add(proc['pid'])
                        if proc['pid'] not in original or int(proc['memory_mib']) > 2048:
                            raise RuntimeError('GPU contention, stopping our server')
                except ProcessLookupError:
                    continue
            load = await asyncio.to_thread(background_load, current, foreign)
            recent.append(load)
            print(json.dumps(dict(at=now(), gpu=current['index'], used_mib=current['used_mib'],
                                  load=current['utilization'], background=load, others=len(foreign))), file=stream, flush=True)
            if len(recent) == 5 and sum(recent) > 5 * 12:
                raise RuntimeError('Background activity increased, stopping our server')
            await asyncio.sleep(2)


async def run_client(folder, port, secret, data):
    client = Client(f'http://127.0.0.1:{port}', secret, data)
    try:
        save(folder / 'health.json', await client.ready())
        save(folder / 'before.json', await client.metrics())
        if folder.name == 'reference':
            await reference(client, folder)
        else:
            from traffic import evaluate
            await evaluate(client, folder)
        save(folder / 'after.json', await client.metrics())
    finally:
        await client.session.close()


async def execute(folder, port, secret, data, server, card):
    watch = asyncio.create_task(monitor(folder, server, card))
    benchmark = asyncio.create_task(run_client(folder, port, secret, data))
    try:
        done, pending = await asyncio.wait([watch, benchmark], timeout=2400, return_when=asyncio.FIRST_COMPLETED)
        if not done:
            raise TimeoutError(folder.name)
        for completed in done:
            completed.result()
    finally:
        for task in (watch, benchmark):
            task.cancel()
        await asyncio.gather(watch, benchmark, return_exceptions=True)


def serve(folder, card, lock, data, hashes, state):
    folder.mkdir(mode=0o700)
    if folder.name != 'reference':
        save(folder / 'phase.json', dict(name='warmup', policy='fcfs', reset=True))
    with socket.socket() as candidate:
        candidate.bind(('127.0.0.1', 0))
        port = candidate.getsockname()[1]
    secret = secrets.token_hex(32)
    env = environment()
    env.update(CUDA_VISIBLE_DEVICES=card['uuid'], VLLM_API_KEY=secret, VLLM_BATCH_INVARIANT='1',
               VLLM_ENABLE_V1_MULTIPROCESSING='1', VLLM_USE_BREAKABLE_CUDAGRAPH='0',
               VLLM_NO_USAGE_STATS='1', DO_NOT_TRACK='1', TRANSFORMERS_OFFLINE='1',
               TOKENIZERS_PARALLELISM='false', VLLM_SERVER_DEV_MODE='0', PYTHONPATH=str(ROOT),
               VLLM_CACHE_ROOT=str(folder / 'vllm_cache'), TRITON_CACHE_DIR=str(folder / 'triton'),
               CUDA_CACHE_PATH=str(folder / 'cuda'), TORCHINDUCTOR_CACHE_DIR=str(folder / 'inductor'))
    args = command(folder.name, port)
    save(folder / 'protocol.json', dict(started=now(), args=args, hashes=hashes, gpu=card, batch_invariant=True))
    with (folder / 'server.log').open('x') as log:
        process = subprocess.Popen(args, cwd=folder, env=env, stdout=log, stderr=subprocess.STDOUT,
                                   start_new_session=True, pass_fds=(lock.fileno(),))
        try:
            state.update(state='running', gpu=card['index'], server=process.pid, started=now())
            save(folder.parent / 'status.json', state)
            asyncio.run(execute(folder, port, secret, data, process, card))
        finally:
            if process.poll() is None:
                process.terminate()
            try:
                process.wait(timeout=35)
            except subprocess.TimeoutExpired:
                os.killpg(process.pid, signal.SIGKILL)
                process.wait()
            try:
                os.killpg(process.pid, signal.SIGTERM)
            except ProcessLookupError:
                pass
    save(folder / 'complete.json', dict(ended=now(), sha256=sha(folder / 'results.jsonl'), exit=process.returncode))


def run(work, stages):
    data = payloads()
    if (work / 'inputs.json').exists():
        assert read(work / 'inputs.json') == data
    else:
        save(work / 'inputs.json', data)
    status = work / 'status.json'
    state = dict(queued=now(), supervisor=os.getpid(), planned=stages, finished=[])
    try:
        for stage in stages:
            assert stage in ('reference', 'six', 'eight')
            folder = work / stage
            state.update(stage=stage, server=None)
            files = [ROOT / name for name in ('run.py', 'shared.py', 'transport.py')]
            files += [work / 'inputs.json', PREVIOUS / 'reference/results.jsonl', PREVIOUS / 'reference/protocol.json']
            if stage != 'reference':
                from traffic import plan
                assert sha(work / 'reference/results.jsonl') == read(work / 'reference/complete.json')['sha256']
                files += [ROOT / name for name in ('serving_kv.py', 'traffic.py')]
                files += [KV / 'schedule_kv.py', KV / 'extra/experiment.py', PREVIOUS / 'main/protocol.json',
                          work / 'reference/results.jsonl', HOME / 'vllm_spec_20261214/kernels/tuning.py',
                          HOME / 'vllm_gemm_20261214/validate.py']
                schedule = work / f'{stage}-plan.json'
                if schedule.exists():
                    assert read(schedule) == plan(stage)
                else:
                    save(schedule, plan(stage))
                files.append(schedule)
            hashes = {str(path.relative_to(HOME)): sha(path) for path in files}
            if (folder / 'complete.json').exists():
                assert read(folder / 'protocol.json')['hashes'] == hashes
                assert read(folder / 'complete.json')['sha256'] == sha(folder / 'results.jsonl')
            else:
                if folder.exists():
                    folder.rename(work / f'interrupted-{stage}-{time.time_ns()}')
                fixed = read(work / 'six/protocol.json')['gpu']['uuid'] if stage == 'eight' else None
                lock, card = claim(status, state, fixed)
                with lock:
                    serve(folder, card, lock, data, hashes, state)
            state['finished'].append(stage)
        state.update(state='completed', ended=now(), server=None)
        save(status, state)
    except BaseException:
        state.update(state='failed', ended=now(), server=None, error=traceback.format_exc())
        save(status, state)
        raise


def stop(signum, frame):
    raise InterruptedError(signum)


if __name__ == '__main__':
    os.umask(0o077)
    signal.signal(signal.SIGTERM, stop)
    signal.signal(signal.SIGHUP, stop)
    directory = ROOT / sys.argv[1]
    directory.mkdir(exist_ok=True)
    with (directory / 'guard.lock').open('a') as guard:
        fcntl.flock(guard, fcntl.LOCK_EX | fcntl.LOCK_NB)
        run(directory, sys.argv[2:] or ['reference', 'six', 'eight'])
