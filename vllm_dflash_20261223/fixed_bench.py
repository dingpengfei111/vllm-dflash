import json
from pathlib import Path
import sys

from readout_bench import ROOT, bench, graph, now, read, save, sha, steady
import readout_bench


def command(stage, port):
    mode, budget = stage.split('_')[:2]
    width = int(budget[1:])
    args = graph.command('v3_on', port)
    index = args.index('--speculative-config') + 1
    config = json.loads(args[index])
    config.update(narrow_dflash_draft_block=mode == 'thin',
                  num_speculative_tokens_per_batch_size=[[1, 64, width], [65, 65, 7]])
    args[index] = json.dumps(config)
    if mode in ('wide', 'thin'):
        del args[-2:]
    else:
        args[-1] = 'fixed_readout.FixedReadoutWorker' if mode == 'prefix' else 'readout_probe_worker.ProbeWorker'
    return args


def serve(folder, card, lock, data, hashes, state):
    paths = (Path(__file__), ROOT / 'fixed_readout.py', ROOT / 'readout_probe_worker.py', ROOT / 'readout_bench.py')
    readout_bench.serve(folder, card, lock, data, {**hashes, **{str(path): sha(path) for path in paths}}, state)


async def run_client(folder, port, secret, data):
    client = bench.Client(f'http://127.0.0.1:{port}', secret, data['examples'])
    mode, budget = folder.name.split('_')[:2]
    width = int(budget[1:])
    expected = steady.reference()
    original = steady.KEYS
    try:
        save(folder / 'health.json', await client.ready())
        if mode == 'probe':
            capture = read(folder / 'capture.json')
            assert capture['width'] == width and max(capture['buckets']) == 64
        if mode == 'prefix' and width < 7:
            assert f'Fixed Prefix Readout enabled: B=7 H=V={width}' in (folder / 'server.log').read_text()
        warm = await steady.load(client, 'warm', 64, 64, 16)
        steady.verify(warm, expected, 16)
        completed = len(warm)
        before = await steady.settled(client, completed)
        if mode == 'probe':
            cases = [('sync', size, size, 128) for size in (1, 16, 37, 64)]
            cases.extend(('mix', size, 3 * size, 64) for size in (19, 64))
        else:
            cases = [('load', size, 3 * size, 64) for size in (16, 64, 64, 16, 16, 64)]
        with (folder / 'results.jsonl').open('x') as output:
            repeats = {}
            for kind, count, total, cap in cases:
                repeat = repeats.get(count, 0)
                repeats[count] = repeat + 1
                label = f'{kind}{count}r{repeat}'
                steady.KEYS = ('arena-15',) if kind == 'sync' else original
                items = await steady.load(client, label, count, total, cap, repeat * 5)
                steady.verify(items, expected, cap)
                completed += total
                after = await steady.settled(client, completed)
                assert not after['num_preemptions_total'] and not after['prefix_cache_hits_total']
                seconds = (max(item['end_ms'] for item in items) - min(item['sent_ms'] for item in items)) / 1000
                row = dict(label=label, repeat=repeat, count=count, cap=cap, results=items, before=before,
                           after=after, seconds=seconds)
                print(json.dumps(row), file=output, flush=True)
                print(now(), mode, width, label, 'reference OK', total, flush=True)
                before = after
        if mode == 'probe':
            save(folder / 'probe_digest.json', {name: sha(folder / name) for name in ('capture.json', 'candidates.jsonl')})
    finally:
        steady.KEYS = original
        await client.session.close()


if __name__ == '__main__':
    work, gpu, width, *modes = sys.argv[1:]
    assert work.isidentifier() and width in ('1', '3', '5', '7') and modes and len(modes) == len(set(modes))
    assert all(mode in ('probe', 'wide', 'prefix', 'thin') for mode in modes)
    assert width != '7' or modes == ['wide']
    steady.command, steady.http.serve, steady.run_client = command, serve, run_client
    steady.run(ROOT / work, int(gpu), [f'{mode}_k{width}' for mode in modes])
