import json
from pathlib import Path
import random
import sys

import fixed_bench
import joint_bench
from fixed_bench import ROOT, bench, now, read, save, sha, steady


ORDERS = (('prefix', 'wide', 'thin', 'plain', 'full', 'repeat'),
          ('thin', 'repeat', 'full', 'wide', 'prefix', 'plain'),
          ('full', 'plain', 'prefix', 'repeat', 'thin', 'wide'))
WIDTHS = {'wide': '7/3', 'thin': '3/3', 'prefix': '7/3', 'full': '7/7'}
CAP = 96


def reference():
    expected = {}
    for shard in range(4):
        for item in bench.reference(shard)['q2']:
            previous = expected.setdefault(item['key'], item)
            assert (previous['tokens'], previous['finish']) == (item['tokens'], item['finish'])
    return expected


def design():
    keys = sorted(reference())
    questions, code, documents = [[key for key in keys if key.startswith(prefix)]
                                  for prefix in ('arena-', 'code-', 'doc-')]
    generator = random.Random(20261224)
    generator.shuffle(code)
    generator.shuffle(questions)
    short = [key for index in range(32) for key in (questions[index % len(questions)], code[index])]
    generator.shuffle(short)
    mixed = short.copy()
    for index, key in zip((6, 17, 27, 37, 48, 57), documents, strict=True):
        mixed[index] = key
    return [dict(name='short', keys=short, due=[0] * 64),
            dict(name='burst', keys=mixed, due=[(index // 16) * 150 for index in range(64)]),
            dict(name='paced', keys=mixed, due=[index * 1000 / 24 for index in range(64)]),
            dict(name='light', keys=mixed[:32], due=[index * 1000 / 6 for index in range(32)])]


def mode_for(stage):
    name = stage.split('_')[0]
    return 'prefix' if name == 'repeat' else name


def command(stage, port):
    mode = mode_for(stage)
    args = fixed_bench.command('thin_k3' if mode == 'thin' else 'wide_k3', port)
    index = args.index('--speculative-config')
    if mode == 'plain':
        del args[index:index + 2]
        position = args.index('--compilation-config') + 1
        config = json.loads(args[position])
        config['max_decode_cudagraph_capture_tokens'] = 64
        args[position] = json.dumps(config)
    elif mode == 'full':
        config = json.loads(args[index + 1])
        del config['num_speculative_tokens_per_batch_size']
        args[index + 1] = json.dumps(config)
    return args + ['--worker-cls', 'mixed_worker.MixedWorker', '--additional-config', json.dumps(dict(mixed_mode=mode))]


def check_paths(folder, cases):
    mode = mode_for(folder.name)
    paths = read(folder / 'mixed_paths.json')
    labels = {'test' + case['name'] for case in cases}
    assert paths['mode'] == mode and paths['calls'] and set(paths['batches']) == labels, paths
    assert all(0 < int(size) <= 64 for counts in paths['batches'].values() for size in counts)
    if mode == 'plain':
        assert not paths['widths']
    else:
        assert set(paths['widths']) == labels and all(set(counts) == {WIDTHS[mode]} for counts in paths['widths'].values()), paths['widths']
    if mode == 'prefix':
        assert 'Fixed Prefix Readout enabled: B=7 H=V=3' in (folder / 'server.log').read_text()
    return paths


def serve(folder, card, lock, data, hashes, state):
    plan = folder.parent / 'cases.json'
    if not plan.exists():
        save(plan, design())
    paths = [ROOT.parent / name for name in joint_bench.FILES]
    paths.extend([Path(__file__), plan, ROOT / 'joint_bench.py', ROOT / 'joint_worker.py',
                  ROOT / 'shape_worker.py', ROOT / 'mixed_worker.py',
                  ROOT / 'runtime/lib/python3.11/site-packages/vllm/model_executor/determinism/batch_invariant.py'])
    fixed_bench.serve(folder, card, lock, data, {**hashes, **{str(path): sha(path) for path in paths}}, state)


async def run_client(folder, port, secret, data):
    client = bench.Client(f'http://127.0.0.1:{port}', secret, data['examples'])
    cases = read(folder.parent / 'cases.json')
    expected = reference()
    kernels = {}
    history = []

    def checkpoint(label):
        cache = {str(item.relative_to(folder)): item.stat().st_mtime_ns for item in (folder / 'triton').rglob('*.cubin')}
        assert cache
        history.append(dict(label=label, total=len(cache), changed=[key for key in cache if cache[key] != kernels.get(key)]))
        kernels.update(cache)

    try:
        save(folder / 'health.json', await client.ready())
        warm = await steady.load(client, 'warm', 64, 64, 16)
        steady.verify(warm, expected, 16)
        completed = len(warm)
        before = await steady.settled(client, completed)
        checkpoint('warm')
        with (folder / 'results.jsonl').open('x') as output:
            for phase in ('prime0', 'prime1', 'test'):
                for case in cases:
                    label = phase + case['name']
                    row = await bench.replay(client, dict(case, name=label), CAP)
                    steady.verify(row['results'], expected, CAP)
                    completed += len(row['results'])
                    after = await steady.settled(client, completed)
                    assert not after['num_preemptions_total'] and not after['prefix_cache_hits_total']
                    checkpoint(label)
                    if phase == 'test':
                        row.update(case=case['name'], before=before, after=after)
                        print(json.dumps(row), file=output, flush=True)
                    before = after
                print(now(), folder.name, phase, 'reference OK', completed, 'kernels', len(kernels), flush=True)
        await bench.replay(client, dict(name='flush', keys=['code-5'], due=[0]), 4)
        save(folder / 'jit.json', history)
        check_paths(folder, cases)
        save(folder / 'digest.json', {name: sha(folder / name) for name in ('mixed_paths.json', 'kernel.json', 'jit.json')})
    finally:
        await client.session.close()


if __name__ == '__main__':
    work, gpu, lane = sys.argv[1:]
    assert work.isidentifier() and int(lane) in range(3)
    steady.command, steady.http.serve, steady.run_client = command, serve, run_client
    steady.run(ROOT / work, int(gpu), list(ORDERS[int(lane)]))
