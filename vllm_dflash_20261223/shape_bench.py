import json
from pathlib import Path
import sys

import fixed_bench as base
from fixed_bench import ROOT, read, save, sha, steady


def command(stage, port, routes=None):
    mode = stage.split('_')[0]
    args = base.command('prefix_k3' if mode == 'shape' else stage, port)
    if mode == 'probe':
        args[-1] = 'shape_worker.ShapeProbeWorker'
    if mode == 'shape':
        assert routes
        args[-1] = 'shape_worker.ShapeWorker'
        args.extend(['--additional-config', json.dumps(dict(prefix_rows=routes), sort_keys=True)])
    return args


async def run_client(folder, port, secret, data):
    await base.run_client(folder, port, secret, data)
    mode = folder.name.split('_')[0]
    if mode in ('shape', 'probe'):
        paths = ['projected.json']
        if mode == 'probe':
            paths.append('scan.json')
            routes = read(folder / 'scan.json')['routes']
        else:
            routes = read(folder.parent / 'routes.json')
        assert routes == read(folder / 'projected.json')
        save(folder / 'shape_digest.json', {name: sha(folder / name) for name in paths})


def serve(folder, card, lock, data, hashes, state):
    paths = [Path(__file__), ROOT / 'shape_worker.py', ROOT / 'runtime/lib/python3.11/site-packages/vllm/model_executor/determinism/batch_invariant.py']
    if folder.name.startswith('shape_'):
        paths.append(folder.parent / 'routes.json')
    base.serve(folder, card, lock, data, {**hashes, **{str(path): sha(path) for path in paths}}, state)


if __name__ == '__main__':
    work, gpu, source, *modes = sys.argv[1:]
    assert work.isidentifier() and modes and len(modes) == len(set(modes))
    routes = None
    if source == 'scan':
        assert modes == ['probe']
    else:
        assert source.isidentifier() and set(modes) <= {'wide', 'prefix', 'shape', 'thin'}
        status = read(ROOT / source / 'status.json')
        assert status['state'] == 'completed'
        folder = ROOT / source / status['finished'][0]
        assert sha(folder / 'scan.json') == read(folder / 'shape_digest.json')['scan.json']
        routes = read(folder / 'scan.json')['routes']
    def start(folder, *args):
        if routes and not (folder.parent / 'routes.json').exists():
            save(folder.parent / 'routes.json', routes)
        serve(folder, *args)
    steady.command = lambda stage, port: command(stage, port, routes)
    steady.http.serve = start
    steady.run_client = run_client
    steady.run(ROOT / work, int(gpu), [f'{mode}_k3' for mode in modes])
