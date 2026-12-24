import json
from pathlib import Path
import sys

import shape_bench as base
from shape_bench import ROOT, read, save, sha, steady


SOURCE = ROOT / 'shape_scan02/probe_k3'
MODES = ('wide', 'prefix', 'shape')
BACKENDS = ('legacy', 'stock')
FILES = ('vllm_gemm_20261214/validate.py', 'vllm_gemm_20261214/small_gemm.py',
         'vllm_gemm_20261214/micro/attempt1/search/choices.json', 'vllm_spec_20261214/kernels/tuning.py',
         'vllm_spec_20261214/micro/tiled.py', 'vllm_spec_20261214/micro/search/attempt1/invariant/choices.json',
         'labram_serving_gemm_20261209_retry1/code/common.py', 'vllm_phase_20261214/selective.py')


def plan(lane):
    order = MODES[lane:] + MODES[:lane]
    return [f'{mode}_k3_{backend}' for index, mode in enumerate(order)
            for backend in (BACKENDS if (lane + index) % 2 == 0 else BACKENDS[::-1])]


def command(stage, port, routes):
    mode, budget, backend = stage.split('_')[:3]
    assert mode in MODES and budget == 'k3' and backend in BACKENDS
    args = base.command('wide_k3', port)
    config = dict(readout=mode, backend=backend)
    if mode == 'shape':
        config['prefix_rows'] = routes
    return args + ['--worker-cls', 'joint_worker.JointWorker', '--additional-config', json.dumps(config, sort_keys=True)]


def check_paths(folder, routes):
    mode, budget, backend = folder.name.split('_')[:3]
    log = read(folder / 'joint_paths.json')
    assert log['backend'] == backend and bool(log['calls']) == (backend == 'legacy')
    sizes = {int(size) for size in routes}
    if mode == 'wide':
        sizes = {size // 3 * 7 for size in sizes}
    elif mode == 'shape':
        sizes = set(routes.values())
        assert read(folder / 'projected.json') == routes
    expected = {}
    for size in sizes:
        kernel = None
        if backend == 'legacy' and size <= 128:
            kernel = [151936, 4096]
            if size > 8:
                kernel.append(max(16, 1 << (size - 1).bit_length()))
        expected[str(size)] = kernel
    assert log['head'] == expected, (log['head'], expected)
    if backend == 'legacy':
        assert read(folder / 'kernel.json')['limit'] == 128
        assert any(not key.startswith('(151936,') for key in log['calls'])
    return log


async def run_client(folder, port, secret, data):
    await base.run_client(folder, port, secret, data)
    check_paths(folder, read(folder.parent / 'routes.json'))
    paths = ['joint_paths.json']
    if folder.name.split('_')[2] == 'legacy':
        paths.append('kernel.json')
    save(folder / 'joint_digest.json', {name: sha(folder / name) for name in paths})


def serve(folder, card, lock, data, hashes, state):
    routes = folder.parent / 'routes.json'
    if not routes.exists():
        save(routes, read(SOURCE / 'scan.json')['routes'])
    paths = [ROOT.parent / name for name in FILES]
    paths.extend([Path(__file__), ROOT / 'joint_worker.py', ROOT / 'shape_bench.py', routes, SOURCE / 'scan.json'])
    base.serve(folder, card, lock, data, {**hashes, **{str(path): sha(path) for path in paths}}, state)


if __name__ == '__main__':
    work, gpu, lane = sys.argv[1:]
    assert work.isidentifier() and int(lane) in range(3)
    assert sha(SOURCE / 'scan.json') == read(SOURCE / 'shape_digest.json')['scan.json']
    routes = read(SOURCE / 'scan.json')['routes']
    steady.command = lambda stage, port: command(stage, port, routes)
    steady.http.serve = serve
    steady.run_client = run_client
    steady.run(ROOT / work, int(gpu), plan(int(lane)))
