import json
from pathlib import Path
import sys

import e7_batch as bench
import steady
from launch import ROOT, read, sha


MODELS = {
    'v1': ROOT.parent / 'vllm_spec_20261214/models/dflash',
    'spark': ROOT.parent / 'vllm_spec_20261214/models/dspark',
    'v2': ROOT / 'models/dflash2',
}


def command(stage, port):
    model, group, policy = stage.split('_')[:3]
    assert group in bench.SHARDS and policy in ('k5', 'on', 'off')
    assert model != 'spark' or policy != 'on'
    args = bench.command(f'{policy}_{group}', port)
    index = args.index('--speculative-config') + 1
    config = json.loads(args[index])
    config.update(method='dspark' if model == 'spark' else 'dflash', model=str(MODELS[model]))
    args[index] = json.dumps(config)
    return args


def serve(folder, card, lock, data, hashes, state):
    model = MODELS[folder.name.split('_')[0]]
    receipt = model / 'verified.json'
    weights = model / 'model.safetensors'
    assert sha(weights) == read(receipt)['sha256']
    paths = (Path(__file__), receipt, model / 'config.json')
    bench.serve(folder, card, lock, data, {**hashes, **{str(path): sha(path) for path in paths}}, state)


if __name__ == '__main__':
    work, gpu, group, *arms = sys.argv[1:]
    assert work.isidentifier() and group in bench.SHARDS and arms and len(arms) == len(set(arms))
    stages = []
    for arm in arms:
        name, policy = arm.split(':')
        stage = f'{name}_{group}_{policy}'
        command(stage, 0)
        assert (MODELS[name] / 'verified.json').exists()
        stages.append(stage)
    steady.command = command
    steady.http.serve = serve
    steady.run_client = bench.run_client
    steady.run(ROOT / work, int(gpu), stages)
