import asyncio
import json
import time

from shared import lines, now, read, save


def workload(scene, fold):
    order = [0, 1, 2, 3, 4, 5, 6, 7] if fold == 0 else [3, 7, 0, 4, 5, 2, 6, 1]
    size = 4 if scene == 'salt' else 8
    docs = [f'{size}k-{index}' for index in order]
    seen = {('A', index) for index in range(4)}
    tasks = []

    def append(index, tenant, due, swap=False):
        query = 'follow' if (index % 2 == 1) != swap else 'ask'
        tasks.append(dict(key=f'{docs[index]}-{query}', salt=tenant, warm=(tenant, index) in seen, due_ms=due))
        seen.add((tenant, index))

    if scene == 'salt':
        for index in range(4):
            append(index, 'B', 50 * index)
        for index in range(4):
            append(index, 'A', 220 + 50 * index)
    else:
        initial = [4, 5, 6, 7, 1, 3, 0, 2]
        if scene == 'waves':
            times = [0, 60, 100, 140, 170, 220, 255, 290] if not fold else [0, 90, 170, 250, 750, 810, 880, 930]
            for index, due in zip(initial, times, strict=True):
                append(index, 'A', due)
        else:
            spacing = {'steady': 1250, 'sustained': 500}[scene]
            for index in initial:
                append(index, 'A', spacing * len(tasks))
            for index in [7, 4, 5, 6, 0, 3, 1, 2]:
                append(index, 'B' if index >= 4 else 'A', spacing * len(tasks), True)
            if scene == 'sustained':
                for index in [0, 1, 2, 3, 4, 6, 7, 5]:
                    append(index, 'C' if index < 4 else 'B', spacing * len(tasks))
    assert len({(task['key'], task['salt']) for task in tasks}) == len(tasks)
    return dict(prime=[name + '-prime' for name in docs[:4]], refresh=scene in ('sustained', 'steady'), tasks=tasks)


def plan(stage):
    policies = ['fcfs', 'native', 'small'] if stage == 'six' else ['fcfs', 'native']
    sequence = [('waves', 0), ('sustained', 0), ('salt', 0), ('steady', 0), ('sustained', 2), ('waves', 2)]
    return [dict(scene=scene, fold=fold, policy=policy, **workload(scene, fold))
            for scene, fold in sequence for policy in (policies[::-1] if fold else policies)]


async def phase(client, folder, name, policy, tasks, reset, limit):
    mode = dict(name=name, policy=policy, reset=reset)
    save(folder / 'phase.json', mode)
    start = time.monotonic()
    batch = [dict(**task, id=f'{folder.name}-{name}-{index}') for index, task in enumerate(tasks)]
    rows = await asyncio.gather(*(client.stream(task, start, limit) for task in batch))
    telemetry = folder / 'telemetry' / (name + '.json')
    for attempt in range(100):
        if telemetry.exists():
            details = read(telemetry)
            if len(details['arrivals']) == len(tasks):
                assert details['phase'] == mode
                return rows, details
        await asyncio.sleep(.025)
    raise TimeoutError(f'Missing scheduler drain: {name}')


async def evaluate(client, folder):
    expected = {row['key']: row for row in lines(folder.parent / 'reference/results.jsonl')}
    sequence = read(folder.parent / (folder.name + '-plan.json'))
    warmup = [dict(key=f'4k-{index}-prime', salt='warmup', due_ms=0) for index in range(4)]
    rows, details = await phase(client, folder, 'warmup', 'fcfs', warmup, True, 8)
    save(folder / 'warmup.json', rows)
    capacity = read(folder / 'capacity.json')
    assert details['free'] == capacity['blocks'] - 1
    with (folder / 'results.jsonl').open('x') as stream:
        for ordinal, case in enumerate(sequence, 1):
            label = f'case{ordinal:02}'
            policy = case['policy']
            print(now(), folder.name, label, case['scene'], case['fold'], policy, flush=True)
            seed = [dict(key=key, salt='A', due_ms=0) for key in case['prime']]
            primed, details = await phase(client, folder, label + '-seed', policy, seed, True, 1)
            assert not any(row['cached'] for row in primed), 'unclean seed'
            cost = max(row['end_ms'] for row in primed)
            if case['refresh']:
                refreshed, details = await phase(client, folder, label + '-reuse', policy, seed, False, 1)
                assert all(row['cached'] > 0 for row in refreshed), 'missing seed hit'
                primed.extend(refreshed)
                cost += max(row['end_ms'] for row in refreshed)
            before = await client.metrics()
            rows, details = await phase(client, folder, label + '-run', policy, case['tasks'], False, 64)
            for attempt in range(20):
                after = await client.metrics()
                if after['request_success_total'] - before['request_success_total'] == len(rows):
                    break
                await asyncio.sleep(.05)
            delta = {key: value - before.get(key, 0) for key, value in after.items() if value != before.get(key, 0)}
            elapsed = max(row['end_ms'] for row in rows) / 1000
            errors = [row['id'] for row in rows if any(row[key] != expected[row['key']][key] for key in ('tokens', 'finish'))]
            isolation = [row['id'] for row in rows if case['scene'] == 'salt' and bool(row['cached']) != row['warm']]
            report = dict(label=label, scene=case['scene'], policy=policy, fold=case['fold'], elapsed=elapsed,
                          seed_s=cost / 1000, primed=primed, results=rows, scheduler=details, metrics=delta,
                          errors=errors, isolation=isolation, at=now())
            print(json.dumps(report), file=stream, flush=True)
            speed = sum(len(row['tokens']) for row in rows) / elapsed
            print(f'{speed:.2f} tok/s, cached={sum(row["cached"] for row in rows)}, stats={details["stats"]}', flush=True)
            assert not errors and not isolation and details['free'] == capacity['blocks'] - 1, (errors, isolation, details['free'])
            save(folder / 'progress.json', dict(done=ordinal, total=len(sequence), latest=label, at=now()))
