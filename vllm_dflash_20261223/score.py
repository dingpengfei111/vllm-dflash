from collections import Counter
import csv
from decimal import Decimal
from math import isclose
from pathlib import Path
import sys

from audit import lines, read, compare
from pilot import E7, ROOT, SERVICE, aggregate, command, save, sha


def measure(item):
    first, last = (Decimal(str(item['chunks'][index][0])) for index in (0, -1))
    count = len(item['tokens'])
    ttft = first - Decimal(str(item['due_ms']))
    tpot = (last - first) / (count - 1) if count > 1 else Decimal(0)
    index = int(item['prompt'] > 512) + int(item['prompt'] > 2048)
    return dict(ttft=float(ttft), tpot=float(tpot),
                passed=ttft <= (300, 1000, 2000)[index] and tpot <= (30, 35, 40)[index])


def score(work):
    state = read(work / 'status.json')
    assert __debug__ and state['state'] == 'completed' and state['shard'] == 0
    assert state['finished'] == ['off', 'on', 'k5']
    data = read(E7 / 'inputs.json')
    cases = [item for item in data['plans'][0] if item['name'] in SERVICE]
    base = E7 / 'reuse_0/plain'
    assert sha(base / 'results.jsonl') == read(base / 'complete.json')['sha256']
    old = {row['case']: row['results'] for row in lines(base / 'results.jsonl')}
    report, pairs = {}, {}
    devices = set()
    for stage in state['finished']:
        folder = work / stage
        protocol = read(folder / 'protocol.json')
        devices.add(protocol['gpu']['uuid'])
        args = protocol['args']
        assert args == command(stage, args[args.index('--port') + 1])
        assert not (folder / 'dispatch.jsonl').exists()
        assert all(sha(path) == digest for path, digest in protocol['hashes'].items())
        assert sha(folder / 'results.jsonl') == read(folder / 'complete.json')['sha256']
        assert read(folder / 'complete.json')['exit'] == 0
        monitor = lines(folder / 'monitor.jsonl')
        assert monitor and not any(row['others'] for row in monitor)
        before, after = (read(folder / name) for name in ('before.json', 'after.json'))
        assert after['request_success_total'] - before['request_success_total'] == 120
        for counter in ('num_preemptions_total', 'prefix_cache_hits_total'):
            assert after[counter] == before[counter]
        rows = lines(folder / 'results.jsonl')
        stats = aggregate(rows)
        stats['by_case'] = {row['case']: aggregate([row]) for row in rows}
        stats['peak_sample_mib'] = max(row['used_mib'] for row in monitor)
        stats['spec_counts'] = {key: value - before.get(key, 0) for key, value in after.items()
                                if key.startswith('spec_decode_num_') and key.endswith('_total')}
        report[stage] = stats
        elapsed = Decimal(0)
        measurements = []
        for case, row in zip(cases, rows, strict=True):
            assert row['case'] == case['name']
            assert not compare(dict(enumerate(old[case['name']])), dict(enumerate(row['results'])))
            elapsed += max(Decimal(str(item['end_ms'])) for item in row['results']) / 1000
            for index, (item, key, due) in enumerate(zip(row['results'], case['keys'], case['due'], strict=True)):
                assert item['key'] == key and item['due_ms'] == due
                assert len(data['examples'][key]['ids']) == item['prompt']
                assert item['done'] and item['http'] == 200 and item['cached'] == 0
                assert sum(chunk[1] for chunk in item['chunks']) == len(item['tokens'])
                sampled = measure(item)
                measurements.append(sampled)
                pair = pairs.setdefault((case['name'], index), dict(case=case['name'], index=index,
                                         key=key, prompt=item['prompt'], output=len(item['tokens'])))
                pair.update({stage + '_' + name: value for name, value in sampled.items()})
        passed = sum(item['passed'] for item in measurements)
        assert len(measurements) == 120 and passed == stats['passed']
        assert isclose(float(passed / elapsed), stats['goodput'])
        assert isclose(float(sum(item['output'] for item in pairs.values()) / elapsed), stats['tok_s'])
        for metric in ('ttft', 'tpot'):
            assert isclose(sorted(item[metric] for item in measurements)[113], stats[metric])
    assert len(devices) == 1 and len(pairs) == 120
    for stage in state['finished']:
        report[stage]['passed_by_task'] = dict(Counter(item['key'].split('-')[0] for item in pairs.values()
                                                     if item[stage + '_passed']))
    for base in ('off', 'k5'):
        changes = {metric: report['on'][metric] / report[base][metric] - 1
                   for metric in ('goodput', 'tok_s', 'ttft', 'tpot')}
        changes['gained'] = sum(item['on_passed'] and not item[base + '_passed'] for item in pairs.values())
        changes['lost'] = sum(not item['on_passed'] and item[base + '_passed'] for item in pairs.values())
        report['on_vs_' + base] = changes
    with (work / 'paired.csv').open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(next(iter(pairs.values()))))
        writer.writeheader()
        writer.writerows(pairs.values())
    save(work / 'metrics.json', report)
    for key, row in report.items():
        print(key, {metric: value for metric, value in row.items() if metric != 'by_case'})


if __name__ == '__main__':
    score(ROOT / sys.argv[1])
