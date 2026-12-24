from collections import Counter
from hashlib import sha256
from itertools import groupby, zip_longest
import json
from pathlib import Path
import sys


def read(path):
    return json.loads(path.read_text())


def lines(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


def results(folder):
    path = folder / 'results.jsonl'
    assert sha256(path.read_bytes()).hexdigest() == read(folder / 'complete.json')['sha256']
    cases = lines(path)
    assert [case['case'] for case in cases] == ['single', 'two', 'three', 'mixed', 'cancel1', 'cancel2']
    assert [len(case['results']) for case in cases] == [1, 2, 3, 7, 2, 2]
    records = {}
    for case in cases:
        for item in case['results']:
            assert item['http'] == 200 and item['done'] and not item['cached']
            assert item['id'] not in records and item['id'].startswith(case['case'] + '-')
            assert item['finish'] in ('length', 'stop')
            assert sum(count for stamp, count in item['chunks']) == len(item['tokens'])
            records[item['id']] = item
    return records


def compare(reference, observed):
    assert observed.keys() == reference.keys()
    differences = []
    for label, base in reference.items():
        candidate = observed[label]
        assert candidate['key'] == base['key'] and candidate['prompt'] == base['prompt']
        mismatch = next(((pos, left, right) for pos, (left, right) in enumerate(
            zip_longest(base['tokens'], candidate['tokens'])) if left != right), None)
        if mismatch or base['finish'] != candidate['finish']:
            differences.append(dict(id=label, first=mismatch, finish=[base['finish'], candidate['finish']]))
    return differences


def check_trace(folder):
    rows = [row for row in lines(folder / 'dispatch.jsonl')
            if not any('cmpl-warm-' in name for name in row['reqs'])]
    assert rows
    counters = Counter()
    for row in rows:
        planned = row['planned']
        assert row['maximum'] == 7 and planned in (0, 1, 3, 7)
        expected = planned if folder.name == 'on' or not planned else 7
        assert row['width'] == expected and row['padded'] >= row['rows']
        count = len(row['reqs'])
        assert len(set(row['slots'])) == count and count == len(row['scheduled'])
        assert row['rows'] == (count * (1 + expected) if expected else 0)
        if planned == 0:
            assert row['context'] and row['mode'] == 'SKIP_QUERY'
        counters[planned, expected, row['mode']] += 1
    waves = []
    for label in ('cancel1', 'cancel2'):
        wave = [row for row in rows if any(label + '-0' in name for name in row['reqs'])]
        sequence = [key for key, group in groupby(row['planned'] for row in wave)]
        paused = [index for index, row in enumerate(wave)
                  if row['planned'] == 0 and len(row['reqs']) == 4]
        resumed = bool(paused and any(row['planned'] == 7 and len(row['reqs']) == 1
                                       for row in wave[paused[-1]+1:]))
        slots = {index: {slot for row in wave for name, slot in zip(row['reqs'], row['slots'], strict=True)
                         if f'{label}-{index}' in name} for index in range(5)}
        reused = slots[4] & (slots[1] | slots[2] | slots[3])
        waves.append(dict(case=label, path=sequence, paused=len(paused), resumed=resumed, reused=sorted(reused),
                          slots={key: sorted(value) for key, value in slots.items()}))
    return dict(calls=len(rows), verified=sum(row['verified'] for row in rows),
                rows=sum(row['rows'] for row in rows), padded=sum(row['padded'] for row in rows),
                paths={f'{plan}/{width}/{mode}': count for (plan, width, mode), count in sorted(counters.items())},
                waves=waves)


def audit(folders):
    assert __debug__ and len(folders) == 3
    assert [folder.name for folder in folders] == ['plain', 'off', 'on']
    protocols = [read(folder / 'protocol.json') for folder in folders]
    assert len({item['gpu']['uuid'] for item in protocols}) == 1
    assert all(item['batch_invariant'] for item in protocols)
    reference = results(folders[0])
    report = {}
    for folder in folders:
        records = results(folder)
        monitor = lines(folder / 'monitor.jsonl')
        assert monitor and not any(row['others'] for row in monitor)
        before, after = (read(folder / name) for name in ('before.json', 'after.json'))
        assert after['num_preemptions_total'] == before['num_preemptions_total']
        assert after['prefix_cache_hits_total'] == before['prefix_cache_hits_total']
        assert after['num_requests_running'] == after['num_requests_waiting'] == 0
        assert after['request_success_total'] - before['request_success_total'] == len(records)
        entry = dict(requests=len(records), tokens=sum(len(item['tokens']) for item in records.values()),
                     stops=sum(item['finish'] == 'stop' for item in records.values()),
                     differences=compare(reference, records), peak_sample_mib=max(row['used_mib'] for row in monitor))
        if folder.name != 'plain':
            entry['trace'] = check_trace(folder)
        report[folder.name] = entry
    print(json.dumps(report, indent=2))
    assert all(not entry['differences'] for entry in report.values())
    for arm in ('off', 'on'):
        for wave in report[arm]['trace']['waves']:
            assert wave['path'][:4] == [7, 3, 1, 0] and wave['resumed'] and wave['reused'], wave


if __name__ == '__main__':
    audit([Path(arg) for arg in sys.argv[1:]])
