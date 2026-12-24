from collections import Counter, defaultdict
import csv
from statistics import median
import sys

from audit import lines
from readout_pairs import sql_check
from steady_report import p95
from unified_bench import ARMS, COUNTS, ORDERS, ROOT, budget, command, design, read, save, sha, steady


def audit_stage(folder, lane, reference):
    width = budget(folder.name)
    cases = list(design(folder.name, lane))
    protocol = read(folder / 'protocol.json')
    args = protocol['args']
    assert protocol['batch_invariant'] and args == command(folder.name, args[args.index('--port') + 1])
    assert protocol['gpu']['name'] == 'NVIDIA A100 80GB PCIe'
    complete = read(folder / 'complete.json')
    assert complete['exit'] == 0 and complete['sha256'] == sha(folder / 'results.jsonl')
    kernel = read(folder / 'kernel.json')
    assert kernel['limit'] == 128
    for base, hashes in [(folder, read(folder / 'digest.json')), (ROOT, protocol['hashes']), (ROOT, kernel['hashes'])]:
        for name, digest in hashes.items():
            assert sha(base / name) == digest, name
    monitor = lines(folder / 'monitor.jsonl')
    assert monitor and not any(sample['others'] for sample in monitor)
    trace = read(folder / 'execution.json')
    assert trace['budget'] == width and trace['kernel_calls'] > 0
    grouped = defaultdict(list)
    for entry in trace['steps']:
        grouped[entry['label']].append(entry)
    assert list(grouped) == [case['label'] for case in cases]
    jit = read(folder / 'jit.json')
    assert [item['label'] for item in jit] == ['warm', *grouped]
    records = lines(folder / 'results.jsonl')
    assert len(records) == sum(case['phase'] != 'prime' for case in cases)
    source = iter(records)
    completed = 64
    samples = {}
    diagnostics = 0
    for case, checkpoint in zip(cases, jit[1:], strict=True):
        steps = grouped[case['label']]
        arm, count, phase = case['arm'], case['count'], case['phase']
        expected = [width if arm == 'narrow' else 7, width if arm in ('prefix', 'narrow') else 7]
        for entry in steps:
            assert entry['arm'] == arm and 0 < entry['count'] <= count
            assert entry['timed'] == (phase == 'diag') == ('target_ms' in entry)
            assert 0 <= entry['verified'] <= width * entry['count']
            assert entry.get('planned', 0) in (0, width)
            if entry.get('planned'):
                assert entry['padded'] >= entry['count']
                assert [entry['backbone'], entry['head']] == expected == trace['shapes'][f"{arm}:{entry['padded']}"]
            else:
                assert 'head' not in entry
        if width:
            assert any(entry['planned'] for entry in steps)
        completed += case['total']
        if phase == 'prime':
            continue
        record = next(source)
        assert all(record[key] == value for key, value in case.items())
        items = record['results']
        steady.verify(items, reference, case['cap'])
        assert len(items) == case['total'] == len({item['id'] for item in items})
        for index, item in enumerate(sorted(items, key=lambda value: int(value['id'].split('-')[-1]))):
            assert item['id'] == f"{case['label']}-{index}"
            assert item['key'] == steady.KEYS[(index + case['offset']) % len(steady.KEYS)]
            times = [item['sent_ms'], *[stamp for stamp, size in item['chunks']], item['end_ms']]
            assert times == sorted(times) and times[1] == item['first_ms'] and item['prompt'] <= 512
        delta = Counter(record['after'])
        delta.subtract(record['before'])
        assert record['after']['request_success_total'] == completed and delta['request_success_total'] == len(items)
        assert delta['generation_tokens_total'] == sum(len(item['tokens']) for item in items)
        assert delta['prompt_tokens_total'] == sum(item['prompt'] for item in items)
        assert not record['after']['num_preemptions_total'] and not record['after']['prefix_cache_hits_total']
        if phase == 'diag':
            diagnostics += len(items)
            samples[width, count, arm] = dict(diag=[entry for entry in steps if entry['count'] == count
                and not entry['prefill'] and entry['verified'] == count * width and entry.get('planned', 0) == width],
                diag_jit=len(checkpoint['changed']))
            continue
        accepted, verified, drafts = [int(delta[f'spec_decode_num_{field}_total'])
                                      for field in ('accepted_tokens', 'verified_tokens', 'drafts')]
        assert 0 <= accepted <= verified <= width * drafts and bool(verified) == bool(width)
        assert delta['spec_decode_num_accepted_tokens_per_pos_total'] == accepted
        assert delta['spec_decode_num_verified_tokens_per_pos_total'] == verified
        duration = max(item['end_ms'] for item in items) - min(item['sent_ms'] for item in items)
        samples[width, count, arm].update(record=record, wall_ms=duration, jit=len(checkpoint['changed']),
            output=sum(len(item['tokens']) for item in items), steps=len(steps), accepted=accepted,
            verified=verified, drafts=drafts, scheduled=sum(entry['count'] for entry in steps))
    return protocol['gpu']['uuid'], samples, diagnostics


def pool(key, parts):
    width, count, arm = key
    records = [part['record'] for part in parts]
    items = [item for record in records for item in record['results']]
    fields = ('output', 'wall_ms', 'accepted', 'verified', 'drafts', 'jit', 'diag_jit', 'steps', 'scheduled')
    totals = {name: sum(part[name] for part in parts) for name in fields}
    first = [item['first_ms'] - item['sent_ms'] for item in items]
    per_token = [(item['chunks'][-1][0] - item['first_ms']) / max(1, len(item['tokens']) - 1) for item in items]
    passed = sum(initial <= 300 and following <= 30 for initial, following in zip(first, per_token, strict=True))
    diag = [entry for part in parts for entry in part['diag']]
    timings = {name: median(entry[name] for entry in diag) if diag and (width or name != 'draft_ms') else None
               for name in ('draft_ms', 'target_ms', 'sample_ms')}
    stats = dict(count=count, budget=width, arm=arm, requests=len(items), tok_s=1000 * totals['output'] / totals['wall_ms'],
                 passed=passed, goodput=1000 * passed / totals['wall_ms'], ttft=p95(first), tpot=p95(per_token),
                 acceptance=totals['accepted'] / totals['verified'] if width else None,
                 tokens_per_step=totals['output'] / totals['steps'], tokens_per_slot=totals['output'] / totals['scheduled'],
                 diag_steps=len(diag), **timings, **totals)
    sql_check(records, stats, True)
    return stats


def compare(samples):
    results = {key: pool(key, parts) for key, parts in samples.items()}
    for key, stats in results.items():
        width, count, arm = key
        for base, other in [('wide', (width, count, 'wide')), ('plain', (0, count, 'plain')), ('full', (7, count, 'full'))]:
            if other not in results:
                stats[f'vs_{base}'] = stats[f'wins_{base}'] = None
                continue
            pairs = list(zip(samples[key], samples[other], strict=True))
            assert all(current['output'] == prior['output'] for current, prior in pairs)
            stats[f'vs_{base}'] = 100 * (stats['tok_s'] / results[other]['tok_s'] - 1)
            stats[f'wins_{base}'] = sum(current['wall_ms'] < prior['wall_ms'] for current, prior in pairs)
        stats['matched_wide_counts'] = None if width in (0, 7) else sum(
            all(current[name] == prior[name] for name in ('accepted', 'verified', 'drafts'))
            for current, prior in zip(samples[key], samples[width, count, 'wide'], strict=True))
    return results


def report(names, tag):
    samples = defaultdict(list)
    devices = []
    diagnostics = 0
    for lane, name in enumerate(names):
        work = ROOT / name
        state = read(work / 'status.json')
        assert state['state'] == 'completed' and tuple(stage.split('_')[0] for stage in state['finished']) == ORDERS[lane]
        assert read(work / 'cases.json') == {stage: list(design(stage, lane)) for stage in ORDERS[lane]}
        cards = set()
        for stage in state['finished']:
            card, cells, measured = audit_stage(work / stage, lane, steady.reference())
            cards.add(card)
            diagnostics += measured
            for key, cell in cells.items():
                samples[key].append(cell)
        assert len(cards) == 1
        devices.extend(cards)
    assert len(set(devices)) == len(names) == 3 and all(len(parts) == 3 for parts in samples.values())
    results = compare(samples)
    matrix = [results[width, count, arm] for count in COUNTS for width, arms in
              [(0, ['plain']), (7, ['full']), (1, ARMS), (3, ARMS), (5, ARMS)] for arm in arms]
    requests = sum(row['requests'] for row in matrix)
    assert requests == 25344 and diagnostics == 6336
    with (ROOT / f'unified_matrix{tag}.csv').open('w', newline='') as output:
        writer = csv.DictWriter(output, fieldnames=matrix[0])
        writer.writeheader()
        writer.writerows(matrix)
    cards = [dict(count=count, budget=width, arm=arm, run=name, diag_steps=len(part['diag']),
                  **{field: value for field, value in part.items() if field not in ('record', 'diag')})
             for (width, count, arm), parts in samples.items() for name, part in zip(names, parts, strict=True)]
    save(ROOT / f'unified_metrics{tag}.json', dict(runs=names, devices=devices, requests=requests,
         diagnostics=diagnostics, matrix=matrix, cards=cards))
    print('requests', requests, 'diagnostics', diagnostics, 'formal JIT', sum(row['jit'] for row in matrix))
    for count in COUNTS:
        for width in (1, 3, 5):
            wide, narrow, prefix = [results[width, count, arm] for arm in ARMS]
            print(f"| {count} | {width} | {results[0, count, 'plain']['tok_s']:.2f} | {results[7, count, 'full']['tok_s']:.2f} "
                  f"| {wide['tok_s']:.2f} | {narrow['tok_s']:.2f} ({narrow['vs_wide']:+.2f}%, {narrow['wins_wide']}/3) "
                  f"| {prefix['tok_s']:.2f} ({prefix['vs_wide']:+.2f}%, {prefix['wins_wide']}/3) |")


if __name__ == '__main__':
    report(sys.argv[2:], sys.argv[1])
