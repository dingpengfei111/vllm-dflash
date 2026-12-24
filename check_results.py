import csv
import json
import math
from collections import defaultdict
from pathlib import Path


ROOT = Path(__file__).resolve().parent / 'vllm_dflash_20261223'
COUNTS = (8, 16, 24, 32, 48, 64)
ARMS = [(0, 'plain'), (7, 'full')] + [
    (budget, arm) for budget in (1, 3, 5) for arm in ('wide', 'narrow', 'prefix')
]


def key(row):
    return int(row['count']), int(row['budget']), row['arm']


def check_offline():
    with (ROOT.parent / 'offline/batches.csv').open(newline='') as stream:
        batches = list(csv.DictReader(stream))
    methods = ('base', 'dflash-7', 'dflash-7-fast', 'dflash-7-fast-5x3')
    if len(batches) != 88:
        raise ValueError('Expected 22 offline batches per method')
    for size in (1, 4, 8):
        rates = {}
        for method in methods:
            rows = [row for row in batches if row['method'] == method and int(row['batch_size']) == size]
            if sorted(int(row['batch']) for row in rows) != list(range(16 // size)):
                raise ValueError(f'Incomplete offline series: {method}, B={size}')
            if any(int(row['requests']) != size or int(row['reference_matches']) != size
                   or not 0 < float(row['seconds']) < math.inf for row in rows):
                raise ValueError('Offline request, reference or duration mismatch')
            total = sum(int(row['output_tokens']) for row in rows)
            if total != 2253:
                raise ValueError('Offline output count changed')
            if method in ('dflash-7', 'dflash-7-fast'):
                counts = tuple(sum(int(row[field]) for row in rows) for field in ('drafts', 'proposed', 'accepted'))
                if counts != (1214, 8498, 1042):
                    raise ValueError(f'Fixed-K counts changed: {counts}')
            rates[method] = total / math.fsum(float(row['seconds']) for row in rows)
        baseline, tiled = rates['dflash-7'], rates['dflash-7-fast']
        print(f'Offline B={size}, K=7: {baseline:.2f} -> {tiled:.2f} tok/s ({100*(tiled/baseline-1):+.2f}%)')


def check_matches(samples):
    remaining = {(case, run) for case, group in samples.items() for run in group}
    with (ROOT / 'matches.csv').open(newline='') as stream:
        for row in csv.DictReader(stream):
            case, run = key(row), row['run']
            if (case, run) not in remaining or int(row['output']) != samples[case][run]['output']:
                raise ValueError(f'Unexpected service record: {case}, {run}')
            remaining.remove((case, run))
            if any(int(row[field]) != case[0] * 4 for field in ('requests', 'token_matches', 'finish_matches')):
                raise ValueError(f'Reported mismatch: {case}, {run}')
    if remaining:
        raise ValueError('Missing reference comparison records')


def main():
    check_offline()
    samples = defaultdict(dict)
    for card in json.loads((ROOT / 'cards.json').read_text()):
        group = samples[key(card)]
        if card['run'] in group or not 0 < card['wall_ms'] < math.inf:
            raise ValueError(f'Invalid sample: {key(card)}')
        group[card['run']] = card
    with (ROOT / 'unified_matrix02.csv').open(newline='') as stream:
        rows = list(csv.DictReader(stream))
    expected = {(count, budget, arm) for count in COUNTS for budget, arm in ARMS}
    if len(rows) != len(expected) or {key(row) for row in rows} != expected or samples.keys() != expected:
        raise ValueError('Incomplete benchmark matrix')

    check_matches(samples)
    rates = {}
    for case, group in samples.items():
        if set(group) != {'uni_a02', 'uni_b02', 'uni_c02'}:
            raise ValueError(f'Missing run: {case}')
        rates[case] = 1000 * sum(item['output'] for item in group.values()) / math.fsum(
            item['wall_ms'] for item in group.values())

    for row in rows:
        count, budget, arm = case = key(row)
        group = samples[case]
        totals = {field: sum(item[field] for item in group.values()) for field in (
            'wall_ms', 'output', 'steps', 'accepted', 'verified', 'drafts', 'scheduled', 'jit', 'diag_jit')}
        totals.update(requests=count * 4 * len(group), tok_s=rates[case],
                      goodput=1000 * int(row['passed']) / totals['wall_ms'])
        if totals['verified']:
            totals['acceptance'] = totals['accepted'] / totals['verified']
        for base, width in [('plain', 0), ('full', 7), ('wide', budget)]:
            reference = count, width, base
            if reference not in samples:
                continue
            pairs = [(item, samples[reference][run]) for run, item in group.items()]
            if any(item['output'] != prior['output'] for item, prior in pairs):
                raise ValueError(f'Unequal output counts: {case} vs {base}')
            totals[f'vs_{base}'] = 100 * (rates[case] / rates[reference] - 1)
            totals[f'wins_{base}'] = sum(item['wall_ms'] < prior['wall_ms'] for item, prior in pairs)
        for field, value in totals.items():
            if not math.isclose(value, float(row[field]), rel_tol=1e-10, abs_tol=1e-10):
                raise ValueError(f'{case} {field}: {value} != {row[field]}')
        if count == 24 and budget == 1:
            print(f'{arm}: {rates[case]:.2f} tok/s ({totals["vs_wide"]:+.2f}% vs Wide)')
    print(f'PASS: {len(rows)} configurations, {sum(int(row["requests"]) for row in rows):,} requests, '
          f'{sum(int(row["output"]) for row in rows):,} output tokens (aggregate checks)')


if __name__ == '__main__':
    main()
