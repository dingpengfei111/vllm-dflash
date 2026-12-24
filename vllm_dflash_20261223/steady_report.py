import json
import math
import statistics
import sys
from collections import Counter, defaultdict
from pathlib import Path

from steady import KEYS, ORDERS, ROOT, command, read, reference, save, sha, verify


def rows(path):
    with path.open() as source:
        return list(map(json.loads, source))


def p95(values):
    return sorted(values)[math.ceil(len(values) * .95) - 1]


def cell(row, expected, budget):
    items = row['results']
    count = row['count']
    verify(items, expected, 64)
    assert len(items) == count * 4
    for index, item in enumerate(sorted(items, key=lambda item: int(item['id'].split('-')[-1]))):
        assert item['key'] == KEYS[(index + row['repeat'] * 5) % len(KEYS)]
        assert item['id'] == f"run{row['repeat']}c{count}-{index}"
    delta = Counter(row['after'])
    delta.subtract(row['before'])
    assert delta['request_success_total'] == len(items)
    assert not delta['num_preemptions_total'] and not delta['prefix_cache_hits_total']
    verified = int(delta['spec_decode_num_verified_tokens_total'])
    accepted = int(delta['spec_decode_num_accepted_tokens_total'])
    drafts = int(delta['spec_decode_num_drafts_total'])
    assert 0 < accepted <= verified <= drafts * budget
    assert delta['spec_decode_num_accepted_tokens_per_pos_total'] == accepted
    assert delta['spec_decode_num_verified_tokens_per_pos_total'] == verified
    left = sorted(item['end_ms'] for item in items)[count - 1]
    right = max(item['sent_ms'] for item in items)
    assert left < right
    duration = max(item['end_ms'] for item in items) - min(item['sent_ms'] for item in items)
    total = sum(len(item['tokens']) for item in items)
    central = sum(size for item in items for stamp, size in item['chunks'] if left < stamp <= right)
    overlap = sum(max(0, min(right, item['end_ms']) - max(left, item['sent_ms'])) for item in items)
    assert 0 < overlap <= count * (right - left) + 1e-6
    return dict(repeat=row['repeat'], count=count, requests=len(items), tokens=total, wall_ms=duration,
                window_ms=right-left, window_tokens=central, slot_ms=overlap, accepted=accepted,
                verified=verified, drafts=drafts, full_tps=1000 * total / duration,
                window_tps=1000 * central / (right-left))


def aggregate(cells, items):
    def total(name):
        return sum(part[name] for part in cells)

    first = [item['first_ms'] - item['sent_ms'] for item in items]
    after = [(item['chunks'][-1][0] - item['first_ms']) / max(1, len(item['tokens']) - 1)
             for item in items]
    good = sum(initial <= 300 and following <= 30 for initial, following in zip(first, after, strict=True))
    assert max(item['prompt'] for item in items) <= 512
    return dict(requests=len(items), tokens=total('tokens'), wall_ms=total('wall_ms'),
                full_tps=1000 * total('tokens') / total('wall_ms'),
                window_tps=1000 * total('window_tokens') / total('window_ms'),
                window_ms_per_token=total('window_ms') / total('window_tokens'),
                full_ms_per_token=total('wall_ms') / total('tokens'),
                inflight=total('slot_ms') / total('window_ms'),
                accepted=total('accepted'), verified=total('verified'), drafts=total('drafts'),
                acceptance=total('accepted') / total('verified'), ttft95=p95(first), tpot95=p95(after),
                good=good, goodput=1000 * good / total('wall_ms'), cells=cells)


def diagnostic(folder, expected, budget, width):
    responses = read(folder / 'diag_responses.json')
    verify(responses, expected, 32)
    per_request = {item['id']: dict(key=item['key'], accepted=0, verified=0) for item in responses}
    assert len(per_request) == 112
    by_count = defaultdict(list)
    for entry in rows(folder / 'diagnostic.jsonl'):
        assert entry['maximum'] == 7 and entry['planned'] in (0, budget)
        ids = ['-'.join(request.split('-')[1:3]) for request in entry['ids']]
        count = int(ids[0].split('-')[0][4:])
        assert all(request.startswith(f'diag{count}-') for request in ids)
        if entry['planned']:
            assert entry['width'] == width and entry['rows'] == len(ids) * (width + 1)
            assert entry['padded'] >= entry['rows']
        else:
            assert not entry.get('rows')
        for request, verified, sampled in zip(ids, entry['verified'], entry['sampled'], strict=True):
            assert 0 <= verified <= budget and 0 <= sampled <= verified + 1
            per_request[request]['verified'] += verified
            per_request[request]['accepted'] += max(0, sampled - 1)
        by_count[count].append(entry)
    assert all(item['verified'] for item in per_request.values())
    result = {}
    for count in ORDERS[0]:
        entries = by_count[count]
        full = [entry for entry in entries if entry['planned'] == budget and len(entry['ids']) == count
                and entry['verified'] == [budget] * count and entry['scheduled'] == [budget + 1] * count]
        times = {name: statistics.median(entry[name] for entry in full) if full else None
                 for name in ('propose_ms', 'target_ms', 'sample_ms')}
        result[count] = dict(**times, full_steps=len(full), steps=len(entries),
                             modes=Counter(entry.get('mode', 'skip') for entry in entries),
                             rows=sum(entry.get('rows', 0) for entry in entries),
                             padded=sum(entry.get('padded', 0) for entry in entries))
    return result, per_request


def audit(folder, expected):
    protocol = read(folder / 'protocol.json')
    args = protocol['args']
    assert protocol['batch_invariant'] and args == command(folder.name, args[args.index('--port') + 1])
    assert all(sha(Path(path)) == digest for path, digest in protocol['hashes'].items())
    assert sha(folder / 'results.jsonl') == read(folder / 'complete.json')['sha256']
    monitor = rows(folder / 'monitor.jsonl')
    assert monitor and not any(item['others'] for item in monitor)
    budget = int(folder.name[1])
    width = budget if folder.name.split('_')[1] == 'on' else 7
    diagnostics, per_request = diagnostic(folder, expected, budget, width)
    records = rows(folder / 'results.jsonl')
    assert [(row['repeat'], row['count']) for row in records] == [
        (repeat, count) for repeat, order in enumerate(ORDERS) for count in order]
    assert len({item['salt'] for row in records for item in row['results']}) == 1344
    summary = {}
    for count in ORDERS[0]:
        subset = [row for row in records if row['count'] == count]
        items = [item for row in subset for item in row['results']]
        summary[count] = aggregate([cell(row, expected, budget) for row in subset], items)
    return dict(folder=str(folder), gpu=protocol['gpu']['uuid'], budget=budget, width=width,
                peak_mib=max(item['used_mib'] for item in monitor), measurements=summary,
                diagnostic=diagnostics, diagnostic_requests=per_request,
                hashes={name: sha(folder / name) for name in ('results.jsonl', 'diagnostic.jsonl',
                                                              'diag_responses.json', 'protocol.json', 'monitor.jsonl')})


def compare(off, on):
    assert off['gpu'] == on['gpu'] and off['budget'] == on['budget']
    result = {}
    for count in ORDERS[0]:
        base, test = [arm['measurements'][count] for arm in (off, on)]
        assert base['tokens'] == test['tokens']
        changes = {key: 100 * (test[key] / base[key] - 1) for key in
                   ('full_tps', 'window_tps', 'full_ms_per_token', 'window_ms_per_token', 'ttft95', 'tpot95')}
        changes['acceptance_pp'] = 100 * (test['acceptance'] - base['acceptance'])
        changes['paired_full_pct'] = [100 * (second['full_tps'] / first['full_tps'] - 1)
                                      for first, second in zip(base['cells'], test['cells'], strict=True)]
        result[count] = changes
    return result


if __name__ == '__main__':
    assert __debug__
    for name in sys.argv[1:]:
        work = ROOT / name
        state = read(work / 'status.json')
        assert state['state'] == 'completed' and len(state['finished']) == 2
        arms = {stage.split('_')[1]: audit(work / stage, reference()) for stage in state['finished']}
        paired = compare(arms['off'], arms['on'])
        save(work / 'metrics.json', dict(**arms, paired=paired, report_sha=sha(Path(__file__))))
        print(name, json.dumps(paired, indent=2))
