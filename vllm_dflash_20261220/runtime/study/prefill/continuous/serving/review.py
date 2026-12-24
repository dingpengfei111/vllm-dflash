from collections import Counter
import hashlib
import json
from math import ceil, isclose
from pathlib import Path
import sys
import time


HERE = Path(__file__).resolve().parent
FOLDERS = ('reuse_0', 'retry_1', 'round2_2', 'round2_3')
ARMS = ('plain', 'k1', 'k3', 'k5', 'k7', 'dynamic', 'e4')
SERVICE = ('q2', 'q6', 'q12', 'q24', 'burst')
BATCH = ('b1', 'b8', 'b24')


def read(path):
    return json.loads(path.read_text())


def digest(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def verify_row(row, case, examples):
    assert row['case'] == case['name'] and row['arm'] in ARMS
    assert isclose(row['seconds'] * 1000, max(item['end_ms'] for item in row['results']))
    for item, key, due in zip(row['results'], case['keys'], case['due'], strict=True):
        assert item['key'] == key and item['due_ms'] == due and item['prompt'] == len(examples[key]['ids'])
        assert item['http'] == 200 and item['done'] and not item['cached']
        assert item['finish'] in ('stop', 'length') and (item['finish'] != 'length' or len(item['tokens']) == 192)
        assert 0 < len(item['tokens']) == sum(count for stamp, count in item['chunks']) <= 192
        assert item['first_ms'] == item['chunks'][0][0]
        times = [item['sent_ms']] + [stamp for stamp, count in item['chunks']] + [item['end_ms']]
        assert times == sorted(times) and times[0] >= due - 1
    stats = row['telemetry']
    if row['arm'] in ('dynamic', 'e4'):
        assert stats['arrivals'] == len(case['keys']) and not stats.get('preemptions')
        if row['arm'] == 'dynamic':
            assert not stats.get('plan_0') and not stats.get('reserve')


def stage_rows(folder, stage, plan, examples):
    path = folder / stage
    assert digest(path / 'results.jsonl') == read(path / 'complete.json')['sha256']
    assert read(path / 'health.json')['health'] == 200
    before, after = read(path / 'before.json'), read(path / 'after.json')
    assert before['num_preemptions_total'] == after['num_preemptions_total']
    assert before['prefix_cache_hits_total'] == after['prefix_cache_hits_total']
    rows = [json.loads(line) for line in (path / 'results.jsonl').read_text().splitlines()]
    allowed = {'dynamic', 'e4'} if stage == 'dynamic' else {stage}
    assert len(rows) == len(plan) * len(allowed)
    assert {(row['arm'], row['case']) for row in rows} == {(arm, case) for arm in allowed for case in plan}
    assert sum(len(row['results']) for row in rows) == after['request_success_total'] - before['request_success_total']
    for row in rows:
        verify_row(row, plan[row['case']], examples)
    return rows


def collect(folders):
    data = read(HERE / 'inputs.json')
    results, devices = {}, {}
    for shard, name in enumerate(folders):
        folder = HERE / name
        state = read(folder / 'status.json')
        assert state['state'] == 'completed' and state['shard'] == shard and state['finished'] == state['planned'], state
        started = read(folder / state['planned'][0] / 'protocol.json')['started']
        for begin, end in devices.get(state['uuid'], []):
            assert state['ended'] <= begin or end <= started
        devices.setdefault(state['uuid'], []).append((started, state['ended']))
        for path, signature in read(folder / 'hashes.json').items():
            assert digest(path) == signature, path
        plan = {case['name']: case for case in data['plans'][shard]}
        assert set(plan) == set(SERVICE + BATCH)
        reference = {}
        for stage in ('plain', 'k1', 'k3', 'k5', 'k7', 'dynamic'):
            assert read(folder / stage / 'protocol.json')['gpu']['uuid'] == state['uuid']
            for row in stage_rows(folder, stage, plan, data['examples']):
                signature = [(item['tokens'], item['finish']) for item in row['results']]
                if stage == 'plain':
                    reference[row['case']] = signature
                assert reference[row['case']] == signature, (name, row['arm'], row['case'], 'output mismatch')
                results[shard, row['arm'], row['case']] = row
    assert len(devices) >= 3 and len(results) == 224
    return results


def percentile(values):
    return sorted(values)[ceil(0.95 * len(values)) - 1]


def aggregate(rows):
    first, per_token, lag, length = [], [], [], []
    passed = stops = 0
    telemetry = Counter()
    for row in rows:
        telemetry.update(row['telemetry'])
        for item in row['results']:
            count = len(item['tokens'])
            length.append(count)
            first.append(item['first_ms'] - item['due_ms'])
            per_token.append((item['chunks'][-1][0] - item['first_ms']) / max(1, count - 1))
            lag.append(item['sent_ms'] - item['due_ms'])
            limits = (300, 30) if item['prompt'] <= 512 else (1000, 35) if item['prompt'] <= 2048 else (2000, 40)
            passed += int(first[-1] <= limits[0] and per_token[-1] <= limits[1])
            stops += int(item['finish'] == 'stop')
    seconds = sum(row['seconds'] for row in rows)
    return dict(requests=len(first), passed=passed, stops=stops, seconds=seconds, output=sum(length),
                goodput=passed / seconds, tok_s=sum(length) / seconds, ttft=percentile(first), tpot=percentile(per_token),
                lag=percentile(lag), pauses=telemetry['plan_0'], reserves=telemetry['reserve'], used=telemetry['used'])


def summarize(results):
    summary = {}
    for group in ('service', *SERVICE, *BATCH):
        cases = SERVICE if group == 'service' else (group,)
        metrics = {arm: aggregate([results[shard, arm, case] for shard in range(4) for case in cases]) for arm in ARMS}
        for arm, data in metrics.items():
            assert data['output'] == metrics['plain']['output'] and data['stops'] == metrics['plain']['stops']
            data['speedup'] = metrics['plain']['seconds'] / data['seconds']
        summary[group] = metrics
    summary['shards'] = [{arm: aggregate([results[shard, arm, case] for case in SERVICE]) for arm in ARMS}
                         for shard in range(4)]
    metrics = summary['service']
    assert metrics['e4']['pauses'] and metrics['e4']['reserves']
    summary['best_static'] = max(ARMS[1:5], key=lambda arm: metrics[arm]['goodput'])
    summary['versus'] = {arm: {field: (metrics['e4'][field] / metrics[arm][field] - 1) * 100
                              for field in ('goodput', 'tok_s', 'ttft', 'tpot')} for arm in ARMS if arm != 'e4'}
    gain = summary['versus']['dynamic']
    summary['meets_limits'] = gain['goodput'] >= 5 and gain['tok_s'] >= -2 and max(gain['ttft'], gain['tpot']) <= 5
    return summary


def render(summary):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plot
    figure, axes = plot.subplots(2, 2, figsize=(13, 8))
    styles = [('plain', 'Plain', '#666b75', 'o'), (summary['best_static'], 'Best fixed ' + summary['best_static'].upper(), '#a56005', 'D'),
              ('dynamic', 'Dynamic verification', '#2262a2', '^'), ('e4', 'E4', '#00866a', 's')]
    charts = [('goodput', 'SLO goodput (requests/s)'), ('ttft', 'First token P95 (ms)'),
              ('tpot', 'Time per output token P95 (ms)'), ('speedup', 'Wall-time speedup vs plain')]
    for axis, (field, title) in zip(axes.flat, charts):
        cases = BATCH if field == 'speedup' else SERVICE[:-1]
        positions = [int(case[1:]) for case in cases]
        for arm, label, color, marker in styles:
            axis.plot(positions, [summary[case][arm][field] for case in cases], label=label, color=color, marker=marker, linewidth=2)
        axis.set_xticks(positions)
        axis.set_xlabel('Concurrent submissions' if field == 'speedup' else 'Offered requests/s')
        axis.set_title(title, loc='left', weight='bold')
        axis.grid(axis='y', alpha=0.23)
        axis.spines[['top', 'right']].set_visible(False)
    figure.legend(*axes[0, 0].get_legend_handles_labels(), loc='upper center', ncol=4, frameon=False, bbox_to_anchor=(0.5, 0.95))
    figure.suptitle('Qwen3-8B / DFlash    |    HTTP streaming, finite traces, natural EOS, 192-token cap', weight='bold')
    figure.tight_layout(rect=(0.02, 0.01, 0.98, 0.9), h_pad=2.4)
    figure.savefig(HERE / 'E7.png', dpi=150)
    plot.close(figure)


if __name__ == '__main__':
    assert __debug__
    if '--wait' in sys.argv:
        deadline = time.monotonic() + 7200
        while time.monotonic() < deadline:
            states = [read(HERE / name / 'status.json')['state'] for name in FOLDERS]
            if 'failed' in states or all(state == 'completed' for state in states):
                break
            time.sleep(15)
    result = summarize(collect(FOLDERS))
    render(result)
    (HERE / 'metrics.json').write_text(json.dumps(result, indent=2))
    print(json.dumps(result['versus'], indent=2))
