from collections import defaultdict
import json
from math import isclose
import random
import sqlite3
import sys

from audit import lines, read
from readout_bench import ARMS, COUNTS, ROOT
from score import measure


def sql_check(records, metrics, closed):
    database = sqlite3.connect(':memory:')
    database.execute('CREATE TABLE raw (seq INTEGER PRIMARY KEY, payload TEXT)')
    database.executemany('INSERT INTO raw(payload) VALUES (?)', ((json.dumps(row),) for row in records))
    database.execute('''CREATE TABLE samples AS
        SELECT seq, json_extract(value,'$.prompt') AS prompt,
               json_extract(value,'$.chunks[0][0]') - json_extract(value, ?) AS ttft,
               (json_extract(value,'$.chunks[#-1][0]') - json_extract(value,'$.chunks[0][0]')) /
               max(1,json_array_length(value,'$.tokens') - 1) AS tpot,
               json_extract(value,'$.sent_ms') AS sent, json_extract(value,'$.end_ms') AS ended,
               json_array_length(value,'$.tokens') AS tokens
        FROM raw, json_each(payload,'$.results')''', ('$.sent_ms' if closed else '$.due_ms',))
    wall = database.execute('''SELECT sum(duration) / 1000 FROM (
        SELECT max(ended) - ? * min(sent) AS duration FROM samples GROUP BY seq)''', (int(closed),)).fetchone()[0]
    count, output, passed = database.execute('''SELECT count(*), sum(tokens),
        sum(ttft <= CASE WHEN prompt <= 512 THEN 300 WHEN prompt <= 2048 THEN 1000 ELSE 2000 END
        AND tpot <= CASE WHEN prompt <= 512 THEN 30 WHEN prompt <= 2048 THEN 35 ELSE 40 END) FROM samples''').fetchone()
    assert (count, output, passed) == (metrics['requests'], metrics['output'], metrics['passed'])
    assert isclose(metrics['tok_s'], output / wall) and isclose(metrics['goodput'], passed / wall)
    for key in ('ttft', 'tpot'):
        quantile = database.execute(f'SELECT {key} FROM samples ORDER BY {key} LIMIT 1 OFFSET ?',
                                    ((count * 95 - 1) // 100,)).fetchone()[0]
        assert isclose(metrics[key], quantile)
    database.close()


def pairs(trials, base):
    changes = []
    counts = []
    gained = lost = 0
    for records in trials.values():
        first, second = records[base], records['prefix']
        changes.append(100 * (first['seconds'] / second['seconds'] - 1))
        left = [measure(item)['passed'] for item in first['results']]
        right = [measure(item)['passed'] for item in second['results']]
        counts.append((first['seconds'], second['seconds'], sum(left), sum(right)))
        gained += sum(not prior and new for prior, new in zip(left, right, strict=True))
        lost += sum(prior and not new for prior, new in zip(left, right, strict=True))
    generator = random.Random(20261223)
    throughput, goodput = [], []
    for _ in range(5000):
        sample = generator.choices(counts, k=len(counts))
        before, after, old, new = map(sum, zip(*sample))
        throughput.append(100 * (before / after - 1))
        goodput.append(100 * (before * new / (after * old) - 1))
    return dict(faster=sum(delta > 0 for delta in changes), trials=len(changes), gained=gained, lost=lost,
                tok_s_interval=sorted(throughput)[124:4875:4750], goodput_interval=sorted(goodput)[124:4875:4750])


def verify(report):
    raw = {group: lines(ROOT / meta['folder'] / 'results.jsonl') for group, meta in report['metadata'].items()}
    results = {}
    for count in (0, *COUNTS):
        name = str(count) if count else 'service'
        records = [row for row in raw['closed'] if row['count'] == count] if count else raw['even'] + raw['odd']
        trials = defaultdict(dict)
        for row in records:
            trials[row['label'].split('_', 1)[1]][row['arm']] = row
        for group in trials.values():
            signatures = [{item['id'].split('-')[-1]: (item['key'], item['tokens'], item['finish'])
                           for item in group[arm]['results']} for arm in ARMS]
            assert signatures[0] == signatures[1] == signatures[2]
        for arm in ARMS:
            sql_check([row for row in records if row['arm'] == arm], report[name][arm], bool(count))
        if not count:
            for base in ('wide', 'thin'):
                metrics = pairs(trials, base)
                assert metrics['gained'] - metrics['lost'] == report[name]['prefix']['passed'] - report[name][base]['passed']
                assert metrics['faster'] == sum(value > 0 for value in report[name]['vs_' + base]['paired_tok_pct'])
                results[base] = metrics
    return results


if __name__ == '__main__':
    results = verify(read(ROOT / sys.argv[1]))
    print(results)
    with (ROOT / sys.argv[2]).open('x') as output:
        json.dump(results, output, indent=2)
