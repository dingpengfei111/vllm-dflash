import asyncio
import json
import time

import aiohttp

from shared import PREVIOUS, lines, now, read, save

MODEL = 'qwen3-8b-kv-check'


class Client:
    def __init__(self, url, secret, data):
        self.url = url
        self.headers = {'Authorization': 'Bearer ' + secret}
        self.data = data
        self.session = aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=180, sock_connect=5),
                                             connector=aiohttp.TCPConnector(limit=96), trust_env=False)

    async def ready(self):
        for _ in range(360):
            try:
                async with self.session.get(self.url + '/health', timeout=aiohttp.ClientTimeout(total=2)) as response:
                    if response.status == 200:
                        break
            except (asyncio.TimeoutError, aiohttp.ClientError):
                pass
            await asyncio.sleep(1)
        else:
            raise TimeoutError('vLLM readiness')
        async with self.session.get(self.url + '/v1/models') as response:
            assert response.status == 401, response.status
        async with self.session.get(self.url + '/v1/models', headers=self.headers) as response:
            assert response.status == 200 and MODEL in [item['id'] for item in (await response.json())['data']]
        async with self.session.post(self.url + '/v1/completions', headers=self.headers,
                                     json=dict(model=MODEL, prompt='test', max_tokens=-5)) as response:
            assert response.status in (400, 422), response.status
            rejected = response.status
        return dict(health=200, models=200, unauthorized=401, invalid=rejected, at=now())

    async def metrics(self):
        async with self.session.get(self.url + '/metrics', headers=self.headers) as response:
            assert response.status == 200
            text = await response.text()
        values = {}
        for line in text.splitlines():
            if not line.startswith('vllm:'):
                continue
            key = line.split('{', 1)[0].split(' ', 1)[0].removeprefix('vllm:')
            if key.endswith(('_total', '_count', '_sum')) or key in ('num_requests_running', 'num_requests_waiting'):
                values[key] = values.get(key, 0.0) + float(line.split()[-1])
        return values

    async def stream(self, task, start, limit=64):
        source = self.data[task['key']]
        body = dict(model=MODEL, prompt=source['text'], add_special_tokens=False, cache_salt=task['salt'],
                    stream=True, stream_options=dict(include_usage=True), return_token_ids=True,
                    temperature=0, max_tokens=limit, request_id=task['id'])
        await asyncio.sleep(max(0, start + task['due_ms'] / 1000 - time.monotonic()))
        sent = time.monotonic()
        result = dict(**task, sent_ms=(sent - start) * 1000, tokens=[], chunks=[], finish=None,
                      prompt=len(source['ids']), text_bytes=0)
        checked = done = False
        usage = None
        async with self.session.post(self.url + '/v1/completions', headers=self.headers, json=body) as response:
            result['http'] = response.status
            if response.status != 200:
                raise RuntimeError((task['id'], response.status, (await response.text())[:450]))
            assert response.content_type == 'text/event-stream'
            async for raw in response.content:
                line = raw.strip()
                if not line or line.startswith(b':'):
                    continue
                assert line.startswith(b'data:')
                frame = line[5:].strip()
                if frame == b'[DONE]':
                    done = True
                    break
                moment = (time.monotonic() - start) * 1000
                event = json.loads(frame)
                if 'error' in event:
                    raise RuntimeError(str(event['error'])[:350])
                if event.get('usage'):
                    usage = event['usage']
                for choice in event['choices']:
                    if choice.get('prompt_token_ids') is not None:
                        assert choice['prompt_token_ids'] == source['ids'], task['key']
                        checked = True
                    tokens = choice.get('token_ids') or []
                    if tokens:
                        result.setdefault('first_ms', moment)
                        result['chunks'].append([moment, len(tokens)])
                        result['tokens'].extend(tokens)
                    if choice.get('text'):
                        result.setdefault('visible_ms', moment)
                        result['text_bytes'] += len(choice['text'].encode())
                    if choice.get('finish_reason'):
                        result['finish'] = choice['finish_reason']
            result['end_ms'] = (time.monotonic() - start) * 1000
        assert checked and done and usage is not None and result['finish'] in ('stop', 'length'), task['id']
        assert usage['prompt_tokens'] == result['prompt'] and usage['completion_tokens'] == len(result['tokens']) > 0
        result['cached'] = (usage.get('prompt_tokens_details') or {}).get('cached_tokens', 0)
        result['done'] = done
        return result


async def reference(client, folder):
    source = PREVIOUS / 'reference/results.jsonl'
    expected = {item['key']: item for item in lines(source)}
    keys = list(expected)
    assert len(keys) == 32
    with (folder / 'results.jsonl').open('x') as stream:
        for offset in range(0, len(keys), 4):
            start = time.monotonic()
            tasks = [dict(key=key, id='ref-' + key, due_ms=0, salt='reference-' + key) for key in keys[offset:offset + 4]]
            results = await asyncio.gather(*(client.stream(task, start) for task in tasks))
            for row in results:
                prior = expected[row['key']]
                row['same_input'] = not client.data[row['key']]['changed']
                row['same_output'] = all(row[field] == prior[field] for field in ('finish', 'tokens'))
                assert not row['cached'] and (not row['same_input'] or row['same_output']), row['key']
                print(json.dumps(row), file=stream, flush=True)
            save(folder / 'progress.json', dict(done=offset + len(tasks), total=len(keys), at=now()))
