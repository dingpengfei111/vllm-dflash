import json
from pathlib import Path

import torch
from vllm.v1.worker.gpu_worker import Worker

from steady_worker import mark


class GraphWorker(Worker):
    def init_device(self):
        super().init_device()
        from vllm.v1.worker.gpu import model_runner
        from vllm.v1.worker.gpu.spec_decode.dflash import speculator

        dispatch = speculator.dispatch_cg_and_sync_dp
        target_dispatch = model_runner.dispatch_cg_and_sync_dp
        spec = speculator.DFlashSpeculator
        propose = spec.propose
        pending = []
        trace = Path('paths.jsonl').open('x')
        context = {}

        def flush():
            if any('events' in entry for entry in pending):
                torch.cuda.synchronize()
            for entry in pending:
                if 'events' in entry:
                    start, end = entry.pop('events')
                    entry['propose_ms'] = start.elapsed_time(end)
                print(json.dumps(entry), file=trace)
            trace.flush()
            pending.clear()

        def target(*args, **kwargs):
            result = target_dispatch(*args, **kwargs)
            context['target'] = result[0].cg_mode.name
            return result

        def draft(manager, num_reqs, num_tokens, *args, **kwargs):
            row = context.get('row')
            if row is not None:
                arm = row['arm']
                if arm in ('wideE', 'thinE') or (arm == 'limit' and num_tokens > 64 * (row['budget'] + 1)):
                    kwargs['need_eager'] = True
            desc, sync = dispatch(manager, num_reqs, num_tokens, *args, **kwargs)
            if row is not None:
                row.update(mode=desc.cg_mode.name, rows=int(num_tokens), padded=int(desc.num_tokens),
                           width=int(kwargs['uniform_token_count']) - 1)
            return desc, sync

        def control(model, input_batch, *args, **kwargs):
            if kwargs.get('dummy_run') or kwargs.get('is_profile') or not input_batch.num_reqs:
                return propose(model, input_batch, *args, **kwargs)
            label = input_batch.req_ids[0].split('-')[1]
            if label == 'flush':
                flush()
                return propose(model, input_batch, *args, **kwargs)
            arm = label.partition('_')[0]
            if arm not in ('wideF', 'thinF', 'wideE', 'thinE', 'limit'):
                return propose(model, input_batch, *args, **kwargs)
            original = model.draft_block_steps
            budget, maximum = original
            count = int(input_batch.num_reqs)
            assert maximum == 7 and count <= 64 and budget in (1, 3)
            planned = int(kwargs['num_speculative_tokens'])
            assert planned in (0, budget)
            row = dict(label=label, arm=arm, budget=budget, count=count, planned=planned,
                       verified=int(input_batch.num_draft_tokens), target=context['target'])
            context['row'] = row
            if arm in ('wideF', 'wideE', 'limit'):
                model.draft_block_steps = [maximum]
            try:
                timed = '_diag' in label
                if timed:
                    start = mark()
                result = propose(model, input_batch, *args, **kwargs)
                if timed:
                    row['events'] = start, mark()
                pending.append(row)
                return result
            finally:
                model.draft_block_steps = original
                context.pop('row')

        model_runner.dispatch_cg_and_sync_dp = target
        speculator.dispatch_cg_and_sync_dp = draft
        spec.propose = control
