import json
from pathlib import Path

from vllm.v1.worker.gpu_worker import Worker


class BatchWorker(Worker):
    def init_device(self):
        super().init_device()
        from vllm.v1.worker.gpu.spec_decode.dflash import speculator

        dispatch = speculator.dispatch_cg_and_sync_dp
        propose = speculator.DFlashSpeculator.propose
        pending = []
        query = {}

        def record_dispatch(manager, num_reqs, num_tokens, *args, **kwargs):
            desc, sync = dispatch(manager, num_reqs, num_tokens, *args, **kwargs)
            query.update(width=int(kwargs['uniform_token_count']) - 1, rows=int(num_tokens),
                         padded=int(desc.num_tokens), mode=desc.cg_mode.name)
            return desc, sync

        def record_batch(model, input_batch, *args, **kwargs):
            query.clear()
            result = propose(model, input_batch, *args, **kwargs)
            if kwargs.get('dummy_run') or kwargs.get('is_profile') or not input_batch.num_reqs:
                return result
            first = input_batch.req_ids[0]
            if first.startswith('cmpl-flush-') and pending:
                with Path('batches.jsonl').open('x') as output:
                    for entry in pending:
                        print(json.dumps(entry), file=output)
                pending.clear()
            if first.startswith('cmpl-s'):
                count = int(input_batch.num_reqs)
                pending.append(dict(query, ids=list(input_batch.req_ids[:count]),
                                    prefill=input_batch.is_prefilling_np[:count].tolist(),
                                    scheduled=input_batch.num_scheduled_tokens[:count].tolist(),
                                    verified=int(input_batch.num_draft_tokens),
                                    planned=int(kwargs['num_speculative_tokens']), count=count))
            return result

        speculator.dispatch_cg_and_sync_dp = record_dispatch
        speculator.DFlashSpeculator.propose = record_batch
