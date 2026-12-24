import json
from pathlib import Path

from vllm.v1.worker.gpu_worker import Worker


class TraceWorker(Worker):
    def init_device(self):
        super().init_device()
        from vllm.v1.worker.gpu.spec_decode.dflash import speculator

        spec = speculator.DFlashSpeculator
        dispatch = speculator.dispatch_cg_and_sync_dp
        propose = spec.propose
        context = spec._precompute_context_kv
        trace = Path('dispatch.jsonl').open('x', buffering=1)
        row = {}

        def observe_dispatch(manager, num_reqs, num_tokens, *args, **kwargs):
            desc, sync = dispatch(manager, num_reqs, num_tokens, *args, **kwargs)
            row.update(rows=int(num_tokens), padded=int(desc.num_tokens),
                       mode=desc.cg_mode.name, width=int(kwargs['uniform_token_count'])-1)
            return desc, sync

        def observe_context(model, *args, **kwargs):
            result = context(model, *args, **kwargs)
            row['context'] = True
            return result

        def observe_propose(model, input_batch, *args, **kwargs):
            row.clear()
            result = propose(model, input_batch, *args, **kwargs)
            if not kwargs.get('dummy_run') and not kwargs.get('is_profile'):
                batch = input_batch
                count = int(batch.num_reqs)
                planned = int(kwargs['num_speculative_tokens'])
                row.update(reqs=batch.req_ids[:count], slots=batch.idx_mapping_np[:count].tolist(),
                           scheduled=batch.num_scheduled_tokens[:count].tolist(),
                           verified=int(batch.num_draft_tokens), planned=planned,
                           maximum=model.num_speculative_steps)
                if planned == 0 and 'rows' not in row:
                    row.update(rows=0, padded=0, mode='SKIP_QUERY', width=0)
                print(json.dumps(row), file=trace)
            return result

        speculator.dispatch_cg_and_sync_dp = observe_dispatch
        spec._precompute_context_kv = observe_context
        spec.propose = observe_propose
