import json
from pathlib import Path

import torch
from vllm.v1.worker.gpu_worker import Worker


def mark():
    event = torch.cuda.Event(enable_timing=True)
    event.record()
    return event


class SteadyWorker(Worker):
    def init_device(self):
        super().init_device()
        from vllm.v1.worker.gpu.model_runner import GPUModelRunner
        from vllm.v1.worker.gpu.spec_decode.dflash import speculator

        spec = speculator.DFlashSpeculator
        dispatch = speculator.dispatch_cg_and_sync_dp
        propose = spec.propose
        execute = GPUModelRunner.execute_model
        sample = GPUModelRunner.sample
        pending = []
        row = {}

        def flush():
            GPUModelRunner.execute_model = execute
            GPUModelRunner.sample = sample
            spec.propose = propose
            speculator.dispatch_cg_and_sync_dp = dispatch
            torch.cuda.synchronize()
            with Path('diagnostic.jsonl').open('x') as output:
                for saved in pending:
                    for name in ('target', 'sample', 'propose'):
                        start, end = saved.pop(name)
                        saved[name + '_ms'] = start.elapsed_time(end)
                    saved['sampled'] = saved['sampled'].tolist()
                    print(json.dumps(saved), file=output)

        def observe_execute(model, scheduler_output, *args, **kwargs):
            row.clear()
            first = next(iter(scheduler_output.num_scheduled_tokens), '')
            if first.startswith('cmpl-flush-'):
                flush()
            if not first.startswith('cmpl-diag'):
                return execute(model, scheduler_output, *args, **kwargs)
            start = mark()
            result = execute(model, scheduler_output, *args, **kwargs)
            row['target'] = start, mark()
            return result

        def observe_sample(model, hidden_states, input_batch, *args, **kwargs):
            if not row:
                return sample(model, hidden_states, input_batch, *args, **kwargs)
            start = mark()
            result = sample(model, hidden_states, input_batch, *args, **kwargs)
            row['sample'] = start, mark()
            row['sampled'] = result[1][:input_batch.num_reqs].clone()
            return result

        def observe_dispatch(manager, num_reqs, num_tokens, *args, **kwargs):
            desc, sync = dispatch(manager, num_reqs, num_tokens, *args, **kwargs)
            if 'target' in row:
                row.update(rows=int(num_tokens), padded=int(desc.num_tokens),
                           mode=desc.cg_mode.name, width=int(kwargs['uniform_token_count']) - 1)
            return desc, sync

        def observe_propose(model, input_batch, *args, **kwargs):
            if 'target' not in row:
                return propose(model, input_batch, *args, **kwargs)
            start = mark()
            result = propose(model, input_batch, *args, **kwargs)
            row['propose'] = start, mark()
            count = input_batch.num_reqs
            drafts = input_batch.num_draft_tokens_per_req
            row.update(ids=list(input_batch.req_ids[:count]), maximum=model.num_speculative_steps,
                       scheduled=input_batch.num_scheduled_tokens[:count].tolist(),
                       verified=drafts[:count].tolist() if drafts is not None else [0] * count,
                       planned=int(kwargs['num_speculative_tokens']))
            pending.append(row.copy())
            return result

        GPUModelRunner.execute_model = observe_execute
        GPUModelRunner.sample = observe_sample
        speculator.dispatch_cg_and_sync_dp = observe_dispatch
        spec.propose = observe_propose
