from collections import Counter, defaultdict
import json
from pathlib import Path

from vllm.v1.worker.gpu_worker import Worker

from fixed_readout import configure_fixed, install
from joint_worker import enable_legacy


class MixedWorker(Worker):
    def init_device(self):
        super().init_device()
        self.mode = self.vllm_config.additional_config['mixed_mode']
        self.batches = defaultdict(Counter)
        self.widths = defaultdict(Counter)
        self.calls = Counter()
        if self.mode == 'plain':
            assert self.vllm_config.speculative_config is None
            return
        model = self.model_runner.speculator
        if self.mode == 'prefix' and not install(model, configure_fixed):
            raise RuntimeError('Prefix installation failed')
        propose = model.propose

        def trace(input_batch, *args, **kwargs):
            result = propose(input_batch, *args, **kwargs)
            if not kwargs.get('dummy_run') and not kwargs.get('is_profile') and input_batch.num_reqs:
                first = input_batch.req_ids[0]
                if first.startswith('cmpl-test') and kwargs.get('num_speculative_tokens'):
                    label = first.split('-')[1]
                    self.widths[label][f"{model.num_draft_steps}/{kwargs['num_speculative_tokens']}"] += 1
            return result

        model.propose = trace

    def load_model(self, **kwargs):
        super().load_model(**kwargs)
        enable_legacy(self.calls)

    def execute_model(self, scheduler_output):
        scheduled = scheduler_output.num_scheduled_tokens
        first = next(iter(scheduled), '')
        if first.startswith('cmpl-test'):
            self.batches[first.split('-')[1]][len(scheduled)] += 1
        elif first.startswith('cmpl-flush-') and self.batches:
            record = dict(mode=self.mode, batches=self.batches, widths=self.widths,
                          calls={str(key): value for key, value in self.calls.items()})
            Path('mixed_paths.json').write_text(json.dumps(record))
            self.batches.clear()
        return super().execute_model(scheduler_output)
