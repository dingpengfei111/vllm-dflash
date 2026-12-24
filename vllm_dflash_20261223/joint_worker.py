from collections import Counter
import json
from pathlib import Path
import sys

import torch
from vllm.v1.worker.gpu_worker import Worker

from fixed_readout import configure_fixed, install
from shape_worker import configure


HOME = Path(__file__).resolve().parents[1]


def enable_legacy(counts):
    locations = ('vllm_gemm_20261214', 'labram_serving_gemm_20261209_retry1/code', 'vllm_spec_20261214/kernels')
    original = sys.path[:]
    try:
        sys.path[:0] = [str(HOME / location) for location in locations]
        from validate import install as skinny_install
        from tuning import optimize

        choices = json.loads((HOME / locations[0] / 'micro/attempt1/search/choices.json').read_text())
        configs = {tuple(map(int, key.split('x'))): tuple(row['config']) for key, row in choices.items()}
        skinny_install(configs, counts, 8)
        optimize(dict(max_num_seqs=65, speculative_config=dict(num_speculative_tokens=7)),
                 configs, counts, ['fast'])
    finally:
        sys.path[:] = original


class JointWorker(Worker):
    def init_device(self):
        super().init_device()
        speculator = self.model_runner.speculator
        mode = self.vllm_config.additional_config['readout']
        if mode == 'prefix':
            enabled = install(speculator, configure_fixed)
        elif mode == 'shape':
            enabled = install(speculator, lambda model, width, columns: configure(model, width, columns, False))
        else:
            enabled = mode == 'wide'
        if not enabled:
            raise RuntimeError('Unsupported readout configuration')

    def load_model(self, **kwargs):
        super().load_model(**kwargs)
        speculator = self.model_runner.speculator
        counts = Counter()
        backend = self.vllm_config.additional_config['backend']
        if backend == 'legacy':
            enable_legacy(counts)
        else:
            assert backend == 'stock'
        original_capture = speculator.capture
        original_head = speculator.compute_draft_logits
        paths = {}

        def record(hidden, *args, **options):
            if not torch.cuda.is_current_stream_capturing():
                return original_head(hidden, *args, **options)
            before = counts.copy()
            logits = original_head(hidden, *args, **options)
            calls = list((counts - before).elements())
            assert len(calls) <= 1 and logits.shape == (len(hidden), 151936)
            paths[str(len(hidden))] = calls[0] if calls else None
            return logits

        def capture():
            speculator.compute_draft_logits = record
            original_capture()
            assert paths and bool(counts) == (backend == 'legacy')
            Path('joint_paths.json').write_text(json.dumps(dict(backend=backend, head=paths,
                calls={str(key): value for key, value in counts.items()})))

        speculator.capture = capture
