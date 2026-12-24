from functools import partial
import logging

import torch
from vllm.v1.worker.gpu_worker import Worker


def fixed_width(model):
    config = model.speculative_config
    schedule = config.num_speculative_tokens_per_batch_size
    if not schedule or config.narrow_dflash_draft_block:
        return None
    lower, upper, width = schedule[0]
    if len(schedule) != 1:
        if (len(schedule) != 2 or tuple(schedule[1]) != (65, 65, 7) or upper != 64
                or model.max_num_reqs != 65):
            return None
    elif upper < model.max_num_reqs:
        return None
    parallel = model.vllm_config.parallel_config
    if (lower != 1 or width not in (1, 3, 5)
            or model.num_speculative_steps != 7 or model.num_query_per_req != 8
            or model.sample_from_anchor or model.context_kv_only or model.draft_watermarker is not None
            or model.enable_adaptive_verification or parallel.tensor_parallel_size != 1
            or parallel.data_parallel_size != 1):
        return None
    return width


def project(model, width, columns, states, count):
    def rows(buffer):
        return buffer[:count * 7].view(count, 7)[:, :width].reshape(-1)

    hidden = states[rows(model.sample_indices)]
    tokens = model.sample_draft(hidden, rows(model.sample_pos) - 1, rows(model.sample_idx_mapping),
                                model.temperature, model.seeds, columns[:count * width],
                                model.draft_logits, num_steps=width)
    model.draft_tokens[:count, :width] = tokens.view(count, width)


def generate(model, width, columns, original, num_reqs, num_tokens_padded, attn_metadata, slot_mappings,
             num_tokens_across_dp, cudagraph_runtime_mode):
    if num_reqs > model.speculative_config.num_speculative_tokens_per_batch_size[0][1]:
        return original(num_reqs, num_tokens_padded, attn_metadata, slot_mappings, num_tokens_across_dp,
                        cudagraph_runtime_mode)
    states = model._run_model(num_tokens_padded, attn_metadata, slot_mappings, num_tokens_across_dp,
                              cudagraph_runtime_mode)
    project(model, width, columns, states, num_reqs)


def install(model, configure):
    from vllm.v1.worker.gpu.spec_decode.dflash.speculator import DFlashSpeculator

    if type(model) is not DFlashSpeculator:
        return False
    width = fixed_width(model)
    if width is None:
        return False
    columns = torch.arange(width, device=model.device, dtype=torch.int32).repeat(model.max_num_reqs)
    configure(model, width, columns)
    return True


def configure_fixed(model, width, columns):
    logging.getLogger('vllm').info('Fixed Prefix Readout enabled: B=7 H=V=%d', width)
    model._generate_draft = partial(generate, model, width, columns, model._generate_draft)


class FixedReadoutWorker(Worker):
    def init_device(self):
        super().init_device()
        if not install(getattr(self.model_runner, 'speculator', None), configure_fixed):
            logging.getLogger('vllm').warning('Unsupported Prefix Readout configuration; retaining native path')
