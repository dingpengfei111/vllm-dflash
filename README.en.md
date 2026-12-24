# DFlash on vLLM: tiled dispatch and draft-width control

[中文与架构图](README.md) · [Batch timings](offline/batches.csv) · [Serving matrix](vllm_dflash_20261223/unified_matrix02.csv)

![Offline and serving comparisons, in output tokens per second](docs/performance.svg)

This repository contains research extensions and evaluation scripts, not a vLLM distribution. The two experiments use **different baselines**.

* **Offline, A100 40 GB, vLLM 0.34.0.** At batch 8 and fixed speculative budget 7, adding [shape-based dispatch](vllm_spec_20261214/kernels/tuning.py) to the existing batch-invariant path raised throughput from 271.58 to 465.80 tok/s (+71.52%). Both runs accepted 1,042 draft tokens and emitted 2,253 tokens. This is a two-batch comparison, not a gain over plain decoding or an isolated verification kernel.
* **Serving, A100 80 GB, Qwen3-8B BF16.** [Wide, Narrow and Prefix](vllm_dflash_20261223/unified_worker.py) share weights, KV and a draft buffer. At concurrency 24 and budget 1, Wide keeps seven draft and projection positions (1,239.17 tok/s). Narrow reduces both to one (1,398.18, +12.83%). [Prefix](vllm_dflash_20261223/fixed_readout.py) keeps full attention and projects only the selected row per request (1,295.84, +4.57%). At concurrency 64, plain decoding wins on absolute throughput. Do not combine these gains.

## Reproduce the arithmetic

Run `python3 check_results.py` with Python 3.11+ and no dependencies. It checks 88 offline batch records, then pools per-device output counts over total wall time for 66 serving configurations. Three GPUs ran independently. The [match counts](vllm_dflash_20261223/matches.csv) cover 25,344 requests on 16 reused short inputs. Exact token and stop-reason checks require the original private traces.

## Run a kernel without models

Install `python3 -m pip install -r benchmarks/requirements.txt` in a separate CUDA environment and run `python3 benchmarks/gemm.py --rows 64`. The benchmark checks relative L2 error before timing. In the synthetic smoke run the tiled kernel was slower than `torch.mm`; that reference is **not** the historical batch-invariant baseline.

The [offline runner](vllm_spec_20261214/experiment.py) takes local model directories and tokenized inputs. See [input schema and commands](offline/README.md). The serving runner targets a [pinned experimental build](vllm_dflash_20261223/build.json) and requires the original workspace, models, protocols and traces. No model weights or prompts are included.
