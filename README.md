# vLLM DFlash · 起草宽度与前缀读出

[English](README.en.md) · [离线实验](offline/README.md) · [服务矩阵](vllm_dflash_20261223/UNIFIED_RESULT.md) · [独立算子](benchmarks/gemm.py)

目标模型每步只验证 `K` 个位置时，草稿模型还需要为全部 7 个位置计算词表投影吗？本项目在同一个 vLLM 服务中对照三条起草路径，分别测量减少投影和缩短主干的收益。这里是实验扩展和评测工具，不是 vLLM 源码镜像。

![两个独立对照：离线固定 K=7 的分块分派与在线固定 K=1 的起草路径](docs/performance.svg)

## 1. 离线：按矩阵形状分派

在 A100 40 GB、vLLM 0.34.0、8 路、固定 `K=7` 下，给已有小矩阵核增加 Triton 分块分派，吞吐从 **271.58 升至 465.80 tok/s（+71.52%）**。两臂各输出 2,253 个 token，均接受 1,042 个草稿 token。每臂 16 条输入、两批；对照不是普通解码，也没有叠加动态 K。见[逐批数据和复算口径](offline/README.md)。

## 2. 服务：三条起草路径

```mermaid
flowchart TD
    Request[请求批次与验证预算 K] --> Views[共享权重、KV 和输出缓冲区]
    Views --> Wide[Wide · 全宽图 7 位]
    Views --> Narrow[Narrow · 窄图 K 位]
    Views --> Prefix[Prefix · 全宽图 7 位]
    Wide --> Head7[投影与采样 7 位]
    Narrow --> HeadK[投影与采样 K 位]
    Prefix --> Gather[每个请求单独取前 K 位] --> HeadK
    Head7 --> Verify[目标模型最多验证 K 位]
    HeadK --> Verify
    Verify --> Emit[接受或回退 · SSE 输出]
    subgraph Linear[草稿和目标模型内部的线性层]
        Shape{矩阵形状与数据布局} -->|小行数命中| Skinny[小矩阵核]
        Shape -->|命中调优桶| Tile[Triton 分块 GEMM]
        Shape -->|其余| Fallback[原有分派]
    end
    Views -.-> Shape
    Verify -.-> Shape
```

三条路径共用同一线性层后端。下面的百分比只比较起草方案，不能与离线的 71.52% 相加或相乘。

Qwen3-8B BF16，TP=1，贪心解码，24 路 HTTP/SSE 闭环，`K=1`。三张 A100 PCIe 80 GB **各自独立**运行完整矩阵。吞吐按输出总量除以各卡用时之和计算，不是三卡吞吐相加。

| 路径 | 主干 / 投影 / 验证 | 起草中位数 | 接受率 | 输出 tok/s | 相对 Wide |
| --- | --- | ---: | ---: | ---: | ---: |
| Wide | 7 / 7 / 1 | 7.24 ms | 81.61% | 1239.17 | 基线 |
| Narrow | 1 / 1 / 1 | 3.21 ms | 77.05% | 1398.18 | +12.83% |
| Prefix | 7 / 1 / 1 | 5.83 ms | 81.61% | 1295.84 | +4.57% |

Narrow 单独捕获窄图，与宽图共享权重、KV 和输出缓冲区。Prefix 保留全宽块内注意力，只收集**每个请求**的前 K 行做投影。二者是替代方案，增幅不能叠加。起草时间来自独立 CUDA Event 诊断，不是请求总时延。

24 路的最高吞吐来自 `K=3` 的 Narrow（1456.89 tok/s）；64 路则是不开投机的 Plain（2357.55 tok/s）。实验循环使用 16 个短输入，每请求最多 64 个输出 token，不据此推断长上下文或随机采样性能。

## 本地复核

在仓库根目录执行，Python 3.11+，仅用标准库，不需要 GPU 或模型：

```bash
python3 check_results.py
python3 -m unittest -v test_results
```

[基础 CI 模板与启用步骤](ci/README.md) · 测试覆盖完整结果、离线缺批以及停止原因不一致。

脚本先读[离线批记录](offline/batches.csv)，再从[分卡汇总](vllm_dflash_20261223/cards.json)复算 66 组吞吐、计数和同卡胜数，对照[结果矩阵](vllm_dflash_20261223/unified_matrix02.csv)。[198 组一致性计数](vllm_dflash_20261223/matches.csv)覆盖 25,344 次正式请求、1,514,304 个输出 token。原始记录对照普通贪心参考，按 64 token 上限截断并核对停止原因，未发现不一致。公开脚本核验汇总计数，不重新比对未分发的 token，也不重建时延分位数。

## 独立 GEMM 微基准

在单独的 Python 3.11 CUDA 环境中运行，无需模型或 vLLM：

```bash
python3 -m pip install -r benchmarks/requirements.txt
python3 benchmarks/gemm.py --rows 64
python3 benchmarks/gemm.py --rows 17
```

用合成 BF16 输入和 `torch.mm` 检查相对 L2 误差并测中位耗时。A100 80 GB 单次自检中，64 行时 `torch.mm` / 分块核为 57.34 / 65.54 μs，17 行为 56.32 / 58.37 μs。这里的分块核没有超过 `torch.mm`。离线实验的对照是批不变模式下的旧分派，硬件、调用路径和指标都不同。

## 源码导航

| 入口 | 内容 |
| --- | --- |
| [实验协议](vllm_dflash_20261223/UNIFIED_PLAN.md) · [完整对照](vllm_dflash_20261223/UNIFIED_RESULT.md) | 六档并发、三个验证预算，另设 Plain 和 Full 对照 |
| [统一 Worker](vllm_dflash_20261223/unified_worker.py) · [前缀读出](vllm_dflash_20261223/fixed_readout.py) | 图捕获、分派、按请求选择投影行 |
| [闭环回放](vllm_dflash_20261223/unified_bench.py) · [服务客户端](vllm_online_20261216/transport.py) | 轮换方案、预热、诊断与正式回放 |
| [原始报告生成器](vllm_dflash_20261223/unified_report.py) | 校验原始轨迹并汇总吞吐、达标量与分位数 |
| [小批量 GEMM](vllm_gemm_20261214/small_gemm.py) · [Triton 分块](vllm_spec_20261214/micro/tiled.py) | 三条路径共用的计算后端 |

## GPU 实验边界

保留日期目录以兼容原脚本的相对路径。实验使用 vLLM PR #66612 的固定快照，非通用插件；详见[构建与模型版本](vllm_dflash_20261223/build.json)和[依赖差异](vllm_dflash_20261223/dependency-diff.json)。`labram_serving_gemm_20261209_retry1/code/common.py` 提供共享的 GPU 锁和环境工具。

完整回放需在原工作区恢复 `runtime`、两套模型、E7 的协议、提示与普通解码参考，并使用空闲的兼容 GPU。仓库不包含这些资源、第三方运行库、服务日志或逐请求输出。完整对照文末的命令只适用于该环境。
