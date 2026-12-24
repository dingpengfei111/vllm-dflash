# 固定 K=7：如何复核 71.5%

本次只改变分块分派，不改变验证长度。A100 PCIe 40 GB，vLLM 0.34.0，Qwen3-8B BF16，原版 DFlash，批不变模式，贪心生成，最多 192 个输出 token。单个进程调用 `engine.generate`，每批清空前缀缓存，计时前后同步 GPU。每种配置按 1、4、8 路分别覆盖同一组 16 条输入。

| 8 路，每组 2 批 | 输出 token | 总秒数 | tok/s | 接受数 |
| --- | ---: | ---: | ---: | ---: |
| 普通解码 | 2,253 | 5.7754 | 390.10 | — |
| 固定 7，原有小矩阵核 | 2,253 | 8.2958 | 271.58 | 1,042 |
| 固定 7，增加分块分派 | 2,253 | 4.8368 | 465.80 | 1,042 |
| 分块分派 + 动态 7/5/3 | 2,253 | 4.6889 | 480.50 | 1,008 |

**复算**：在仓库根目录运行 `python3 check_results.py`。从 [88 条批记录](batches.csv)按方法和批大小累计输出量及秒数。吞吐是总 token / 总秒数，不平均批速率。固定 7 的两臂输出量相同，因此 `8.295833 / 4.836792 - 1 ≈ 71.52%`。不是相对普通解码的提升，也不含动态预算。8 路只有两批，不作稳态保证。

两臂都保留小行数分派。开启 `fast` 后，[分派逻辑](../vllm_spec_20261214/kernels/tuning.py)对满足布局、类型、行数和调优条件的线性层，按 `(N, K_dim, M 桶)` 选择 [Triton 核](../vllm_spec_20261214/micro/tiled.py)；其余走旧路径。这里 `K_dim` 是矩阵规约维，不是投机验证长度。该路径也能命中草稿侧等其他线性层，不能将整体提升全归因于验证核。

## 自备输入回放

[驱动](../vllm_spec_20261214/experiment.py)保留了原计时、图捕获和指标采集路径，改成显式本地参数，避免依赖下载脚本。使用与服务实验分开的环境：Linux、单张独占 SM80、Python 3.11、vLLM 0.34.0、PyTorch 2.14.0+cu130、对应 Triton。历史模型为 Qwen3-8B（`b968826d`）和 `z-lab/Qwen3-8B-DFlash-b16`（`9b41424b`）。不分发权重、提示、token 或历史请求 ID。

准备 JSON 对象，`dev` 至少 8 条，`test` 恰好 16 条。每条格式为 `{"id":"example-01","tokens":[42,123]}`，ID 唯一，token 来自目标模型的分词器。测试输出包含本地路径和 token，请将输出目录放在仓库外。对不同输入只比较自己的结果。

```bash
for arm in base dflash-7 dflash-7-fast dflash-7-fast-5x3; do
  CUDA_VISIBLE_DEVICES=0 python3 vllm_spec_20261214/experiment.py "$arm" \
    --target /models/Qwen3-8B --draft /models/DFlash \
    --inputs /private/inputs.json --output /private/new-run || break
done
```
