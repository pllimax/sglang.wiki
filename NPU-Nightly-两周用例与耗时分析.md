# SGLang 社区 Nightly NPU 流水线用例与耗时分析

> 统计窗口：2026-11-03 ~ 2026-11-16（北京时间），共 14 次定时运行。<br>
> 用例源码基线：`ed3aa8c3226eb18ca4a4d071778a0929066245cc`（2026-11-16）；复核时已对比当前 `main`（`8cb94fcc3f097a5b547dca352131a0b6a05d9ca7`），nightly 工作流与注册用例未再变化。

- 工作流：[.github/workflows/nightly-test-npu.yml](https://github.com/sgl-project/sglang/blob/ed3aa8c3226eb18ca4a4d071778a0929066245cc/.github/workflows/nightly-test-npu.yml)（固定到分析快照）
- 触发方式：定时 `cron: '0 16 * * *'`（UTC），即**北京时间每天 00:00**；另支持 `workflow_dispatch` 与 `workflow_call`
- 镜像：A3 = `sglang:main-cann9.1.0-a3`，A5 = `sglang:main-cann9.1.0-950`
- 用例注册机制：`test/registered/**` 中的 `register_npu_ci(est_time, suite, nightly=True)`，由 `test/run_suite.py` 收集执行
  - 功能 suite：`--hw npu --suite <suite> --nightly --continue-on-error --timeout-per-file <固定值>`
  - 精度/性能 suite：`--hw npu --suite <suite> --nightly --continue-on-error --timeout-from-est-time`
- 统计口径：GitHub Actions API，最近 14 次定时运行（2026-11-02 ~ 2026-11-15 UTC 创建，即 11-03 ~ 11-16 北京）
  - 「排队」= 流水线创建 → 该 job 实际开始（含 GitHub runner 调度与 `needs` 依赖等待）
  - 「整体时长」= job 开始 → job 结束（含拉镜像、checkout、装依赖、跑用例、清理）
  - 「Run test」= 仅用例执行步骤；多机 K8s Pod 创建与 NPU 资源调度发生在该步骤内部，**不计入上述“排队”，而计入执行时长**

---

## 一、流水线结构

| 阶段 | Job | Runner | 说明 |
|---|---|---|---|
| 0 | `set-image-config` | ubuntu-latest | 解析 ref / job_filter / 镜像 / 多机精度数据集（工作日 gsm8k，周末 gpqa_diamond） |
| 1 | `sgl-router-build-aarch64` | ubuntu-22.04-arm | 为 PD 分离用例编译 sgl-router |
| 2 | 单机 11 个 suite（见下） | `linux-aarch64-a3-*` / `linux-amd64-a5-4` | 并行 |
| 3 | `multi-node-poc` | linux-amd64-cpu-4 | 6 个多机 PD 分离用例，`max-parallel: 1` **串行** |
| 4 | `multi-node-mix-poc` | linux-amd64-cpu-4 | 4 个多机 PD 混合用例，`max-parallel: 1` **串行** |
| 5 | `check-all-jobs` | ubuntu-latest | 汇总表格 |

单机 suite 的卡数由 `runner_config` 决定：`nightly-1/2-npu-a3` → `linux-aarch64-a3-2-`（2 卡），
`nightly-4-npu-a3` → `a3-4-`，`nightly-8-npu-a3` → `a3-8-`，`nightly-16-npu-a3` → `a3-16-`；
精度/性能 suite 走 `_npu-single-node-test-stage.yml`：性能使用 `a3-800t-N`，A3 精度使用 `a3-2-` / `a3-16-`，A5 使用 `linux-amd64-a5-4`。
精度 suite 额外支持 `partitions` 分片（acc-2 为 4 片，nightly-4 功能 suite 为 2 片）。

---

## 二、单机 suite 与测试用例明细（11 个 suite / 50 个注册文件，其中 49 个启用；另有多机 matrix 10 个）

> 当前 workflow 共配置 60 个测试文件：单机 50 个注册文件（1 个 disabled，不参与 suite 收集）+ 多机 matrix 显式执行 10 个，实际计划执行 59 个。`est_time` 是注册的超时/估算基线，不是实测耗时。

### 1. `nightly-1-npu-a3`（2 卡 A3，超时 90 min；12 个注册文件 / 11 个启用，启用估算合计 3403 s）

| # | 用例文件 | 测试点 | 模型 | est |
|---|---|---|---|---|
| 1 | basic_function/HiCache/test_npu_hicache_mamba.py | Mamba 混合模型的 HiCache L3 状态回写/回读（`test_mamba_state_restores_from_l3`） | Qwen3.5-0.8B | 400 s |
| 2 | basic_function/HiCache/test_npu_hicache_mha.py | MHA 模型层级缓存（`--enable-hierarchical-cache --hicache-size`）下 GSM8K 精度 | Qwen2.5-7B-Instruct | 400 s |
| 3 | basic_function/backends/test_npu_sampling_backend.py | Ascend 采样后端：MMLU 精度 + greedy 一致性 | Qwen2.5-7B-Instruct | 400 s |
| 4 | basic_function/quant/test_npu_autoround_dense.py | AutoRound W4A16 稠密量化精度 | Qwen3-8B-Int4-AutoRound | 400 s |
| 5 | basic_function/quant/test_npu_autoround_moe.py | AutoRound Int4 MoE 量化精度 | Qwen3-30B-A3B-Instruct-2507-Int4-AutoRound | 400 s |
| 6 | basic_function/quant/test_npu_gptq_moe.py | GPTQ Int4 MoE 量化精度 | Qwen3-30B-A3B-GPTQ-Int4 | 400 s |
| 7 | basic_function/runtime_opts/test_npu_tp1_bf16.py | TP1 + bf16，GSM8K 精度 ≥ 0.84 | Qwen2.5-7B-Instruct | 400 s |
| 8 | basic_function/speculative_inference/test_npu_eagle3.py | EAGLE3 投机参数组合，GSM8K ≥ 0.81 | Qwen3-8B + Qwen3-8B_eagle3 | 400 s |
| 9 | basic_function/speculative_inference/test_npu_basic_sanity_eagle3.py | API 契约、decode 正确性、调度压力及 GSM8K（1400 题，≥ 0.74） | Qwen3-8B + Eagle3 draft | 200 s |
| 10 | unit/layers/attention/test_vision_backend_selection.py | VLM attention backend 选择优先级、mask 回退 SDPA（纯 CPU 单测） | — | 2 s |
| 11 | unit/npu/graph_runner/test_npu_graph_capture.py | NPU graph capture 后 replay 读取更新后的 static input | — | 1 s |
| 12 | model_loading/test_load_weights_from_remote_instance_npu.py | **disabled=`run failed`**：Engine/Server 从远端实例经 NCCL 加载权重并校验参数一致；不参与 suite 收集 | Llama-3.2-1B-Instruct | 400 s |

### 2. `nightly-2-npu-a3`（2 卡 A3，9 个用例，合计 4500 s）

| # | 用例文件 | 测试点 | 模型 | est |
|---|---|---|---|---|
| 1 | expert_parallelism/test_npu_expert_distribution_recorder_mode.py | `--expert-distribution-recorder-mode` 四种模式（stat/stat_approx/per_pass/per_token）产出 .pt 且推理成功 | Qwen3-30B-A3B-Instruct-2507 | 400 s |
| 2 | expert_parallelism/test_npu_moe_dense_tp_size.py | `--moe-dense-tp-size=1` + EPLB，GSM8K > 0.79 | DeepSeek-Coder-V2-Lite-Instruct | 400 s |
| 3 | expert_parallelism/test_npu_moe_runner_backend.py | `--moe-runner-backend`（triton/auto）与 `--ep` / `--deepep-mode` 组合 | DeepSeek-Coder-V2-Lite-Instruct | 400 s |
| 4 | runtime_opts/test_npu_tp2_bf16.py | TP2 + bf16 基础推理 | Qwen2.5-7B-Instruct | 400 s |
| 5 | runtime_opts/test_npu_tp2_fia_bf16.py | TP2 + FIA attention 后端 | Qwen2.5-7B-Instruct | 400 s |
| 6 | runtime_opts/test_npu_mla_fia_hicache_bf16.py | MLA + FIA + HiCache 组合 | Moonlight-16B-A3B-Instruct | 1400 s |
| 7 | rl/indexer_replay/test_npu_return_indexer_topk_deepseek_v4.py | `return_indexer_topk` 返回形状/取值范围 | DeepSeek-V4-Flash bf16 | 400 s |
| 8 | rl/indexer_replay/test_npu_return_indexer_topk_glm52.py | 同上（GLM-5.2） | GLM-5.2 bf16 | 400 s |
| 9 | rl/sampling_mask/test_npu_sampling_mask.py | 单请求/混合 batch 的 sampling mask 行为 | GLM-5.2 bf16 | 300 s |

### 3. `nightly-4-npu-a3`（4 卡 A3，2 个并行分片，5 个用例，合计 4500 s）

| # | 用例文件 | 测试点 | 模型 | est |
|---|---|---|---|---|
| 1 | dp_attn/test_npu_dp_attention.py | DP2TP2、mixed chunk、DP retract、DP+VLM 四种场景 | Qwen3-32B / Moonlight-16B-A3B-Instruct / Kimi-VL-A3B-Instruct | 2700 s |
| 2 | data_parallelism/test_npu_load_balance_method_pd_disaggregation.py | PD 分离负载均衡：25 个参数组合中每轮随机执行 3 个，覆盖 round_robin/auto/total_requests/total_tokens/follow_bootstrap_room | Qwen3-30B-A3B-Instruct-2507 | 600 s |
| 3 | pd_disaggregation/test_npu_pd_disaggregation.py | PD 分离 + HiCache：prefill cache 命中、多轮会话 cache_tokens 持续增长 | Qwen3-32B | 400 s |
| 4 | quant/test_npu_w4a4_quantization.py | W4A4 量化，TP4，GSM8K ≥ 0.80 | Qwen3-32B-W4A4-LAOS | 400 s |
| 5 | speculative_inference/test_npu_speculative_multi_npu.py | `--speculative-draft-load-format=dummy`、draft revision，TP4 + 服务 info 校验 | Qwen3-32B-w8a8-MindIE + Eagle3 draft | 400 s |

### 4. `nightly-8-npu-a3`（8 卡 A3，1 个用例，400 s）

| # | 用例文件 | 测试点 | 模型 | est |
|---|---|---|---|---|
| 1 | expert_parallelism/test_npu_eplb_min_rebalancing_utilization_threshold.py | `--eplb-min-rebalancing-utilization-threshold` / `--eplb-rebalance-layers-per-chunk` 是否触发重平衡，精度 ≥ 0.86 | Qwen3-30B-A3B-W8A8 | 400 s |

### 5. `nightly-16-npu-a3`（16 卡 A3，2 个用例，1100 s）

| # | 用例文件 | 测试点 | 模型 | est |
|---|---|---|---|---|
| 1 | data_parallelism/test_npu_load_balance_method.py | PD 混合负载均衡：每轮从 round_robin/auto/total_requests/total_tokens 中随机执行一种 | DeepSeek-R1-0528-W8A8 | 700 s |
| 2 | speculative_inference/test_npu_speculative_moe_a2a_backend.py | `ascend_fuseep` 后端、`--fuseep-mode 1`、`--deepep-mode auto` 与投机解码，GSM8K ≥ 0.95 | DeepSeek-R1-0528-W8A8 | 400 s |

### 6. `nightly-perf-2-npu-a3`（2 卡 A3，性能，10 个用例，每个 3600 s）

| # | 用例 | 测试点 | 模型 |
|---|---|---|---|
| 1 | qwen3_6_27b_1p_in1024x1024_30_out1024_50ms | 多模态：文本输入 30、1024×1024 图像 ×1、输出 1024；TPOT 基线 50 ms（断言 ≤ 51 ms） | Qwen3.6-27B |
| 2 | qwen3_6_27b_1p_in1080p_30_out256_50ms | 多模态：文本输入 30、1920×1080 图像 ×1、输出 256；TPOT 基线 50 ms | Qwen3.6-27B |
| 3 | qwen3_6_27b_2p_in64k_out1k_prefix90_50ms | 64k 输入、prefix 90%、输出 1k | Qwen3.6-27B |
| 4 | qwen3_6_27b_w8a8_1p_in3k5_out1k5_50ms | 3.5k/1.5k 文本吞吐 | Qwen3.6-27B-w8a8 |
| 5 | qwen3_6_27b_w8a8_1p_in64k_out1k_50ms | 64k 长上下文 | Qwen3.6-27B-w8a8 |
| 6 | qwen3_6_35b_a3b_1p_in128k_out1k_50ms | 128k 长上下文 | Qwen3.6-35B-A3B |
| 7 | qwen3_6_35b_a3b_1p_in128k_out1k_prefix90_50ms | 128k + prefix 90% | Qwen3.6-35B-A3B |
| 8 | qwen3_6_35b_a3b_1p_in3k5_out1k5_50ms | 3.5k/1.5k 吞吐 | Qwen3.6-35B-A3B |
| 9 | qwen3_6_35b_a3b_1p_in64k_out1k_50ms | 64k 长上下文 | Qwen3.6-35B-A3B |
| 10 | qwen3_6_35b_a3b_1p_in64k_out1k_prefix90_50ms | 64k + prefix 90% | Qwen3.6-35B-A3B |

### 7. `nightly-perf-4-npu-a3`（4 卡 A3，2 个用例，各 3600 s）

| 用例 | 测试点 | 模型 |
|---|---|---|
| qwen3_6_27b_w8a8_2p_in128k_out1k_50ms | 128k 长上下文 | Qwen3.6-27B-w8a8 |
| qwen3_6_27b_w8a8_2p_in16k_out1k_50ms | 16k 输入 | Qwen3.6-27B-w8a8 |

### 8. `nightly-perf-16-npu-a3`（16 卡 A3，1 个用例，3600 s，step 超时 180 min）

| 用例 | 测试点 | 模型 |
|---|---|---|
| qwen3_5_397b_w4a8_8p_in3k5_out1k5_50ms | 超大 MoE，实际 TP16，3.5k 输入/1.5k 输出吞吐（文件名保留 `8p` 遗留命名） | Qwen3.5-397B-A17B-w4a8-mtp |

### 9. `nightly-acc-2-npu-a3`（2 卡 A3，4 个并行分片，5 个用例，合计 25500 s）

| # | 用例 | 测试点 | 模型 | baseline / 实际断言 | est |
|---|---|---|---|---|---|
| 1 | moonlight_16b_a3b_bf16_1p_gsm8k | GSM8K 5-shot | Moonlight-16B-A3B-Instruct | 0.837 / ≥ 0.82863 | 1300 s |
| 2 | qwen3_6_27b_1p_gpqa | GPQA-Diamond | Qwen3.6-27B | 0.878 / ≥ 0.852747 | 6500 s |
| 3 | qwen3_6_27b_w8a8_1p_in3k5_out1k5_50ms_gpqa | GPQA-Diamond（w8a8） | Qwen3.6-27B-w8a8 | 0.878 / ≥ 0.852747 | 8400 s |
| 4 | qwen3_6_35b_a3b_1p_aime26 | AIME2026 | Qwen3.6-35B-A3B | 0.927 / ≥ 0.860333 | 6500 s |
| 5 | qwen3_6_35b_a3b_1p_in64k_out1k_prefix90_50ms_aime26 | AIME2026；文件名保留性能场景命名，测试本身未执行 64k/prefix90 压测 | Qwen3.6-35B-A3B | 0.927 / ≥ 0.860333 | 2800 s |

分片按 est_time LPT 均衡：p0=8400 s，p1=6500 s，p2=6500 s，p3=4100 s。

### 10. `nightly-acc-16-npu-a3`（16 卡 A3，1 个用例，4800 s）

| 用例 | 测试点 | 模型 | baseline / 实际断言 |
|---|---|---|---|
| glm5_top64_pruned_bf16_8p_gsm8k | 8p 稀疏剪枝模型 GSM8K | GLM-5-top64-pruned-gsm8k | 0.48 / ≥ 0.4752 |

### 11. `nightly-acc-4-npu-a5`（4 卡 A5/950，精度，2 个用例，合计 10800 s）

| # | 用例 | 测试点 | 模型 | baseline / 实际断言 | est |
|---|---|---|---|---|---|
| 1 | accuracy/models/test_npu_qwen36_block_fp8_gsm8k.py | Qwen3.6 原生 block-FP8 / MXFP8，TP2 + NEXTN，GSM8K 5-shot | Qwen3.6-35B-A3B-FP8（950DT） | — / ≥ 0.90 | 3600 s |
| 2 | deepseek_v4_flash_fp8_4p_gpqa_a5.py | DeepSeek-V4-Flash FP8 4p GPQA + DSPARK 投机接受率 > 0.5 | DeepSeek-V4-Flash-0731 | 0.874 / GPQA ≥ 0.848747 | 7200 s |

---

## 三、多机用例（PD 分离 / PD 混合）

> 多机精度用例的数据集由定时规则决定：北京时间工作日执行 GSM8K（最多 200 题），周末执行 GPQA-Diamond。下表同时列出 baseline 与按公共基类容差计算后的实际断言阈值。

### `multi-node-poc`（6 个用例，`max-parallel: 1` 串行）

| # | 用例 | 部署 | 测试点 | 模型 |
|---|---|---|---|---|
| 1 | deepseek_v4_flash_w8a8_1p1d_16p_in128k_out1k_prefix90_20ms | 1P+1D，16 NPU | AISBench：128k 输入、prefix 90%、90 请求；TPOT baseline 20 ms（≤ 21 ms）、TTFT ≤ 7140 ms、输出吞吐 ≥ 945.56672 token/s | DeepSeek-V4-Flash-0731-w8a8 |
| 2 | deepseek_v4_flash_0731_w8a8_1p1d_16p_gpqa | 1P+1D，16 NPU | 工作日 GSM8K 0.90 / ≥ 0.891；周末 GPQA 0.874 / ≥ 0.848747；另测 32k shared-prefix，L2 host 命中率 > 0% | DeepSeek-V4-Flash-0731-w8a8 |
| 3 | deepseek_v4_pro_0813_w4a8_1p1d_32p_gpqa | 2P+2D，32 NPU | 工作日 GSM8K 0.92 / ≥ 0.9108；周末 GPQA 0.85 / ≥ 0.824747；另测 L2 host 命中率 > 0% | DeepSeek-V4-Pro-0813-w4a8 |
| 4 | glm_5_3_w8a8_1p1d_32p_pcp_gpqa | 2P+2D，32 NPU | PCP + EPLB；工作日 GSM8K 0.92 / ≥ 0.9108；周末 GPQA 0.912 / ≥ 0.886747 | GLM-5.3-w8a8 |
| 5 | glm_5_3_w8a8_1p1d_32p_dcp_gpqa | 2P+2D，32 NPU | DCP + EPLB；工作日/周末数据集及阈值同 PCP | GLM-5.3-w8a8 |
| 6 | glm_5_3_w8a8_1p1d_32p_in128k_out1k_prefix90_20ms | 2P+2D，32 NPU | 性能：128k 输入、prefix 90%、256 prompts | GLM-5.3-w8a8 |

### `multi-node-mix-poc`（4 个用例，`max-parallel: 1` 串行）

| # | 用例 | 部署 | 测试点 | 模型 |
|---|---|---|---|---|
| 1 | kimi_k3_w4a8_32p_gpqa | 4 节点 / 64 NPU，TP64 + attn-DP4（`32p` 为遗留命名） | 工作日 GSM8K 0.92 / ≥ 0.9108；周末 GPQA 0.935 / ≥ 0.909747；另测 64k shared-prefix（96 请求、C32），L2 host 命中率 > 10% | Kimi-K3-W4A8 |
| 2 | deepseek_v4_pro_16p_in128k_out1k_prefix90_20ms | 2 节点，PD 混合 | 性能 + RadixCache | DeepSeek-V4-Pro-0813-w4a8 |
| 3 | kimi_k3_w4a8_32p_mix_in128k_out1_prefill | 4 节点 / 64 NPU，TP16 + PP4 | 纯 prefill：128k 输入/1 token 输出，C1，平均 TTFT ≤ 20.4 s（baseline 20 s + 2% 容差） | Kimi-K3-W4A8 |
| 4 | kimi_k3_w4a8_32p_mix_in128k_out1k_decode_prefix | 4 节点 / 64 NPU，TP64 + attn-DP4 | 纯 decode：128k 全共享前缀，12 请求、C12，平均 TPOT ≤ 31 ms（baseline 30 ms + 1 ms） | Kimi-K3-W4A8 |

> 这些多机用例在源码中 `suite=""`，不参与 suite 自动收集，而由工作流 matrix 的 `test_case` 直接执行。其中 7 个文件虽带 `disabled` 注册标记，但直接文件执行不经过 `run_suite.py` 的 disabled 过滤，因此仍属于 nightly 实际执行的 10 个用例。

---

## 四、执行时长统计（14 次定时运行）

### 4.1 单次流水线总时长（创建 → 完成）

| 日期（北京时间） | 结论 | 总时长 |
|---|---|---|
| 11-16 | failure | 6.46 h |
| 11-15 | failure | 6.38 h |
| 11-14 | failure | 6.66 h |
| 11-13 | failure | 8.75 h |
| 11-12 | failure | 7.82 h |
| 11-11 | failure | 9.45 h |
| 11-10 | cancelled | 9.55 h |
| 11-09 | failure | 9.28 h |
| 11-08 | failure | 8.87 h |
| 11-07 | failure | 11.87 h |
| 11-06 | failure | 13.13 h |
| 11-05 | failure | 14.20 h |
| 11-04 | failure | 14.95 h |
| 11-03 | failure | 15.23 h |

总时长：min 6.38 h / 中位 9.36 h / **avg 10.19 h** / max 15.23 h。运行结论为 **13 次 `failure`、1 次 `cancelled`**；末尾 `check-all-jobs` 为 0/14 success。

### 4.2 单机与多机聚合对比

| 类型 | 排队样本 | 排队 avg / median / max（min） | 整体执行 avg / median / max（min） | Run test avg / median（min） |
|---|---:|---|---|---|
| 单机 `nightly-*` | 210 | 3.4 / 1.1 / 78.6 | 46.7 / 40.2 / 212.8 | 41.8 / 32.6 |
| 多机 `multi-node-*` | 131 | **292.3 / 246.1 / 834.7** | **53.2 / 34.5 / 227.3** | 47.6 / 29.5 |

- 单机样本按实际 job/分片计数，不等于测试文件数；多机每个 matrix 项是一个独立 job。
- 多机整体执行包含 11-10 取消运行中 1 个约 0 分钟的 matrix 记录；剔除该异常项后，130 个有效执行样本的 avg / median 为 **53.6 / 36.7 min**。
- 多机平均排队 **292.3 min = 4.87 h**，从 run 创建开始计时，包含门禁依赖和同 matrix 串行等待，不能全部归因于 runner 或 NPU 资源不足。

### 4.3 各 Job / 用例组时长

| 用例组 | 样本 | 排队 avg/max（min） | 整体 avg/max（h） | 仅 Run test avg/max（h） | 成功 |
|---|---|---|---|---|---|
| nightly-acc-4-npu-a5（2 用例） | 14 | 11.8 / 78.6 | 1.67 / 3.22 | 1.60 / 2.70 | 9/14 |
| multi-node-mix-poc（当前 4 用例） | 56 | 446.6 / 834.7 | 1.22 / 3.08 | 1.12 / 2.98 | 28/56 |
| nightly-perf-2-npu-a3（10 用例） | 14 | 5.4 / 31.1 | 1.15 / 1.59 | 1.14 / 1.57 | 8/14 |
| nightly-acc-16-npu-a3（1 用例） | 14 | 3.2 / 12.4 | 0.91 / 1.47 | 0.88 / 1.43 | 10/14 |
| nightly-acc-2-npu-a3（5 用例 / 4 分片） | 56 | 2.0 / 10.4 | 0.84 / 3.55 | 0.80 / 3.51 | 36/56 |
| nightly-4-npu-a3（5 用例 / 2 分片） | 28 | 1.4 / 4.5 | 0.78 / 1.59 | 0.62 / 1.51 | 19/28 |
| nightly-1-npu-a3（11 个启用用例） | 14 | 1.3 / 2.6 | 0.78 / 1.98 | 0.65 / 0.92 | 11/14 |
| nightly-2-npu-a3（9 用例） | 14 | 1.4 / 2.4 | 0.67 / 1.75 | 0.54 / 0.88 | 9/14 |
| multi-node-poc（当前 6 用例） | 75 | 177.1 / 432.1 | 0.65 / 3.79 | 0.55 / 3.69 | 16/75 |
| nightly-16-npu-a3（2 用例） | 14 | 3.0 / 13.7 | 0.62 / 1.69 | 0.45 / 0.63 | 10/14 |
| nightly-perf-16-npu-a3（1 用例） | 14 | 6.0 / 30.6 | 0.37 / 0.71 | 0.32 / 0.54 | 13/14 |
| nightly-8-npu-a3（1 用例） | 14 | 1.6 / 3.3 | 0.33 / 1.47 | 0.19 / 0.29 | 12/14 |
| nightly-perf-4-npu-a3（2 用例） | 14 | 6.9 / 31.0 | 0.25 / 0.34 | 0.24 / 0.32 | 13/14 |

> 多机组样本包含统计窗口内的历史 matrix 项，且 11-10 运行提前取消，所以组样本数不等于“当前用例数 × 14”。本表整体/Run test 均值沿用正时长记录口径，与 4.2 中明确包含零时长异常项的聚合口径略有差异。

### 4.4 每天单机阶段与多机阶段跨度

阶段跨度不是该阶段所有 job 时长的简单相加：单机阶段从首个 job 开始到最后一个 `nightly-*` job 完成；多机阶段从首个多机 job 开始到最后一个多机 job 完成。重叠列只统计单机尾段与多机阶段的正重叠时间。

| 日期（北京） | 单机阶段跨度（h） | 多机阶段跨度（h） | 单/多机重叠（min） | 整条 run（h） |
|---|---:|---:|---:|---:|
| 11-03 | 3.66 | 11.56 | 0 | 15.23 |
| 11-04 | 3.55 | 11.39 | 0 | 14.95 |
| 11-05 | 3.57 | 10.62 | 0 | 14.20 |
| 11-06 | 2.12 | 11.80 | 47.7 | 13.13 |
| 11-07 | 0.55 | 11.32 | 0 | 11.87 |
| 11-08 | 2.09 | 7.70 | 55.5 | 8.87 |
| 11-09 | 1.73 | 8.01 | 28.0 | 9.28 |
| 11-10 | 2.03 | 7.95 | 26.3 | 9.55 |
| 11-11 | 3.60 | 7.53 | 101.4 | 9.45 |
| 11-12 | 1.56 | 6.25 | 0 | 7.82 |
| 11-13 | 1.50 | 7.33 | 4.6 | 8.75 |
| 11-14 | 2.26 | 5.11 | 43.0 | 6.66 |
| 11-15 | 2.05 | 4.95 | 36.9 | 6.38 |
| 11-16 | 2.28 | 5.39 | 72.8 | 6.46 |
| **平均** | **2.33** | **8.35** | **29.7** | **10.19** |
| **中位** | **2.11** | **7.82** | — | **9.36** |

单机阶段范围 0.55–3.66 h，多机阶段范围 4.95–11.80 h。重叠尾段主要来自不在多机门禁中的 A5 等单机 job，不能再叠加到关键路径总时长中。

### 4.5 按关键路径拆解整条流水线

多机门禁为 `nightly-perf-{2,4,16}-npu-a3`、`nightly-acc-{2,16}-npu-a3` 和 `sgl-router-build-aarch64`。下表各段首尾相接，不重复计算单机与多机的重叠部分。

| 关键路径段 | 平均 | 中位 | 说明 |
|---|---:|---:|---|
| run 创建 → 多机门禁全部完成 | 109.6 min（1.83 h） | 89.0 min | 包含平均约 0.1 min 的 `set-image-config` |
| 门禁完成 → 首个多机 job 开始 | 0.4 min | 0.4 min | 启动开销很小 |
| 首个多机开始 → 最后多机完成 | 501.0 min（8.35 h） | 469.5 min | 两个 matrix 依次串行 |
| 最后多机完成 → run 完成 | 0.1 min | 0.1 min | `check-all-jobs` 汇总 |
| **整条 run** | **611.2 min（10.19 h）** | **561.9 min（9.36 h）** | 与 4.1 的 API 总时长一致 |

- 门禁最后完成者分布：`nightly-perf-2-npu-a3` 7 次、`nightly-acc-2-npu-a3` 5 次、`nightly-perf-16-npu-a3` 1 次、`nightly-acc-16-npu-a3` 1 次。
- `multi-node-poc` 阶段平均 3.51 h，`multi-node-mix-poc` 阶段平均 4.83 h；后者依赖前者完成，因此平均多机跨度约 8.35 h。
- 相邻多机 job 的平均交接间隔仅 0.42 min，说明 GitHub job 的启动/交接本身不是主要瓶颈。

### 4.6 当前 10 条多机用例的单次执行时长

下表为 job 整体执行时长，包含多机 `Run test` 步骤内的 K8s Pod 创建与 NPU 调度，不包含从 run 创建到 job 开始的依赖排队。

| # | 用例 | 样本 | avg（min） | median（min） | min（min） | max（min） | 成功 |
|---|---|---:|---:|---:|---:|---:|---:|
| 1 | deepseek_v4_flash_w8a8_1p1d_16p_in128k_out1k_prefix90_20ms | 11 | 51.7 | 44.7 | 15.2 | 90.3 | 0/11 |
| 2 | deepseek_v4_flash_0731_w8a8_1p1d_16p_gpqa | 14 | 16.4 | 15.7 | 11.8 | 23.8 | 0/14 |
| 3 | deepseek_v4_pro_0813_w4a8_1p1d_32p_gpqa | 14 | 47.4 | 19.6 | 17.2 | 227.3 | 0/14 |
| 4 | glm_5_3_w8a8_1p1d_32p_pcp_gpqa | 6 | 15.0 | 13.8 | 5.9 | 27.6 | 3/6 |
| 5 | glm_5_3_w8a8_1p1d_32p_dcp_gpqa | 6 | 16.1 | 12.8 | 5.3 | 31.2 | 3/6 |
| 6 | glm_5_3_w8a8_1p1d_32p_in128k_out1k_prefix90_20ms | 6 | 23.5 | 23.5 | 6.4 | 40.9 | 3/6 |
| 7 | kimi_k3_w4a8_32p_gpqa | 13 | 100.5 | 67.0 | 64.2 | 184.9 | 6/13 |
| 8 | deepseek_v4_pro_16p_in128k_out1k_prefix90_20ms | 13 | 34.6 | 27.1 | 22.9 | 67.0 | 12/13 |
| 9 | kimi_k3_w4a8_32p_mix_in128k_out1_prefill | 13 | 69.7 | 64.2 | 39.9 | 152.2 | 7/13 |
| 10 | kimi_k3_w4a8_32p_mix_in128k_out1k_decode_prefix | 13 | 72.4 | 64.8 | 49.1 | 183.6 | 0/13 |

逐次矩阵如下。单元格为“整体执行分钟数 + 结论”，`S` = success，`F` = failure，`—` = 该次未执行；日期均为北京时间。

| 日期 | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 | 10 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 11-03 | — | 16F | 18F | — | — | — | 67F | 52S | 152F | 79F |
| 11-04 | — | 15F | 24F | — | — | — | 67F | 54S | 150F | 66F |
| 11-05 | — | 19F | 21F | — | — | — | 174S | 25S | 55S | 51F |
| 11-06 | 79F | 24F | 20F | — | — | — | 185S | 47S | 84S | 184F |
| 11-07 | 45F | 12F | 200F | — | — | — | 139S | 23S | 42S | 51F |
| 11-08 | 35F | 17F | 21F | — | — | — | 129S | 27S | 40S | 49F |
| 11-09 | 34F | 16F | 21F | — | — | — | 144S | 24S | 40S | 54F |
| 11-10 | 90F | 17F | 227F | — | — | — | — | — | — | — |
| 11-11 | 78F | 15F | 19F | 28S | 29S | 41S | 75S | 24S | 43S | 97F |
| 11-12 | 64F | 13F | 19F | 23S | 31S | 40S | 64F | 24S | 41S | 52F |
| 11-13 | 65F | 15F | 17F | 21S | 19S | 39S | 64F | 67F | 64F | 64F |
| 11-14 | 30F | 15F | 19F | 6F | 6F | 7F | 64F | 26S | 65F | 65F |
| 11-15 | 15F | 18F | 18F | 6F | 5F | 6F | 67F | 30S | 64F | 65F |
| 11-16 | 33F | 18F | 19F | 7F | 7F | 8F | 67F | 29S | 67F | 65F |

> 11-10 对应运行被取消，仅执行了前三个当前用例。窗口内还存在 `glm_5_2_w8a8_2p2d_32p_{pcp,dcp}_gpqa`、`deepseek_v4_flash_..._in8k_out1k_50ms` 等历史 matrix 变体；它们计入 4.2/4.3 的组统计，但不混入本表“当前 10 条”的单例统计。
>
> 当前 10 条各自样本均值相加约 447.3 min（7.46 h），其中 Kimi 三条合计约 242.6 min（4.04 h）。由于各用例有效样本窗口不同，该求和用于观察构成，不等同于 14 次运行的逐日多机阶段均值。

---

## 五、多机排队瓶颈与优化建议

### 5.1 瓶颈判断

1. **主瓶颈是依赖关系和串行编排，而不是 GitHub job 交接。** 多机先等待平均 1.83 h 的单机门禁，再依次经历平均 3.51 h 的 `poc` 和 4.83 h 的 `mix`；相邻 job 交接平均只有 0.42 min。4.87 h 的多机平均排队主要是从 run 创建起累计的 `needs` 与 `max-parallel: 1` 等待。
2. **多机实际执行本身也构成长关键路径。** 多机阶段平均 8.35 h，当前 10 条用例均值合计约 7.46 h；仅 Kimi 三条就约 4.04 h。因此只降低“排队”而不改变串行执行，仍无法把总时长降到很短。
3. **持续失败和异常长尾浪费串行资源。** DeepSeek Flash/Pro 两条精度用例两周均 0 成功，Kimi decode-prefix 为 0/13；DeepSeek Pro 精度单例最长 227.3 min。失败用例仍占据串行通道，会放大后续排队。
4. **现有 API 数据不能单独量化 K8s/NPU 调度瓶颈。** Pod 创建、NPU 分配和测试执行都在 `Run test` 内；若要区分资源等待与模型执行，必须补充步骤内时间戳，不能用 GitHub queue 指标替代。

### 5.2 优化建议（按优先级）

1. **确认并解除 `mix` 对整个 `poc` 的硬依赖（若二者没有真实数据依赖）。** 让两组在多机门禁后并行启动。按平均阶段跨度粗估，多机跨度可由 `3.51 + 4.83` 降为约 `max(3.51, 4.83) = 4.83 h`，理论平均节省约 **3.51 h**，整条 run 约降至 **6.68 h**。这是以两组可同时获得独立 NPU 资源为前提的理想估算；若共享同一资源池，直接并行可能只增加竞争。
2. **按资源容量逐步提高 matrix 并发。** 将 16/32/64 NPU 用例按资源池和节点拓扑分组，在容量允许时先试 `max-parallel: 2`，同时监控 Pod Pending、NPU 利用率和失败率。不要在没有资源核算时直接全量并行。
3. **补充多机调度链路观测。** 在 `run_npu_e2e_test.py` 或测试基类中分别记录 Pod 创建、Pod Ready、NPU 分配完成、服务 Ready、压测开始/结束时间，并上报为结构化指标。这样才能判断剩余执行时长中资源调度占多少。
4. **优先治理持续失败与长尾用例。** 先修复 DeepSeek 两条 0 成功精度和 Kimi decode-prefix 的 0/13 失败；对环境性失败设置明确超时、日志采集和可重试策略。需要隔离时应有负责人和恢复期限，避免用永久禁用换取表面时长下降。
5. **单机侧优先优化真正的门禁尾项。** 重点关注 7 次最后完成的 `nightly-perf-2-npu-a3` 和 5 次最后完成的 `nightly-acc-2-npu-a3`；后者可继续检查 8400 s 的 w8a8 GPQA 分片。A5 虽平均 1.67 h，但不在多机门禁中且尾段已与多机重叠，不是当前总时长的第一优化对象。

---

## 六、数据来源与复核说明

- 工作流与用例源码：`sgl-project/sglang` 快照 `ed3aa8c3226eb18ca4a4d071778a0929066245cc`，并对比 `8cb94fcc3f097a5b547dca352131a0b6a05d9ca7`；两个版本间 nightly workflow 和本报告涉及的注册用例未变化。
- 运行数据：GitHub REST API 的 [nightly-test-npu 定时运行](https://github.com/sgl-project/sglang/actions/workflows/nightly-test-npu.yml?query=event%3Aschedule)、jobs 与 job steps；抓取并复核于 2026-11-16。
- 时长均由 API 原始时间戳重新计算；avg 为算术平均，median 为中位数。`est_time` 仅用于注册估算/超时，不作为实测时长。
- 多机 `disabled` 标记只影响 suite 自动收集，不影响 workflow matrix 对文件的直接执行；因此报告将当前配置 60 个文件与实际计划执行 59 个文件分开计数。
