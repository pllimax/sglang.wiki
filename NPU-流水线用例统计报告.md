# 三条 NPU 流水线用例统计报告

> 统计日期：2026-11-12
> 统计口径：**用例 = `test_*.py` 文件个数（去重）**，基于仓库自身 CI 注册机制（`register_npu_ci` 的 suite 归属，AST 解析，剔除 disabled 注册）。
> 代码版本：sgl-project/sglang `main`、Ascend/sglang `testcases-261015`（均 2026-11-12 浅克隆）。

## 总览

| 流水线 | 用例总数(去重) | 功能 | 精度 | 性能 |
|---|---|---|---|---|
| ① sglang main PR（pr-test-npu.yml） | 45 | 38 | 3 | 4 |
| ② sglang main nightly（nightly-test-npu.yml） | 61 | 28 | 14 | 19 |
| ③ Ascend testcases-261015 full-test（full-test-npu.yml） | 463 | 372 | 49 | 42 |

---

## ① sglang main PR NPU 流水线（pr-test-npu.yml）

- 触发：`pull_request`（NPU 路径），含 coverage 收集模式（coverage_mode）与"按覆盖率推荐测试"机制。
- 结构：check-changes → pr-gate → base-a（托管 runner 单测）→ base-b 基础功能 → base-c 精度/性能，另有 2 个 multimodal-gen diffusion job（pytest 方式，非 suite 注册口径，不计入）。

各 suite 用例数：

| Suite | 用例数 | 类型 | Runner（非覆盖模式 / 覆盖模式） |
|---|---|---|---|
| base-a-test-npu | 12 | 功能 | ubuntu-latest（托管，torch_npu 打桩） |
| base-b-test-1-npu-a3 | 11 | 功能 | linux-aarch64-a3-2- / 800t-2 |
| base-b-test-2-npu-a3 | 9 | 功能 | linux-aarch64-a3-2- / 800t-2 |
| base-b-test-4-npu-a3 | 4 | 功能 | linux-aarch64-a3-4- / 800t-4 |
| base-b-test-8-npu-a3 | 1 | 功能 | linux-aarch64-a3-8- / 800t-8 |
| base-b-test-16-npu-a3 | 1 | 功能 | linux-aarch64-a3-16- / 800t-16 |
| base-c-test-acc-2-npu-a3 | 1 | 精度 | linux-aarch64-a3-2- / 800t-2 |
| base-c-test-acc-16-npu-a3 | 2 | 精度 | linux-aarch64-a3-16- / 800t-16 |
| base-c-test-perf-2-npu-a3 | 3 | 性能 | linux-aarch64-a3-800t-2 |
| base-c-test-perf-16-npu-a3 | 1 | 性能 | linux-aarch64-a3-800t-16 |
| **合计（去重）** | **45** | 功能 38 / 精度 3 / 性能 4 | |

**性能用例（4 条）覆盖模型**：Qwen3.6-27B、Qwen3.6-35B-A3B、Qwen3.5-397B 系列（qwen3_5_397b 目录）。

**Runner 汇总**：`ubuntu-latest`（base-a 单测/调度/覆盖率作业）、`linux-aarch64-a3-2-`、`linux-aarch64-a3-4-`、`linux-aarch64-a3-8-`、`linux-aarch64-a3-16-`（基础功能与精度）、`linux-aarch64-a3-800t-2`、`linux-aarch64-a3-800t-16`（性能）、覆盖模式追加 `800t-4/800t-8`；diffusion job 用 `800t-2`、`800t-4`。容器镜像 `ascend-ci/cann:9.1.0-a3-ubuntu22.04-py3.12`。

---

## ② sglang main nightly NPU 流水线（nightly-test-npu.yml）

- 结构：nightly-{1,2,4,8,16}-npu-a3 基础功能 + nightly-perf-{2,4,16} 性能 + nightly-acc-{2,16}（A3）与 nightly-acc-4-npu-a5（A5）精度 + 多机 POC 矩阵（显式列 10 条测试文件，A3 多机 PD 分离/混部）。

各 suite 用例数：

| Suite | 用例数 | 类型 | Runner |
|---|---|---|---|
| nightly-1-npu-a3 | 11 | 功能 | linux-aarch64-a3-2- |
| nightly-2-npu-a3 | 9 | 功能 | linux-aarch64-a3-2- |
| nightly-4-npu-a3 | 5 | 功能 | linux-aarch64-a3-4- |
| nightly-8-npu-a3 | 1 | 功能 | linux-aarch64-a3-8- |
| nightly-16-npu-a3 | 2 | 功能 | linux-aarch64-a3-16- |
| nightly-perf-2-npu-a3 | 10 | 性能 | linux-aarch64-a3-800t-2 |
| nightly-perf-4-npu-a3 | 2 | 性能 | linux-aarch64-a3-800t-4 |
| nightly-perf-16-npu-a3 | 2 | 性能 | linux-aarch64-a3-800t-16 |
| nightly-acc-2-npu-a3 | 5 | 精度 | linux-aarch64-a3-2- |
| nightly-acc-16-npu-a3 | 2 | 精度 | linux-aarch64-a3-16- |
| nightly-acc-4-npu-a5 | 2 | 精度 | linux-amd64-a5-4 |
| 多机显式用例 | 10 | 性能 5、精度 5 | linux-amd64-cpu-4（调度） |
| **合计（去重）** | **61** | 功能 28 / 精度 14 / 性能 19 | |

**性能用例（19 条）覆盖模型**：
- DeepSeek-V4-Flash（16P PD 分离）、DeepSeek-V4-Pro（16P 混部）
- Eco-Tech/GLM-5.3-w8a8（32P PD 分离）
- sgl-npu/Kimi-K3-W4A8（32P 混部 prefill/decode）、RadixArk/Kimi-K3-DSpark
- Qwen3.6-27B、Qwen3.6-35B-A3B、Qwen3.5-397B 系列
- 精度侧多机另覆盖 DeepSeek-V4-Flash / DeepSeek-V4-Pro / GLM-5.3（PCP/DCP）/ Kimi-K3（GPQA）

**Runner 汇总**：`ubuntu-latest`、`linux-aarch64-a3-{2,4,8,16}-`（功能/精度）、`linux-aarch64-a3-800t-{2,4,16}`（性能）、`linux-amd64-a5-4`（A5 精度）、`linux-amd64-cpu-4`（多机调度）。

---

## ③ Ascend testcases-261015 full-test 流水线（full-test-npu.yml）

- 触发：workflow_dispatch（手动），可按 job 过滤；测试镜像 `lmsysorg/sglang:main-cann9.1.0-a3`（CANN 9.1.0，Atlas A3）。
- 结构：**嵌套调用 nightly-test-npu.yml**（nightly 功能/精度/性能全套）+ full 系列单机 job（`run_suite.py --hw npu --suite full-*`）+ 多机 POC 矩阵（显式列 15 条）。coverage 模式下功能/精度套件收集覆盖率。
- 分类依据：suite 名中 `-acc-`（精度）、`-perf-`（性能），其余为功能。

各 suite 用例数：

| Suite | 用例数 | 类型 | Runner |
|---|---|---|---|
| full-1-npu-a3 | 171 | 功能 | linux-aarch64-a3-2 |
| full-2-npu-a3 | 64 | 功能 | linux-aarch64-a3-2 |
| full-4-npu-a3 | 49 | 功能 | linux-aarch64-a3-4 |
| full-8-npu-a3 | 21 | 功能 | linux-aarch64-a3-8 |
| full-16-npu-a3 | 27 | 功能 | linux-aarch64-a3-16 |
| full-acc-2-npu-a3 | 16 | 精度 | linux-aarch64-a3-800i-2 |
| full-acc-4-npu-a3 | 15 | 精度 | linux-aarch64-a3-800i-4 |
| full-acc-16-npu-a3 | 9 | 精度 | linux-aarch64-a3-800i-16 |
| full-perf-2-npu-a3 | 3 | 性能 | linux-aarch64-a3-800t-2 |
| full-perf-4-npu-a3 | 1 | 性能 | linux-aarch64-a3-800t-4 |
| full-perf-8-npu-a3 | 2 | 性能 | linux-aarch64-a3-800t-8 |
| full-perf-16-npu-a3 | 9 | 性能 | linux-aarch64-a3-800t-16 |
| nightly-1/2/4/8/16-npu-a3 | 16/11/9/2/3 | 功能 | a3-2/2/4/8/16 |
| nightly-acc-2/4/16-npu-a3 | 5/0/2 | 精度 | 800i-2/4/16 |
| nightly-perf-2/4/8/16-npu-a3 | 10/2/0/2 | 性能 | 800t-2/4/8/16 |
| 多机显式用例 | 15 | 性能 12、精度 3 | linux-amd64-cpu-8 / cpu-4（调度） |
| **合计（去重）** | **463** | 功能 372 / 精度 49 / 性能 42 | |

注：glm5_1 / glm5_2 / kimi 系列性能文件未注册到单机 suite，仅经多机 POC 矩阵运行；`npu/performance/mimo_v2_5_pro/` 下 4 个文件未注册到任何 suite，不参与任何流水线。

**性能用例（42 条）覆盖模型**：
- Eco-Tech/GLM-5.1-w4a8（含 3P1D/1P1D 单机与 16P 混部多机）
- Eco-Tech/GLM-5.2-w4a8（4P1D/3P1D/2P1D 多机 PD 分离）、Eco-Tech/GLM-5.2-w8a8（16P 混部）
- Qwen/Qwen3.5-35B-A3B、Qwen/Qwen3.5-122B-A10B、Qwen3.5-397B 系列（9 条集中在 16 卡性能套件）
- Qwen/Qwen3.6-27B、Qwen/Qwen3.6-35B-A3B
- DeepSeek-V4-Flash（16 卡性能套件）
- 精度侧多机另覆盖 Eco-Tech/Kimi-K2.6-w4a8（AIME25）、sgl-npu/Kimi-K3-W4A8（GPQA）

**Runner 汇总**：
- `ubuntu-latest`：镜像配置、总检查。
- 基础功能：`linux-aarch64-a3-{2,4,8,16}`；精度：`linux-aarch64-a3-800i-{2,4,16}`；性能：`linux-aarch64-a3-800t-{2,4,8,16}`。
- 多机调度：`linux-amd64-cpu-8`、`linux-amd64-cpu-4`；覆盖率模式追加 `linux-aarch64-a3-2`、`linux-amd64-cpu-4`（镜像 `ascend-ci/sglang:main-x86`）。

---

## ④ 按 runner 资源池维度统计模型

资源池划分（用户口径，补充多机实际执行资源）：
- **560T 池** = runner `linux-aarch64-a3-x` / `linux-aarch64-a3-x-`（基础功能+部分精度）∪ `linux-aarch64-a3-800i-x`（精度）
- **752T 池** = runner `linux-aarch64-a3-x` / `linux-aarch64-a3-x-` ∪ `linux-aarch64-a3-800t-x`（性能）∪ **多机 matrix 用例**
- **多机归属说明**：`linux-amd64-cpu-4/8` 只负责多机任务调度，实际测试在 A3 多机资源上执行，因此这些用例及其模型归入 **752T**，不再因调度 runner 是 CPU 而排除。
- 不计入：`ubuntu-latest`、`linux-amd64-a5-4`（A5 精度）。

### 560T 资源池涉及的模型（423 条用例）

| 类别 | 模型 |
|---|---|
| DeepSeek 系 | Eco-Tech/DeepSeek-V4-Flash-0731-w8a8、deepseek_v3_2、vllm-ascend/DeepSeek-V2-Lite-W8A8 |
| Kimi / MiniMax 系 | Eco-Tech/Kimi-K2.6-w4a8、moonshotai/Moonlight-16B-A3B-Instruct、Eco-Tech/MiniMax-M2.5-w8a8-QuaRot、sgl-npu/MiniMax-M2.5-eagel-model-0318、iridiumine/MiMo-V2-Flash-W8A8 |
| GLM 系 | THUDM/GLM-4.5、ZhipuAI/GLM-4.7-Flash、ZhipuAI/GLM-5.2、aleoyang/Qwen3-32B-w8a8-MindIE、yzgjhdxf/GLM-5-top64-pruned-gsm8k |
| Qwen 文本系 | Qwen/Qwen2-0.5B-Instruct、Qwen/Qwen2.5-7B-Instruct、RedHatAI/Qwen2.5-0.5B-Instruct-quantized.w8a8、Qwen/Qwen3-0.6B、Qwen/Qwen3-8B-W8A8、Qwen/Qwen3-32B、Qwen/Qwen3-30B-A3B-Instruct-2507、Qwen/Qwen3-30B-A3B-w8a8、vllm-ascend/Qwen3-30B-A3B-W8A8、Qwen/Qwen3-Next-80B-A3B-Instruct、vllm-ascend/Qwen3-Next-80B-A3B-Instruct-W8A8、Qwen/Qwen3.5-0.8B、Qwen/Qwen3.5-9B、Qwen/Qwen3.5-27B、Qwen/Qwen3.5-35B-A3B、Eco-Tech/Qwen3.5-397B-A17B-w4a8-mtp、Qwen/Qwen3.6-27B、Eco-Tech/Qwen3.6-27B-w8a8、Qwen/Qwen3.6-35B-A3B |
| Qwen VLM / 投机 | Qwen/Qwen3-VL-8B-Instruct、Qwen/Qwen3-VL-8B-Thinking、Qwen/Qwen3-VL-30B-A3B-Instruct、Qwen/Qwen3-VL-30B-A3B-Thinking、Qwen/Eagle3-Qwen3-8B-zh、Zjcxy-SmartAI/Eagle3-Qwen3-32B-zh、Qwen/Qwen3-a3B_eagle3 |
| 其他 | meta-llama/Llama-3.1-8B-Instruct、meta-llama/Llama-3.2-1B-Instruct、openai/gpt-oss-20b、nvidia/llama-3.1-nemoguard-8b-topic-control、pbevan11/llama-3.1-8b-ocr-correction、philschmid/code-llama-3-1-8b-text-to-sql-lora、工具对比类 1 条（模型由外部参数指定） |

### 752T 资源池涉及的模型（436 条用例：412 条单机 + 24 条多机）

| 类别 | 模型 |
|---|---|
| DeepSeek 系 | Eco-Tech/DeepSeek-V4-Flash-0731-w8a8、**Eco-Tech/DeepSeek-V4-Pro-0813-w4a8（多机）**、**Howeee/DeepSeek-R1-0528-w8a8（多机）**、vllm-ascend/DeepSeek-V2-Lite-W8A8、**vllm-ascend/DeepSeek-V3.2-W8A8（多机）** |
| Kimi / Moonlight 系 | Eco-Tech/Kimi-K2.6-w4a8（单机+多机）、**lightseekorg/kimi-k2.6-eagle3（多机）**、**RadixArk/Kimi-K3-DSpark（多机）**、**sgl-npu/Kimi-K3-W4A8（多机）**、moonshotai/Moonlight-16B-A3B-Instruct、iridiumine/MiMo-V2-Flash-W8A8 |
| GLM 系 | THUDM/GLM-4.5、ZhipuAI/GLM-5.2、**Eco-Tech/GLM-5.1-w4a8（多机）**、**Eco-Tech/GLM-5.2-w4a8（多机）**、**Eco-Tech/GLM-5.2-w8a8（多机）**、**Eco-Tech/GLM-5.3-w8a8（多机）**、yzgjhdxf/GLM-5-top64-pruned-gsm8k |
| Qwen 系 | Qwen/Qwen2-0.5B-Instruct、Qwen/Qwen2.5-7B-Instruct、RedHatAI/Qwen2.5-0.5B-Instruct-quantized.w8a8、Qwen/Qwen3-0.6B、Qwen/Qwen3-30B-A3B-w8a8、Qwen/Qwen3-VL-8B-Thinking、Qwen/Qwen3-a3B_eagle3、Qwen/Qwen3.5-0.8B、Qwen/Qwen3.5-35B-A3B、Qwen/Qwen3.5-122B-A10B、Eco-Tech/Qwen3.5-397B-A17B-w4a8-mtp、Qwen/Qwen3.6-27B、Eco-Tech/Qwen3.6-27B-w8a8、Qwen/Qwen3.6-35B-A3B |
| 其他 | meta-llama/Llama-3.1-8B-Instruct、meta-llama/Llama-3.2-1B-Instruct、openai/gpt-oss-20b、nvidia/llama-3.1-nemoguard-8b-topic-control、pbevan11/llama-3.1-8b-ocr-correction、philschmid/code-llama-3-1-8b-text-to-sql-lora、工具对比类 1 条 |

多机调度补充：main nightly 10 条与 Ascend full-test 15 条多机 matrix 用例中，`test_npu_kimi_k3_w4a8_32p_gpqa` 为两边共有，按文件路径去重后为 **24 条**，涉及 **12 个模型标识**。其中 DeepSeek-V4-Flash-0731-w8a8、Kimi-K2.6-w4a8 原本已由单机的 752T 用例覆盖，其余 **10 个模型标识为本次新并入 752T**。

两池差异：**752T 独有 11 个模型标识**——单机的 Qwen3.5-122B-A10B，以及本次随多机并入的 DeepSeek-V4-Pro-0813-w4a8、DeepSeek-R1-0528-w8a8、DeepSeek-V3.2-W8A8、GLM-5.1-w4a8、GLM-5.2-w4a8、GLM-5.2-w8a8、GLM-5.3-w8a8、Kimi-K2.6-eagle3、Kimi-K3-DSpark、Kimi-K3-W4A8；**560T 独有仍为 18 个模型标识**：GLM-4.7-Flash、deepseek_v3_2、MiniMax-M2.5 系（w8a8-QuaRot / eagle）、Qwen3-VL-8B-Instruct 与 Qwen3-VL-30B-A3B（Instruct/Thinking）、Qwen3-Next-80B（含 vllm-ascend W8A8 版）、Qwen3.5-9B/27B、Qwen3-32B/8B-W8A8、Qwen3-30B-A3B（2507 版 / vllm-ascend W8A8 版）、Eagle3-Qwen3-8B-zh / 32B-zh、aleoyang/Qwen3-32B-w8a8-MindIE（功能+精度场景为主）。注意 ZhipuAI/GLM-5.2、Qwen3-VL-8B-Thinking 两池均有，不属于 560T 独有。

### 4.3 三条流水线全部用例涉及的模型（不区分 runner）

口径：main PR NPU 45 + main nightly NPU 61（去重后 74 条）+ Ascend full-test 463 条，共 537 条用例，提取出 **59 个模型标识**。统计包含全部多机 matrix 用例，不因其调度 runner 为 `linux-amd64-cpu-4/8` 而排除；多机用例与单机用例按文件路径去重：

| 类别 | 模型 |
|---|---|
| DeepSeek 系（7） | Eco-Tech/DeepSeek-V4-Flash-0731-w8a8、deepseek-ai/DeepSeek-V4-Flash-0731、Eco-Tech/DeepSeek-V4-Pro-0813-w4a8、Howeee/DeepSeek-R1-0528-w8a8、vllm-ascend/DeepSeek-V2-Lite-W8A8、vllm-ascend/DeepSeek-V3.2-W8A8、deepseek_v3_2（目录名） |
| Kimi / MiniMax / MiMo / Moonlight 系（8） | Eco-Tech/Kimi-K2.6-w4a8、lightseekorg/kimi-k2.6-eagle3、RadixArk/Kimi-K3-DSpark、sgl-npu/Kimi-K3-W4A8、moonshotai/Moonlight-16B-A3B-Instruct、Eco-Tech/MiniMax-M2.5-w8a8-QuaRot、sgl-npu/MiniMax-M2.5-eagel-model-0318、iridiumine/MiMo-V2-Flash-W8A8 |
| GLM 系（9） | THUDM/GLM-4.5、ZhipuAI/GLM-4.7-Flash、ZhipuAI/GLM-5.2、Eco-Tech/GLM-5.1-w4a8、Eco-Tech/GLM-5.2-w4a8、Eco-Tech/GLM-5.2-w8a8、Eco-Tech/GLM-5.3-w8a8、yzgjhdxf/GLM-5-top64-pruned-gsm8k、aleoyang/Qwen3-32B-w8a8-MindIE |
| Qwen 文本系（21） | Qwen/Qwen2-0.5B-Instruct、Qwen/Qwen2.5-7B-Instruct、RedHatAI/Qwen2.5-0.5B-Instruct-quantized.w8a8、Qwen/Qwen3-0.6B、Qwen/Qwen3-8B-W8A8、Qwen/Qwen3-32B、Qwen/Qwen3-30B-A3B-Instruct-2507、Qwen/Qwen3-30B-A3B-w8a8、vllm-ascend/Qwen3-30B-A3B-W8A8、Qwen/Qwen3-Next-80B-A3B-Instruct、vllm-ascend/Qwen3-Next-80B-A3B-Instruct-W8A8、Qwen/Qwen3.5-0.8B、Qwen/Qwen3.5-9B、Qwen/Qwen3.5-27B、Qwen/Qwen3.5-35B-A3B、Qwen/Qwen3.5-122B-A10B、Eco-Tech/Qwen3.5-397B-A17B-w4a8-mtp、Qwen/Qwen3.6-27B、Eco-Tech/Qwen3.6-27B-w8a8、Qwen/Qwen3.6-35B-A3B、Qwen/Qwen3.6-35B-A3B-FP8 |
| Qwen VLM / 投机解码（7） | Qwen/Qwen3-VL-8B-Instruct、Qwen/Qwen3-VL-8B-Thinking、Qwen/Qwen3-VL-30B-A3B-Instruct、Qwen/Qwen3-VL-30B-A3B-Thinking、Qwen/Eagle3-Qwen3-8B-zh、Zjcxy-SmartAI/Eagle3-Qwen3-32B-zh、Qwen/Qwen3-a3B_eagle3 |
| 其他（7） | meta-llama/Llama-3.1-8B-Instruct、meta-llama/Llama-3.2-1B-Instruct、openai/gpt-oss-20b、nvidia/llama-3.1-nemoguard-8b-topic-control、pbevan11/llama-3.1-8b-ocr-correction、philschmid/code-llama-3-1-8b-text-to-sql-lora、工具对比类 1 条（模型由外部参数指定） |

其中，**多机调度涉及 12 个模型标识**，均已包含在上表 59 个模型标识中，不额外重复计数：

| 多机模型类别 | 模型 |
|---|---|
| DeepSeek 系（4） | Eco-Tech/DeepSeek-V4-Flash-0731-w8a8、Eco-Tech/DeepSeek-V4-Pro-0813-w4a8、Howeee/DeepSeek-R1-0528-w8a8、vllm-ascend/DeepSeek-V3.2-W8A8 |
| GLM 系（4） | Eco-Tech/GLM-5.1-w4a8、Eco-Tech/GLM-5.2-w4a8、Eco-Tech/GLM-5.2-w8a8、Eco-Tech/GLM-5.3-w8a8 |
| Kimi 系（4） | Eco-Tech/Kimi-K2.6-w4a8、lightseekorg/kimi-k2.6-eagle3、RadixArk/Kimi-K3-DSpark、sgl-npu/Kimi-K3-W4A8 |

分支差异（按模型标识集合严格划分）：**仅 main 分支涉及 5 个**——Eco-Tech/GLM-5.3-w8a8、Eco-Tech/DeepSeek-V4-Pro-0813-w4a8、ZhipuAI/GLM-5.2、Qwen/Qwen3.6-35B-A3B-FP8、deepseek-ai/DeepSeek-V4-Flash-0731；**两分支共有 12 个**——含 Kimi-K3-DSpark、Kimi-K3-W4A8、Qwen2.5-7B-Instruct、Moonlight-16B-A3B-Instruct、DeepSeek-V4-Flash-0731-w8a8、Qwen3.5-397B、Qwen3.6-27B（含 w8a8）、Qwen3.6-35B-A3B、Qwen3.5-0.8B、yzgjhdxf/GLM-5-top64-pruned-gsm8k 及工具对比类；**其余 42 个仅 Ascend 分支涉及**——GLM-5.1/5.2 系、Kimi-K2.6 及 eagle3、MiniMax-M2.5 系、Qwen3-VL 全系、Qwen3-Next-80B、GLM-4.5/4.7-Flash、Llama 系列、gpt-oss-20b 等。

---

## ⑤ 性能用例模型总表（三条流水线全量）+ Ascend full-test 42 条逐条明细

执行流水线判定：`base-c-test-perf-*` → main PR；`nightly-perf-*` → main nightly + Ascend full-test（嵌套 nightly）；`full-perf-*` → 仅 Ascend full-test；"多机POC" → 仅 Ascend full-test / main nightly。

### 5.0 全量性能用例模型汇总

三条流水线性能用例合计：main PR 4 条（全部包含于 main nightly 的 19 条中）+ main nightly 19 条 + Ascend full-test 42 条，去重后涉及 **16 个模型**：

| # | 模型 | 执行流水线 | 典型场景 |
|---|---|---|---|
| 1 | Eco-Tech/DeepSeek-V4-Flash-0731-w8a8 | main nightly（含多机）+ Ascend full-test | 8 卡 50ms 单机、16P 1P1D 128K 多机 |
| 2 | Eco-Tech/DeepSeek-V4-Pro-0813-w4a8 | main nightly（多机） | 16P 1P1D 128K prefix90/20ms |
| 3 | Eco-Tech/GLM-5.1-w4a8 | Ascend full-test（多机） | 1P1D/3P1D/16P 混部，20~50ms |
| 4 | Eco-Tech/GLM-5.2-w4a8 | Ascend full-test（多机） | 2P1D/3P1D/4P1D PD 分离 |
| 5 | Eco-Tech/GLM-5.2-w8a8 | Ascend full-test（多机） | 16P 混部 + GPQA 精度联动 |
| 6 | Eco-Tech/GLM-5.3-w8a8 | main nightly（多机） | 32P 1P1D 128K prefix90/20ms |
| 7 | Eco-Tech/Qwen3.5-397B-A17B-w4a8-mtp | 三条流水线（PR+nightly+full-test） | 8 卡 10 种输入长度/时延组合 |
| 8 | Eco-Tech/Qwen3.6-27B-w8a8 | 三条流水线 | 1P/2P 3.5K~128K 输入 |
| 9 | Howeee/DeepSeek-R1-0528-w8a8 | Ascend full-test（多机） | bucket 调度间隔与并发 |
| 10 | Qwen/Qwen3.5-122B-A10B | Ascend full-test | 4P 2K输入/32K输出长文本 |
| 11 | Qwen/Qwen3.5-35B-A3B | Ascend full-test | 4P 2K输入/32K输出 |
| 12 | Qwen/Qwen3.6-27B | 三条流水线 | 1P/2P、64K~128K、全分辨率多模态 |
| 13 | Qwen/Qwen3.6-35B-A3B | 三条流水线 | 1P/2P、64K~984K 超长上下文 |
| 14 | RadixArk/Kimi-K3-DSpark | main nightly（多机） | 32P 混部 |
| 15 | sgl-npu/Kimi-K3-W4A8 | main nightly（多机） | 32P 混部 prefill/decode 分离 |
| 16 | vllm-ascend/DeepSeek-V3.2-W8A8 | Ascend full-test（多机） | CP 开/关 TTFT 对比 |

> 注：vllm-ascend/DeepSeek-V3.2-W8A8 与 Howeee/DeepSeek-R1-0528-w8a8 分别用于 CP 对比与 bucket 调度工具类用例；GLM-5.2-w8a8 的 gpqa 用例在多机矩阵中标记为性能（混部压测 + 精度联动）。

### GLM 系列（11 条，均在多机 POC 矩阵，仅 Ascend full-test）

| # | 用例 | 模型 | 场景 |
|---|---|---|---|
| 1 | test_npu_glm5_1_w4a8_1p1d_32p_in128k_out1k_20ms | Eco-Tech/GLM-5.1-w4a8 | 1P1D/32并发/128K输入/20ms目标 |
| 2 | test_npu_glm5_1_w4a8_1p1d_32p_in64k_out1k_20ms | Eco-Tech/GLM-5.1-w4a8 | 1P1D/64K输入/20ms |
| 3 | test_npu_glm5_1_w4a8_1p1d_32p_in65k_out1k5_prefix90_25ms | Eco-Tech/GLM-5.1-w4a8 | 1P1D/65K/90%前缀/25ms |
| 4 | test_npu_glm5_1_w4a8_3p1d_32p_in16k_out1k_50ms | Eco-Tech/GLM-5.1-w4a8 | 3P1D PD分离/16K/50ms |
| 5 | test_npu_glm5_1_w4a8_16p_in3k5_out1k5_50ms | Eco-Tech/GLM-5.1-w4a8 | 16P 混部/50ms |
| 6 | test_npu_glm_5_2_w4a8_4p1d_48p_in128k_out1k_prefix90_50ms | Eco-Tech/GLM-5.2-w4a8 | 4P1D/48并发/128K/90%前缀/50ms |
| 7 | test_npu_glm_5_2_w4a8_4p1d_48p_in64k_out1k_prefix90_50ms | Eco-Tech/GLM-5.2-w4a8 | 4P1D/64K/50ms |
| 8 | test_npu_glm_5_2_w4a8_3p1d_32p_in16k_out1k_50ms | Eco-Tech/GLM-5.2-w4a8 | 3P1D/16K/50ms |
| 9 | test_npu_glm_5_2_w4a8_2p1d_32p_in64k_out1k_prefix90_20ms | Eco-Tech/GLM-5.2-w4a8 | 2P1D/64K/20ms |
| 10 | test_npu_glm_5_2_w4a8_2p1d_32p_in128k_out1k_prefix90_20ms | Eco-Tech/GLM-5.2-w4a8 | 2P1D/128K/20ms |
| 11 | test_npu_glm_5_2_w8a8_16p_gpqa | Eco-Tech/GLM-5.2-w8a8 | 16P 混部+GPQA 精度联动 |

### Qwen3.5 / Qwen3.6 系列（20 条）

| # | 用例 | 模型 | 执行位置 |
|---|---|---|---|
| 12 | test_npu_qwen3_5_122b_4p_in2k_out32k | Qwen/Qwen3.5-122B-A10B | full-perf-8（仅 Ascend full-test） |
| 13 | test_npu_qwen3_5_35b_a3b_4p_in2k_out32k | Qwen/Qwen3.5-35B-A3B | full-perf-8（仅 Ascend full-test） |
| 14-23 | test_npu_qwen3_5_397b_w4a8_8p_*（10 条：in128k/in16k/in64k × out1k（20ms/50ms/prefix90）+ in3k5_out1k5（20ms/50ms）） | Eco-Tech/Qwen3.5-397B-A17B-w4a8-mtp | 9 条仅在 full-perf-16（仅 Ascend full-test）；in3k5_out1k5_50ms 注册在 base-c-perf-16 + nightly-perf-16（**不在** full-perf-16）→ **三条流水线都跑** |
| 24 | test_npu_qwen3_6_27b_1p_in64k_out1k_prefix90_50ms | Qwen/Qwen3.6-27B | full-perf-2（仅 Ascend full-test） |
| 25 | test_npu_qwen3_6_27b_1p_in1024x1024_30_out1024_50ms | Qwen/Qwen3.6-27B | base-c-perf-2 + nightly-perf-2 → **三条流水线都跑** |
| 26 | test_npu_qwen3_6_27b_1p_in1080p_30_out256_50ms | Qwen/Qwen3.6-27B | nightly-perf-2 → full-test + main nightly |
| 27 | test_npu_qwen3_6_27b_2p_in64k_out1k_prefix90_50ms | Qwen/Qwen3.6-27B | nightly-perf-2 → full-test + main nightly |
| 28 | test_npu_qwen3_6_27b_w8a8_1p_in3k5_out1k5_50ms | Eco-Tech/Qwen3.6-27B-w8a8 | nightly-perf-2 → full-test + main nightly |
| 29 | test_npu_qwen3_6_27b_w8a8_1p_in64k_out1k_50ms | Eco-Tech/Qwen3.6-27B-w8a8 | base-c-perf-2 + nightly-perf-2 → **三条流水线都跑** |
| 30 | test_npu_qwen3_6_27b_w8a8_2p_in16k_out1k_50ms | Eco-Tech/Qwen3.6-27B-w8a8 | nightly-perf-4 → full-test + main nightly |
| 31 | test_npu_qwen3_6_27b_w8a8_2p_in128k_out1k_50ms | Eco-Tech/Qwen3.6-27B-w8a8 | nightly-perf-4 → full-test + main nightly |
| 32 | test_npu_qwen3_6_35b_a3b_1p_in64k_out1k_prefix90_50ms | Qwen/Qwen3.6-35B-A3B | base-c-perf-2 + nightly-perf-2 → **三条流水线都跑** |
| 33 | test_npu_qwen3_6_35b_a3b_1p_in64k_out1k_50ms | Qwen/Qwen3.6-35B-A3B | nightly-perf-2 → full-test + main nightly |
| 34 | test_npu_qwen3_6_35b_a3b_1p_in128k_out1k_50ms | Qwen/Qwen3.6-35B-A3B | nightly-perf-2 → full-test + main nightly |
| 35 | test_npu_qwen3_6_35b_a3b_1p_in128k_out1k_prefix90_50ms | Qwen/Qwen3.6-35B-A3B | nightly-perf-2 → full-test + main nightly |
| 36 | test_npu_qwen3_6_35b_a3b_1p_in3k5_out1k5_50ms | Qwen/Qwen3.6-35B-A3B | nightly-perf-2 → full-test + main nightly |
| 37 | test_npu_qwen3_6_35b_a3b_1p_in1024x1024_30_out1024_50ms | Qwen/Qwen3.6-35B-A3B | full-perf-2（仅 Ascend full-test） |
| 38 | test_npu_qwen3_6_35b_a3b_1p_in1080p_30_out256_50ms | Qwen/Qwen3.6-35B-A3B | full-perf-2（仅 Ascend full-test） |
| 39 | test_npu_qwen3_6_35b_a3b_2p_in984k_out1k | Qwen/Qwen3.6-35B-A3B | full-perf-4（仅 Ascend full-test，近 1M 超长上下文） |

### DeepSeek / 工具类（3 条）

| # | 用例 | 模型 | 执行位置 |
|---|---|---|---|
| 40 | test_npu_deepseek_v4_flash_w8a8_8p_in8k_out1k_50ms | Eco-Tech/DeepSeek-V4-Flash-0731-w8a8 | nightly-perf-16 → full-test + main nightly（main 侧另挂 nightly-perf-16-npu-a3-cann910 CANN9.10 专用套件） |
| 41 | test_npu_cp_vs_nocp_ttft | vllm-ascend/DeepSeek-V3.2-W8A8 | 多机POC（仅 Ascend full-test），CP 开/关对比 TTFT |
| 42 | test_npu_bucket_adjust_interval_secs_concurrency | Howeee/DeepSeek-R1-0528-w8a8 | 多机POC（仅 Ascend full-test），bucket 调度间隔与并发 |

42 条按执行位置汇总：**仅 Ascend full-test 28 条**（GLM 多机 11、Qwen3.5-397B 9、full-perf 专有单机 6（122B/35B-A3B 长输出 2、27B in64k 1、35B-A3B 全分辨率 2、35B-A3B 984K 超长上下文 1）、DeepSeek 多机工具类 2）、**Ascend full-test + main nightly 10 条**（nightly-perf-2 常规 7 + nightly-perf-4 2 + DeepSeek-V4-Flash 16 卡 1，其中 main 侧 CANN9.10 专用套件 1 条）、**三条流水线都执行 4 条**（Qwen3.5-397B in3k5_out1k5、Qwen3.6-27B-w8a8 in64k、Qwen3.6-35B in64k_prefix90、Qwen3.6-27B 全分辨率多模态）。

---

## 说明与局限

1. **用例计数**为 test_*.py 文件粒度；同一文件可注册到多个 suite（PR 与 nightly 复用），流水线口径已去重，suite 表内为该 suite 实际执行文件数。
2. **分类**：按 suite 名（`-acc-` → 精度，`-perf-` → 性能，其余 → 功能）；多机显式用例按 workflow 中声明的 test_type 归类。
3. **模型提取**为静态分析（文件内字面量 + `python/sglang/test/**` 常量解析 + NPU 模型目录名），动态拼接的模型名无法还原。
4. main 仓库 PR 流水线中另有 2 个 multimodal-gen diffusion job（linux-aarch64-a3-800t-2/4，pytest 方式跑指定目录），非 suite 注册口径，未计入用例数。
5. main 分支 nightly 与 Ascend 分支的 nightly-* suite 内容有差异（如 main 有 `nightly-acc-4-npu-a5`、`glm5_3`/`deepseek_v4_pro` 多机用例；Ascend 分支有 `nightly-perf-8-npu-a3`、GLM-5.1/5.2 多机用例），按各自分支实际注册统计。
