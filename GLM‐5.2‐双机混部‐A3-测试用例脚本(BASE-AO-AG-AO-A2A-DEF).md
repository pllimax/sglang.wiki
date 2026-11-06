# GLM‑5.2‑双机混部‑A3-测试用例脚本(BASE/AO-AG/AO-A2A/DEF)

> **2026-11-06 更新**：被测模型切换为 **GLM-5.3-w8a8**（`Eco-Tech/GLM-5.3-w8a8`），服务运行日志统一重定向到脚本所在目录；拉起参数已做冲突复查（dp/tp、cuda-graph bs、dispatch token 上限均无冲突）。
> 切换模型时**必须删除** `--speculative-draft-model-quantization unquant`：GLM-5.3-w8a8 checkpoint 的 MTP 层为 W8A8_DYNAMIC 量化权重（带 `weight_scale`/`weight_offset`），显式指定 `unquant` 会导致 draft 按无量化构建，加载时 `KeyError: ...shared_experts.gate_up_proj.weight_offset` 崩溃。删除后 draft 默认继承 `--quantization modelslim`。

基于《GLM‑5.2‑双机混部‑A3-使用benchserving压测，触发L1-cache驱逐到L2》的服务拉起脚本，衍生出四个测试场景的拉起脚本与精度/性能测试命令。

> 对 wiki 原脚本的修复：
> 1. `--node-rank "${NODE_RANK}"` 后缺续行符 `\`，会导致命令提前截断；
> 2. node-rank 探测中 `export HCCL_SOCKET_IFNAME="${HCCL_IFS[$i]}"` 用未定义数组覆盖自动探测结果，已移除。

## 场景说明

| 场景 | 执行组 | MoE 后端参数 | 用途 |
|---|---|---|---|
| base | BASE-01 | `--moe-a2a-backend deepep --deepep-mode auto` | 性能/精度统一基线（TTFT、Decode 通信） |
| ag | AO-AG-01 | `--moe-a2a-backend ascend_ops --moe-ascend-ops-config '{"prefill":"allgather"}'` | 需求1 Prefill AllGather（部分配置，decode 默认 low_latency） |
| a2a | AO-A2A-01 | `--moe-a2a-backend ascend_ops`（全默认：prefill=alltoallv, decode=low_latency） | 需求2/3 AllToAllV + CANN D&C |
| def | DEF-01 | 不配置 MoE 后端参数（resolved backend=none） | 需求4 默认 None 链路回归 |

验收标准：
- 精度：GPQA ≥ 0.912；
- 需求1/2：L2 负载（in=4096, conc=16）三轮 Mean TTFT 降幅中位数 ≥ 5%（相对 base）；
- 需求3：D1 负载 Decode EP 通信耗时降幅 ≥ 5%（base vs a2a）。

---

## 一、服务拉起脚本

保存为 `launch_glm53_mix.sh`，两台节点均执行同一命令，node-rank 自动探测。

```bash
#!/bin/bash
# GLM-5.3-w8a8 双机混部服务拉起脚本
# 用法: ./launch_glm53_mix.sh base|ag|a2a|def
set -e
set -o pipefail

SCENARIO="${1:?usage: $0 base|ag|a2a|def}"
# 运行日志重定向到脚本所在目录
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
LOG_FILE="${SCRIPT_DIR}/server_${SCENARIO}.log"
SERVER_PORT=6677
MODEL_PATH="${MODEL_PATH:-/root/.cache/modelscope/hub/models/Eco-Tech/GLM-5.3-w8a8}"
NODE_IPS=(
  "192.168.0.1"
  "192.168.0.2"
)
NNODES=${#NODE_IPS[@]}
MASTER_ADDR="${NODE_IPS[0]}"
MASTER_PORT="5567"
DIST_INIT_ADDR="${MASTER_ADDR}:${MASTER_PORT}"

detect_nic() {
    local nic
    nic=$(awk '
        function is_virtual(name) {
            return name ~ /^(lo|docker|tunl|cali|veth|br-|virbr|kube-|flannel|weave|cilium)/
        }
        NR > 2 {
            split($1, a, ":"); ifname = a[1]
            if (!is_virtual(ifname)) traffic[ifname] = $2 + $10
        }
        END {
            best = ""; bestv = -1
            for (i in traffic) if (traffic[i] > bestv) { best = i; bestv = traffic[i] }
            if (best != "") print best
        }' /proc/net/dev 2>/dev/null || true)
    echo "${nic:-lo}"
}
NIC_NAME="${NIC_NAME:-$(detect_nic)}"

# ========================= 环境变量（各场景保持一致） =========================
export PYTORCH_NPU_ALLOC_CONF="expandable_segments:True"
export STREAMS_PER_DEVICE="32"
export SGLANG_SET_CPU_AFFINITY="1"
export SGLANG_ENABLE_SPEC_V2="1"
export SGLANG_ENABLE_OVERLAP_PLAN_STREAM="1"
export DEEPEP_HCCL_BUFFSIZE="2500"
export DEEPEP_NORMAL_COMBINE_ENABLE_LONG_SEQ="1"
export DEEPEP_NORMAL_LONG_SEQ_PER_ROUND_TOKENS="1024"
export DEEPEP_NORMAL_LONG_SEQ_ROUND="72"
export SGLANG_DEEPEP_NUM_MAX_DISPATCH_TOKENS_PER_RANK="32"
export DEEPEP_HYBRID_DEPLOYMENT="1"
export DEEP_NORMAL_MODE_USE_INT8_QUANT="1"
export HCCL_SOCKET_IFNAME="${NIC_NAME}"
export GLOO_SOCKET_IFNAME="${NIC_NAME}"

# ========================= 场景对应的 MoE 后端参数 =========================
case "${SCENARIO}" in
  base)  # BASE-01: DeepEP auto，性能/精度基线
    MOE_ARGS="--moe-a2a-backend deepep --deepep-mode auto" ;;
  ag)    # AO-AG-01: AllGather，部分配置（decode 走默认 low_latency）
    MOE_ARGS="--moe-a2a-backend ascend_ops --moe-ascend-ops-config '{\"prefill\":\"allgather\"}'" ;;
  a2a)   # AO-A2A-01: AscendOps 全默认（prefill=alltoallv, decode=low_latency）
    MOE_ARGS="--moe-a2a-backend ascend_ops" ;;
  def)   # DEF-01: 默认 None 链路（需求 4）
    MOE_ARGS="" ;;
  *) echo "unknown scenario: ${SCENARIO}"; exit 1 ;;
esac

# ===== Auto-detect node rank by matching local IPs =====
LOCAL_HOST1=$(hostname -I | awk '{print $1}')
LOCAL_HOST2=$(hostname -I | awk '{print $2}')

NODE_RANK=""
for i in "${!NODE_IPS[@]}"; do
  if [[ "$LOCAL_HOST1" == "${NODE_IPS[$i]}" || "$LOCAL_HOST2" == "${NODE_IPS[$i]}" ]]; then
    NODE_RANK="$i"
    SERVER_HOST="${NODE_IPS[$i]}"
    break
  fi
done

if [[ -z "${NODE_RANK}" ]]; then
  echo "ERROR: local IPs [${LOCAL_HOST1} ${LOCAL_HOST2}] not found in NODE_IPS=[${NODE_IPS[*]}]"
  exit 1
fi

echo "========================================"
echo "scenario        : ${SCENARIO}"
echo "moe args        : ${MOE_ARGS}"
echo "node-rank       : ${NODE_RANK}"
echo "dist-init-addr  : ${DIST_INIT_ADDR}"
echo "HCCL/GLOO NIC   : ${NIC_NAME}"
echo "log file        : ${LOG_FILE}"
echo "========================================"

# ========================= 启动 sglang 服务（日志 tee 到脚本所在目录） =========================
eval python3 -m sglang.launch_server \
    --trust-remote-code \
    --model "${MODEL_PATH}" \
    --host "${SERVER_HOST}" \
    --port "${SERVER_PORT}" \
    --attention-backend ascend \
    --device npu \
    --tp-size 32 \
    --nnodes 2 \
    --node-rank "${NODE_RANK}" \
    --dp-size 8 \
    --enable-dp-attention \
    --chunked-prefill-size 65536 \
    --max-prefill-tokens 280000 \
    --mem-fraction-static 0.76 \
    --context-length 135000 \
    --served-model-name glm-5.3-w8a8 \
    --cuda-graph-max-bs-decode 4 \
    --max-running-requests 32 \
    --quantization modelslim \
    ${MOE_ARGS} \
    --disable-shared-experts-fusion \
    --load-balance-method round_robin \
    --reasoning-parser glm45 \
    --tool-call-parser glm47 \
    --enable-metrics \
    --speculative-algorithm NEXTN \
    --speculative-num-steps 3 \
    --speculative-eagle-topk 1 \
    --speculative-num-draft-tokens 4 \
    --dist-init-addr "${DIST_INIT_ADDR}" \
    --enable-hierarchical-cache \
    --hicache-io-backend kernel_ascend \
    --enable-cache-report \
    --hicache-ratio 2 \
    --hicache-write-policy write_through \
    2>&1 | tee "${LOG_FILE}"
```

启动方式：

```bash
chmod +x launch_glm53_mix.sh
# 节点1、节点2 均执行（同一场景参数）：
./launch_glm53_mix.sh base   # 或 ag / a2a / def
```

> 注：服务日志通过 `tee` 同时输出到终端和 `${SCRIPT_DIR}/server_${SCENARIO}.log`（四个场景各一份，互不覆盖）；`set -o pipefail` 保证服务异常退出时脚本退出码非 0。`ag`/`a2a` 场景下 `DEEPEP_*` 环境变量不生效（仅 DeepEP 使用），保留以保证四组公共环境一致；`--hicache-*` 为 A3 场景公共配置，四组不变。

---

## 二、启动后 resolved 配置检查（每组必做）

服务 ready 后检查日志（脚本所在目录下 `server_${SCENARIO}.log`），确认实际命中的后端与配置：

```bash
# BASE-01: 确认 deepep + auto（Prefill normal / Decode low_latency）
grep -E "moe_a2a_backend|deepep_mode" server_base.log

# AO-AG-01: 确认 prefill=allgather, decode=low_latency, ll_dispatch_alg=fullmesh_v1, ll_combine_alg=""
grep "ascend_ops MoE backend enabled" server_ag.log

# AO-A2A-01: 同上，且确认 prefill=alltoallv（全默认）
grep "ascend_ops MoE backend enabled" server_a2a.log

# DEF-01: 确认 moe_a2a_backend=none，未出现 ascend_ops/deepep dispatcher
grep -E "moe_a2a_backend" server_def.log
```

---

## 三、精度测试命令（GPQA，阈值 ≥0.912）

基于 evalscope，与服务同节点执行：

```bash
unset http_proxy https_proxy HTTP_PROXY HTTPS_PROXY

SCENARIO=${SCENARIO:-base}

evalscope eval \
  --model glm-5.3-w8a8 \
  --api-url http://127.0.0.1:6677/v1/chat/completions \
  --eval-type openai_api \
  --datasets gpqa_diamond \
  --eval-batch-size 32 \
  --limit 198 \
  --stream \
  --generation-config '{"max_tokens":131072,"temperature":1.0,"top_p":0.95}' \
  --work-dir ./evalscope_result_gpqa_${SCENARIO}
```

判定：读取 `./evalscope_result_gpqa_${SCENARIO}` 结果 JSON 中的分数，**≥0.912 通过**。

---

## 四、性能测试命令

### 4.1 GSP 压测（A3 场景：触发 L1→L2 HiCache 驱逐/回取）

保存为 `bench_gsp.sh`：

```bash
#!/bin/bash
# GSP 压测：验证 L1(GPU HBM) -> L2(Host DRAM, HiCache) 驱逐/回取
unset http_proxy https_proxy HTTP_PROXY HTTPS_PROXY

MODEL_PATH="${MODEL_PATH:-/root/.cache/modelscope/hub/models/Eco-Tech/GLM-5.3-w8a8}"
RUNS="${RUNS:-3}"
SCENARIO="${SCENARIO:-base}"

GSP_ORDERED=""
python3 -m sglang.benchmark.serving --help 2>&1 | grep -q -- "--gsp-ordered" && GSP_ORDERED="--gsp-ordered"

for i in $(seq 1 "$RUNS"); do
  echo "================= ${SCENARIO} RUN $i/$RUNS ================="
  python3 -m sglang.benchmark.serving \
    --host 127.0.0.1 \
    --port 6677 \
    --backend sglang \
    --dataset-name generated-shared-prefix \
    --gsp-num-groups 6 \
    --gsp-prompts-per-group 16 \
    --gsp-system-prompt-len 16384 \
    --gsp-question-len 1024 \
    --gsp-output-len 256 \
    --max-concurrency 8 \
    --random-range-ratio 1 \
    --seed 100 \
    $GSP_ORDERED \
    --model $MODEL_PATH \
    --tokenizer $MODEL_PATH \
    --warmup-requests 8 \
    --cache-report \
    --output-file ./result_${SCENARIO}_gsp_run${i}.json
done
```

结合 `--cache-report` 输出，可同时验证 HiCache 驱逐/回取行为（cache report 中 L2 hit/evict 计数）。

### 4.2 TTFT 对比负载（需求 1、2 验收）

保存为 `bench_ttft.sh`：

```#!/bin/bash
# 用法: ./bench_ttft.sh <scenario> <load>   load ∈ L1|L2|L3|D1
set -euo pipefail
unset http_proxy https_proxy HTTP_PROXY HTTPS_PROXY

# 压测端不访问外网：避免 bench 内部任何 HF 数据集探测触发 DNS 重试
export HF_HUB_OFFLINE=1
export HF_DATASETS_OFFLINE=1

SCENARIO="${1:?scenario}"
LOAD="${2:?L1|L2|L3|D1}"
MODEL_PATH="${MODEL_PATH:-/home/weights/GLM-5.3-w8a8}"
SERVER_HOST="${SERVER_HOST:-61.47.19.70}"
PORT="${PORT:-6677}"
RUNS="${RUNS:-3}"
WARMUP="${WARMUP:-0}"

# 若 bench 确实必须用 sharegpt，把预下载的本地文件路径填进来
SHAREGPT_FILE="${SHAREGPT_FILE:-/home/l30056268/data/ShareGPT_V3_unfiltered_cleaned_split.json}"

case "$LOAD" in
  L1) INPUT_LEN=4096; CONC=1;  PROMPTS=64  ;;
  L2) INPUT_LEN=4096; CONC=16; PROMPTS=256 ;;
  L3) INPUT_LEN=8192; CONC=32; PROMPTS=256 ;;
  D1) INPUT_LEN=128;  CONC=16; PROMPTS=256 ;;
  *) echo "unknown load: $LOAD"; exit 1 ;;
esac

DATASET_NAME="${DATASET_NAME:-random}"
DATASET_ARGS=(--dataset-name "$DATASET_NAME")
if [[ "$DATASET_NAME" == "random" ]]; then
  DATASET_ARGS+=(--random-range-ratio 0)
fi

# bench 内部会无条件拉 ShareGPT，用本地路径短路掉这个下载
if [[ -n "$SHAREGPT_FILE" ]]; then
  if [[ ! -f "$SHAREGPT_FILE" ]]; then
    echo "ERROR: SHAREGPT_FILE not found: $SHAREGPT_FILE"
    exit 1
  fi
  DATASET_ARGS+=(--dataset-path "$SHAREGPT_FILE")
fi

# sharegpt 模式下固定输出长度为 128 token（与 4.2.1 bench_l2_once.sh 口径一致）
if [[ "$DATASET_NAME" == "sharegpt" ]]; then
  DATASET_ARGS+=(--sharegpt-output-len 128)
fi

# 先确认服务真的可用，避免 ready 检查的假阳性
if ! curl -sf --max-time 10 "http://${SERVER_HOST}:${PORT}/v1/models" >/dev/null; then
  echo "ERROR: ${SERVER_HOST}:${PORT}/v1/models 不可用"
  exit 1
fi

for i in $(seq 1 "$RUNS"); do
  echo "=========== ${SCENARIO}-${LOAD} RUN ${i}/${RUNS} ==========="
  python3 -m sglang.benchmark.serving \
    --host "${SERVER_HOST}" \
    --port "${PORT}" \
    --backend sglang \
    --model "${MODEL_PATH}" \
    --served-model-name glm-5.3-w8a8 \
    "${DATASET_ARGS[@]}" \
    --random-input-len "${INPUT_LEN}" \
    --random-output-len 128 \
    --num-prompts "${PROMPTS}" \
    --max-concurrency "${CONC}" \
    --request-rate inf \
    --seed 42 \
    --warmup-requests "${WARMUP}" \
    --output-file "./result_${SCENARIO}_${LOAD}_run${i}.json"
done
```

执行顺序（每个场景）：

```bash
# 1) 启动服务 → GPQA 精度 → 清缓存
# 2) TTFT 负载
./bench_ttft.sh base L1 ; ./bench_ttft.sh base L2 ; ./bench_ttft.sh base L3
# 3) D1（BASE-01 和 AO-A2A-01 必做，用于 Decode 通信对比；AO-AG-01 可跳过）
./bench_ttft.sh base D1
```

TTFT 收益计算（需求 1、2 主验收，L2 为准，取 3 轮中位数）：

```
TTFT_Gain = (Mean_TTFT_base − Mean_TTFT_scenario) / Mean_TTFT_base × 100%  ≥ 5%
```

> **离线 ShareGPT_V3 用法**（本地环境无外网，推荐）：

```bash
export DATASET_NAME=sharegpt                       # 切换到离线 ShareGPT 数据集
export SHAREGPT_FILE=/home/l30056268/data/ShareGPT_V3_unfiltered_cleaned_split.json
./bench_ttft.sh base L2
```

说明：`sharegpt` 模式下 `--random-input-len/--random-output-len` 不生效，输入长度按 ShareGPT 自然分布采样；脚本已自动追加 `--sharegpt-output-len 128` 固定输出长度（与 4.2.1 `bench_l2_once.sh` 判定口径一致）。`HF_HUB_OFFLINE=1/HF_DATASETS_OFFLINE=1` 已在脚本中内置；`DATASET_NAME=random`（默认）保持原有随机定长负载用法不变。

### 4.2.1 手动切服务 + 一键 L2 压测与判定（`bench_l2_once.sh`）

> **2026-11-06 更新**（替代原 run_ttft_42.sh 自动轮次脚本）：服务启停由使用者手动控制，脚本只负责"等 ready → 连续 3 轮 L2 压测 → 场景内汇总"，`summary` 子命令做跨场景判定。基于离线 ShareGPT_V3（`SHAREGPT_PATH` 可覆盖），`HF_HUB_OFFLINE/HF_DATASETS_OFFLINE` 已内置。各场景 GPQA 须先通过，脚本不做精度门禁。

用法（各场景切换服务后执行；`BENCH_HOST` 指向服务所在 IP，默认 127.0.0.1）：

```bash
chmod +x bench_l2_once.sh
./bench_l2_once.sh base      # base 服务下: 连续 3 轮 L2 + 每轮/汇总 TTFT
./bench_l2_once.sh ag        # 切到 ag 服务后执行
./bench_l2_once.sh a2a       # 切到 a2a 服务后执行
./bench_l2_once.sh summary   # 三场景完成后: 中位数对比 base 降幅, ≥5% 判 PASS/FAIL
RUNS=2 ./bench_l2_once.sh base                          # 覆盖连续轮数
BENCH_HOST=61.47.19.70 ./bench_l2_once.sh base           # 压测端与服务不同机
SHAREGPT_PATH=/path/to/x.json ./bench_l2_once.sh base    # 覆盖数据集路径
```

输出示例：

```
  >>> base L2 RUN 1: Mean TTFT = 1234.5 ms
  >>> base L2 RUN 2: Mean TTFT = 1220.3 ms
  >>> base L2 RUN 3: Mean TTFT = 1241.8 ms
  >>> base 汇总: 有效 3/3 轮 | Mean TTFT 平均 = 1232.2 ms | 中位数 = 1234.5 ms | 各轮 = ['1234.5', '1220.3', '1241.8']
```

脚本内容，保存为 `bench_l2_once.sh`：

```bash
#!/bin/bash
#!/bin/bash
# ============================================================================
# L2 单负载压测 + TTFT 汇总判定（手动服务管理版，离线 ShareGPT_V3 数据集）
#
# 服务由使用者手动拉起/重启，本脚本只负责:
#   1. 等待服务 ready -> 连续跑 RUNS(默认 3)轮 L2 负载(conc=16, prompts=256)
#      数据集为本地离线 ShareGPT_V3, 输出固定 128 token
#      并即时输出该场景每轮 Mean TTFT 及平均值/中位数
#   2. summary 子命令: 按场景汇总相对 base 的降幅并 PASS/FAIL 判定
#
# 用法:
#   ./bench_l2_once.sh base       # 当前服务为 base 场景, 连续 3 轮 L2 + 平均 TTFT
#   ./bench_l2_once.sh ag         # 切到 ag 服务后连续 3 轮
#   ./bench_l2_once.sh a2a        # 切到 a2a 服务后连续 3 轮
#   ./bench_l2_once.sh summary    # 汇总所有场景, 相对 base 降幅 + PASS/FAIL 判定
#
# 可选环境变量:
#   SHAREGPT_PATH  离线数据集路径(默认见下, 必须为合法 ShareGPT json)
#   BENCH_HOST     服务地址(默认 127.0.0.1, 压测端与服务不同机时填服务 IP)
#   RUNS=3(连续轮次), THRESHOLD=5.0(判定阈值%), PORT=6677
# ============================================================================
set -uo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
MODEL_PATH="${MODEL_PATH:-/home/weights/GLM-5.3-w8a8}"
BENCH_HOST="${BENCH_HOST:-127.0.0.1}"
PORT="${PORT:-6677}"
THRESHOLD="${THRESHOLD:-5.0}"
RESULT_DIR="${SCRIPT_DIR}/l2_results"
READY_TIMEOUT="${READY_TIMEOUT:-3600}"

mkdir -p "${RESULT_DIR}"
log() { echo "[$(date '+%F %T')] $*"; }

# ---------------- summary: 汇总判定 ----------------
do_summary() {
    python3 - "${RESULT_DIR}" "${THRESHOLD}" <<'PYEOF'
import json, os, statistics, sys

res_dir, threshold = sys.argv[1], float(sys.argv[2])
scenarios = ["base", "ag", "a2a"]

def find_ttft(path):
    def walk(o):
        if isinstance(o, dict):
            for k in ("mean_ttft_ms", "mean_ttft"):
                v = o.get(k)
                if isinstance(v, (int, float)):
                    return float(v)
            for v in o.values():
                r = walk(v)
                if r is not None:
                    return r
        elif isinstance(o, list):
            for v in o:
                r = walk(v)
                if r is not None:
                    return r
        return None
    with open(path) as f:
        return walk(json.load(f))

data = {}
for s in scenarios:
    vals = []
    files = sorted(f for f in os.listdir(res_dir) if f.startswith(f"result_L2_{s}_r") and f.endswith(".json"))
    for fn in files:
        try:
            v = find_ttft(os.path.join(res_dir, fn))
            if v is not None:
                vals.append(v)
        except Exception as e:
            print(f"WARNING: 解析 {fn} 失败: {e}")
    data[s] = (vals, files)

print(f"\n{'scenario':<10}{'runs':<6}{'median_ms':<12}{'gain_vs_base':<14}{'verdict'}")
print("-" * 55)
all_pass = True
base_vals = data["base"][0]
if not base_vals:
    print(f"{'base':<10}{0:<6}{'N/A':<12}{'-':<14}MISSING - base 数据缺失")
    all_pass = False
else:
    base_med = statistics.median(base_vals)
    for s in scenarios:
        vals, files = data[s]
        if not vals:
            print(f"{s:<10}{0:<6}{'N/A':<12}{'-':<14}MISSING")
            if s != "base":
                all_pass = False
            continue
        med = statistics.median(vals)
        if s == "base":
            print(f"{s:<10}{len(vals):<6}{med:<12.1f}{'(baseline)':<14}-")
        else:
            gain = (base_med - med) / base_med * 100
            verdict = "PASS" if gain >= threshold else "FAIL"
            if gain < threshold:
                all_pass = False
            print(f"{s:<10}{len(vals):<6}{med:<12.1f}{gain:<+13.2f}%{verdict}")

print("-" * 55)
for s in scenarios:
    n = len(data[s][0])
    if 0 < n < 3:
        print(f"WARNING: {s} 仅 {n} 轮(建议 >=3), 中位数基于现有轮数")

print(f"\n判定(L2, 阈值 >= {threshold}%): {'ALL PASS' if all_pass else 'FAIL'}")
sys.exit(0 if all_pass else 1)
PYEOF
}

# ---------------- run: 等待 ready 并跑一轮 L2 ----------------
SCENARIO="${1:-}"
if [ -z "${SCENARIO}" ]; then
    echo "usage: $0 base|ag|a2a|summary"
    exit 1
fi
if [ "${SCENARIO}" = "summary" ]; then
    do_summary
    exit $?
fi
case "${SCENARIO}" in
    base|ag|a2a) ;;
    *) echo "unknown scenario: ${SCENARIO}"; exit 1 ;;
esac

unset http_proxy https_proxy HTTP_PROXY HTTPS_PROXY
# 压测端不访问外网：避免 bench 内部任何 HF 数据集探测触发 DNS 重试
export HF_HUB_OFFLINE=1
export HF_DATASETS_OFFLINE=1
RUNS="${RUNS:-3}"
SHAREGPT_PATH="${SHAREGPT_PATH:-/home/l30056268/data/ShareGPT_V3_unfiltered_cleaned_split.json}"

# 校验离线数据集存在且为合法 JSON
if ! python3 -c "import json,sys; json.load(open(sys.argv[1]))" "${SHAREGPT_PATH}" 2>/dev/null; then
    log "ERROR: 离线 ShareGPT 数据集不存在或非法 JSON: ${SHAREGPT_PATH}"
    log "请通过 SHAREGPT_PATH=<路径> 指定本地文件"
    exit 1
fi
log "数据集: ${SHAREGPT_PATH}"

# 等待服务 ready
log "等待服务 ready (port=${PORT}, 超时 ${READY_TIMEOUT}s)..."
t=0
while ! curl -sf "http://127.0.0.1:${PORT}/health" >/dev/null 2>&1; do
    if [ "${t}" -ge "${READY_TIMEOUT}" ]; then
        log "ERROR: 服务 ${READY_TIMEOUT}s 未 ready, 请确认服务已拉起"
        exit 1
    fi
    sleep 10
    t=$((t + 10))
done
log "服务 ready, 稳定 30s 后开始压测"
sleep 30

# 轮次编号基于已有结果自动递增
r=1
while [ -f "${RESULT_DIR}/result_L2_${SCENARIO}_r${r}.json" ]; do
    r=$((r + 1))
done

run_one() {  # $1=round
    local out="${RESULT_DIR}/result_L2_${SCENARIO}_r$1.json"
    log "=== ${SCENARIO} L2 RUN $1: 压测开始 ==="
    python3 -m sglang.benchmark.serving \
        --host "${BENCH_HOST}" \
        --port "${PORT}" \
        --backend sglang \
        --model "${MODEL_PATH}" \
        --served-model-name glm-5.3-w8a8 \
        --dataset-name sharegpt \
        --dataset-path "${SHAREGPT_PATH}" \
        --sharegpt-output-len 128 \
        --num-prompts 256 \
        --max-concurrency 16 \
        --request-rate inf \
        --seed 42 \
        --warmup-requests 8 \
        --output-file "${out}" \
        > "${RESULT_DIR}/bench_L2_${SCENARIO}_r$1.log" 2>&1
    if [ $? -eq 0 ] && [ -f "${out}" ]; then
        log "=== ${SCENARIO} L2 RUN $1: 完成 -> $(basename "${out}") ==="
        return 0
    fi
    log "=== ${SCENARIO} L2 RUN $1: 压测失败, 见 bench_L2_${SCENARIO}_r$1.log ==="
    rm -f "${out}"
    return 1
}

# 连续 RUNS 轮, 收集每轮 Mean TTFT
OK_RUNS=0
FAIL_CASES=0
TTFTS=""
for i in $(seq 1 "${RUNS}"); do
    if run_one "${r}"; then
        OK_RUNS=$((OK_RUNS + 1))
        v=$(python3 - "${RESULT_DIR}/result_L2_${SCENARIO}_r${r}.json" <<'PYEOF'
import json, sys
def walk(o):
    if isinstance(o, dict):
        for k in ("mean_ttft_ms", "mean_ttft"):
            v = o.get(k)
            if isinstance(v, (int, float)):
                return float(v)
        for x in o.values():
            r = walk(x)
            if r is not None:
                return r
    elif isinstance(o, list):
        for x in o:
            r = walk(x)
            if r is not None:
                return r
    return None
print(walk(json.load(open(sys.argv[1]))))
PYEOF
)
        echo "  >>> ${SCENARIO} L2 RUN ${r}: Mean TTFT = ${v} ms"
        TTFTS="${TTFTS} ${v}"
        r=$((r + 1))
    else
        FAIL_CASES=$((FAIL_CASES + 1))
    fi
done

# 本场景统计: 平均值 + 中位数 (${TTFTS} 不加引号, 按空格拆成多个参数传入)
python3 - "${SCENARIO}" "${OK_RUNS}" ${TTFTS} <<'PYEOF'
import statistics, sys
s, ok, toks = sys.argv[1], int(sys.argv[2]), [float(x) for x in sys.argv[3:] if x != "None"]
if not toks:
    print(f"  >>> {s}: 无有效轮次结果")
    sys.exit(1)
print(f"  >>> {s} 汇总: 有效 {len(toks)}/{ok} 轮 | Mean TTFT 平均 = {sum(toks)/len(toks):.1f} ms | 中位数 = {statistics.median(toks):.1f} ms | 各轮 = {[f'{v:.1f}' for v in toks]}")
PYEOF
STAT_RC=$?
if [ ${OK_RUNS} -lt "${RUNS}" ]; then
    log "WARNING: ${SCENARIO} 有 $((RUNS - OK_RUNS)) 轮失败, 可重新执行本命令补跑(轮次号自动续接)"
fi
if [ ${STAT_RC} -ne 0 ] || [ ${OK_RUNS} -eq 0 ]; then
    log "===== ${SCENARIO} 全部轮次失败, 请检查日志 ====="
    exit 1
fi
log "${SCENARIO} 完成; 切换服务后执行下一场景, 全部完成后执行: $0 summary"
exit 0
```

产物：结果目录 `l2_results/`（脚本所在目录下），含 `result_L2_{场景}_r{轮}.json`（判定输入）与 `bench_L2_{场景}_r{轮}.log`（压测 stdout）。轮次号自动续接：某轮失败后重跑同一命令从断点补跑，不覆盖已有数据。判定口径：`summary` 取各场景 3 轮 Mean TTFT 中位数，ag/a2a 相对 base 降幅 ≥5%（`THRESHOLD` 可调）判 PASS。

---

### 4.3 Decode EP 通信耗时（需求 3，仅 base vs a2a）

D1 负载运行期间对两种场景各采集一次 profile，对比每 rank `dispatch + combine` 总耗时（DeepEP 侧含异步 wait，AscendOps 侧含 `.cpu()` 同步）：

```bash
# D1 压测运行中，对服务端发起 profile：
curl -s http://127.0.0.1:6677/start_profile \
  -H 'Content-Type: application/json' \
  -d '{"output_dir":"/root/profile_a2a","num_steps":30,"activities":["CPU","NPU"]}'
# 压测结束后：
curl -s http://127.0.0.1:6677/stop_profile
```

对比 `/root/profile_base` 与 `/root/profile_a2a` 中 MoE dispatch/combine 算子总时长，降幅 ≥5% 通过。

---

## 五、各场景执行汇总

| 场景 | 拉起命令 | 精度 | 性能 | 特殊检查 |
|---|---|---|---|---|
| BASE-01 | `./launch_glm53_mix.sh base` | GPQA | GSP + L1/L2/L3 + D1 profile | deepep_mode auto→normal/low_latency |
| AO-AG-01 | `./launch_glm53_mix.sh ag` | GPQA | GSP + L1/L2/L3 | 日志确认 prefill=allgather + 默认值 4 字段 |
| AO-A2A-01 | `./launch_glm53_mix.sh a2a` | GPQA | GSP + L1/L2/L3 + D1 profile | 日志确认全默认配置；D&C v2 算子命中 |
| DEF-01 | `./launch_glm53_mix.sh def` | GPQA | 可选 GSP（不参与对比） | resolved backend=none |
