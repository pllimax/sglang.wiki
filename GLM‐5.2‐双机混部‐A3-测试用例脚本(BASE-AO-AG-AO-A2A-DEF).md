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

```bash
#!/bin/bash
# 用法: ./bench_ttft.sh <scenario> <load>   load ∈ L1|L2|L3|D1
unset http_proxy https_proxy HTTP_PROXY HTTPS_PROXY

SCENARIO="${1:?scenario}"
LOAD="${2:?L1|L2|L3|D1}"
MODEL_PATH="${MODEL_PATH:-/root/.cache/modelscope/hub/models/Eco-Tech/GLM-5.3-w8a8}"
RUNS=3
PORT=6677

case "$LOAD" in
  L1) INPUT_LEN=4096; CONC=1;  PROMPTS=64 ;;
  L2) INPUT_LEN=4096; CONC=16; PROMPTS=256 ;;
  L3) INPUT_LEN=8192; CONC=32; PROMPTS=256 ;;
  D1) INPUT_LEN=128;  CONC=16; PROMPTS=256 ;;
  *) echo "unknown load: $LOAD"; exit 1 ;;
esac

for i in $(seq 1 $RUNS); do
  echo "=========== ${SCENARIO}-${LOAD} RUN ${i}/${RUNS} ==========="
  python3 -m sglang.benchmark.serving \
    --host 127.0.0.1 \
    --port ${PORT} \
    --backend sglang \
    --model ${MODEL_PATH} \
    --served-model-name glm-5.3-w8a8 \
    --dataset-name random \
    --random-range-ratio 0 \
    --random-input-len ${INPUT_LEN} \
    --random-output-len 128 \
    --num-prompts ${PROMPTS} \
    --max-concurrency ${CONC} \
    --request-rate inf \
    --seed 42 \
    --warmup-requests 8 \
    --output-file ./result_${SCENARIO}_${LOAD}_run${i}.json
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
