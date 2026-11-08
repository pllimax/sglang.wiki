# GLM‑5.2‑A5-测试用例脚本(四机PD分离DCP/双机混部L2HiCache)

基于《GLM‐5.2‐四机PD分离‐DCP‐A5》与《GLM‐5.2‐双机混部‐A5-极光-测试L2-HiCache》的服务拉起脚本，对照《GLM‐5.2‐双机混部‐A3-测试用例脚本(BASE-AO-AG-AO-A2A-DEF)》的格式整合为 A5 测试用例脚本页，补齐精度/性能测试命令与执行汇总。

> 对 wiki 原脚本的修复与统一：
> 1. 服务运行日志统一重定向到脚本所在目录（`server_<场景>.log`），并加 `set -o pipefail` 保留服务异常退出码；
> 2. 修复混部脚本 `unset RANK_TABLE_FILllE` 拼写错误（FILllE → FILE）；
> 3. 修复 PD 分离脚本 prefill 拉起命令末尾 `--hicache-write-policy write_through \` 后紧跟注释行导致的续行歧义（注释独立成行）；
> 4. node-rank 自动探测沿用 A3 页逻辑（local IP 匹配，`HCCL_SOCKET_IFNAME` 按节点数组取值）；
> 5. 混部脚本原缺少多机参数，已补齐 `--nnodes/--node-rank/--dist-init-addr` 与节点自动探测（节点 IP 为占位，按实际环境修改）。

A5 关键新增点：
- PD 分离场景：`ASCEND_MF_TRANSFER_PROTOCOL=device_urma`（A5 新增，MF L2 传输走 device URMA）、`ASCEND_MF_STORE_URL`、memfabric_hybrid 环境、Decode 侧 `--dcp-size 4`；
- 混部场景：`--kv-cache-dtype fp8_e4m3` + `--speculative-draft-kv-cache-dtype bf16`、NEXTN 4/1/5、HiCache L2 压测（GSP/ShareGPT）。

## 场景说明

| 场景 | 部署形态 | 并行策略 | 关键 A5 配置 | 用途 |
|---|---|---|---|---|
| PD-DCP | 四机 PD 分离（2P + 2D） | P: DP4×TP4×PP4；D: DP4×TP16 + DCP4 | `ASCEND_MF_TRANSFER_PROTOCOL=device_urma`、memfabric_hybrid、HiCache(L2) | 验证 PD 分离 + DCP 下 L2 HiCache 与 device_urma 传输 |
| MIX | 双机混部（2 节点 16 卡） | DP4×TP16 混部 | KV fp8_e4m3（draft bf16）、HiCache(L2) | 验证混部场景 L1→L2 驱逐/回取与 L2 命中收益 |

验收标准：
- 精度：GPQA ≥ 0.912（基线与 A3 一致）；
- 功能：GSP 压测 `--cache-report` 中出现 L2 hit/evict 计数，确认 HiCache 驱逐/回取生效；
- 性能：L2 ShareGPT 负载 3 轮 Mean TTFT 中位数记录归档，作为 A5 基线数据。

---

## 一、服务拉起脚本

保存为 `launch_glm52_a5.sh`。PD 分离场景在 4 台节点执行（2 台 prefill 组 + 2 台 decode 组），混部场景在 2 台节点执行，角色/节点均自动探测。

```bash
#!/bin/bash
# GLM-5.2 A5 服务拉起脚本（四机PD分离-DCP / 双机混部-L2HiCache）
# 用法:
#   ./launch_glm52_a5.sh pd-prefill   # PD 分离: prefill 组两台节点执行
#   ./launch_glm52_a5.sh pd-decode    # PD 分离: decode 组两台节点执行
#   ./launch_glm52_a5.sh mix          # 双机混部: 两台节点执行
set -e
set -o pipefail

ROLE="${1:?usage: $0 pd-prefill|pd-decode|mix}"
# 运行日志重定向到脚本所在目录
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
LOG_FILE="${SCRIPT_DIR}/server_${ROLE}.log"
SERVER_PORT=30000
MODEL_PATH="${MODEL_PATH:-/mnt/share/w00936111/GLM-5.2-W8A8C8-mxfp8}"
SERVED_MODEL_NAME=glm52

# ===== Cleanup =====
unset https_proxy http_proxy HTTPS_PROXY HTTP_PROXY ASCEND_LAUNCH_BLOCKING
pkill -9 python 2>/dev/null || true
pkill -9 sglang 2>/dev/null || true

# [memfabric_hybrid] A5 L2 HiCache 依赖，环境未安装时跳过
if [ -f /usr/local/memfabric_hybrid/set_env.sh ]; then
  source /usr/local/memfabric_hybrid/set_env.sh
fi

# ========================= 环境变量（各场景公共） =========================
export HCCL_CONNECT_TIMEOUT=300
export HCCL_EXEC_TIMEOUT=68
export HCCL_OP_EXPANSION_MODE=AIV
export ACL_DEVICE_SYNC_TIMEOUT=60
# 内存碎片 / VMM
export PYTORCH_NPU_ALLOC_CONF=expandable_segments:True
export MF_HYBM_USE_VMM_SEGMENT=1
export STREAMS_PER_DEVICE=32

# [FIA]
export ASCEND_USE_FIA=1

# [MLAPO]
export SGLANG_NPU_USE_MLAPO=1
# export SGLANG_NPU_GLM_NEXTN_BF16_KV_CACHE=1

export TRANSFORMERS_VERBOSITY=error

# [多机]
export HCCL_HOST_SOCKET_PORT_RANGE=auto
export GLOO_SOCKET_IFNAME="${GLOO_SOCKET_IFNAME:-data0.173}"

unset HCCL_IF_IP 2>/dev/null || true
unset HCCL_SOCKET_FAMILY 2>/dev/null || true
unset RANK_TABLE_FILE 2>/dev/null || true

# node-rank 自动探测
LOCAL_HOST1=$(hostname -I | awk '{print $1}')
LOCAL_HOST2=$(hostname -I | awk '{print $2}')

detect_node() {  # $1=ips数组名  $2=ifs数组名 -> 输出 "rank ifname" 或空
  local -n _ips=$1
  local -n _ifs=$2
  for i in "${!_ips[@]}"; do
    if [[ "$LOCAL_HOST1" == "${_ips[$i]}" || "$LOCAL_HOST2" == "${_ips[$i]}" ]]; then
      echo "${i} ${_ifs[$i]}"
      return 0
    fi
  done
  return 1
}

# ========================= 场景一：四机 PD 分离（2P+2D, D 侧 DCP4） =========================
if [[ "${ROLE}" == "pd-prefill" || "${ROLE}" == "pd-decode" ]]; then
  # ===== A5 新增：MF 传输协议走 device_urma =====
  export ASCEND_MF_TRANSFER_PROTOCOL="device_urma"
  export ASCEND_MF_STORE_URL="tcp://141.61.94.99:31001"
  export ASCEND_MF_LOG_LEVEL=2

  P_IPS=( "141.61.94.99"   "141.61.94.103" )
  P_IFS=( "enp35s0f2"      "enp35s0f2" )
  D_IPS=( "141.61.94.107"  "141.61.94.111" )
  D_IFS=( "enp35s0f2"      "enp35s0f2" )
  NUM_NPUS_PER_NODE=8
  P_NNODES=${#P_IPS[@]}
  D_NNODES=${#D_IPS[@]}
  # 并行度 (enable-dp-attention 模式下总NPU = TP_SIZE):
  #   P: TP = P_NNODES*8 = 16, DP4 => DP4TP16, EP16, PP4
  #   D: TP = D_NNODES*8 = 16, DP4 => DP4TP16, EP16, DCP4
  P_TP_SIZE=4
  D_TP_SIZE=16
  P_DP_SIZE=4
  D_DP_SIZE=4
  P_PP_SIZE=4
  D_DCP_SIZE=4
  P_MASTER="${P_IPS[0]}"
  D_MASTER="${D_IPS[0]}"
  P_DIST_INIT="${P_MASTER}:5567"
  D_DIST_INIT="${D_MASTER}:5569"
fi

if [[ "${ROLE}" == "pd-prefill" ]]; then
  read -r NODE_RANK NIC_NAME <<< "$(detect_node P_IPS P_IFS)" || true
  if [ -z "${NODE_RANK}" ]; then
    echo "ERROR: local IPs [${LOCAL_HOST1} ${LOCAL_HOST2}] not in P_IPS=[${P_IPS[*]}]"
    exit 1
  fi
  export HCCL_SOCKET_IFNAME="${NIC_NAME}"
  export DEEPEP_HCCL_BUFFSIZE=2500
  export SGLANG_PP_OUTPUT_VIA_CPU=1
  # [Prefill Delay]（按需开启）
  # export SGLANG_SCHEDULER_DECREASE_PREFILL_IDLE=1
  # export SGLANG_PREFILL_DELAYER_MAX_DELAY_PASSES=200

  echo "========================================"
  echo "Launching GLM5.2 Prefill node ${NODE_RANK}"
  echo "dist-init-addr  : ${P_DIST_INIT}"
  echo "HCCL interface  : ${HCCL_SOCKET_IFNAME}"
  echo "log file        : ${LOG_FILE}"
  echo "========================================"

  python3 -m sglang.launch_server \
    --model-path "${MODEL_PATH}" \
    --served-model-name "${SERVED_MODEL_NAME}" \
    --reasoning-parser glm45 \
    --tool-call-parser glm47 \
    --host "${P_IPS[$NODE_RANK]}" \
    --port "${SERVER_PORT}" \
    --nnodes "${P_NNODES}" \
    --node-rank "${NODE_RANK}" \
    --dist-init-addr "${P_DIST_INIT}" \
    --tp-size "${P_TP_SIZE}" \
    --dp "${P_DP_SIZE}" \
    --enable-dp-attention \
    --pp-size "${P_PP_SIZE}" \
    --enable-dp-lm-head \
    --load-balance-method round_robin \
    --disaggregation-mode prefill \
    --disaggregation-transfer-backend ascend \
    --disaggregation-bootstrap-port 8998 \
    --trust-remote-code \
    --attention-backend ascend \
    --device npu \
    --watchdog-timeout 9000 \
    --max-running-requests 16 \
    --mem-fraction-static 0.85 \
    --quantization modelslim \
    --max-prefill-tokens 180000 \
    --chunked-prefill-size 4096 \
    --disable-shared-experts-fusion \
    --moe-dense-tp 1 \
    --moe-a2a-backend deepep \
    --deepep-mode normal \
    --disable-cuda-graph \
    --dtype bfloat16 \
    --speculative-algorithm NEXTN \
    --speculative-num-steps 3 \
    --speculative-eagle-topk 1 \
    --speculative-num-draft-tokens 4 \
    --enable-metrics \
    --enable-hierarchical-cache \
    --hicache-io-backend kernel_ascend \
    --enable-cache-report \
    --hicache-ratio 2 \
    --hicache-write-policy write_through \
    2>&1 | tee "${LOG_FILE}"
  # 开 pcp 时使用此配置替换：
  # --tp-size ${P_TP_SIZE} --attn-cp-size ${P_TP_SIZE} --enable-prefill-cp --cp-strategy interleave \
  exit 0
fi

if [[ "${ROLE}" == "pd-decode" ]]; then
  read -r NODE_RANK NIC_NAME <<< "$(detect_node D_IPS D_IFS)" || true
  if [ -z "${NODE_RANK}" ]; then
    echo "ERROR: local IPs [${LOCAL_HOST1} ${LOCAL_HOST2}] not in D_IPS=[${D_IPS[*]}]"
    exit 1
  fi
  export HCCL_SOCKET_IFNAME="${NIC_NAME}"
  export DEEPEP_HCCL_BUFFSIZE=400
  # [MTP]
  export SGLANG_ENABLE_SPEC_V2=1
  export SGLANG_ENABLE_OVERLAP_PLAN_STREAM=1
  # [DEEPEP]
  export SGLANG_DEEPEP_NUM_MAX_DISPATCH_TOKENS_PER_RANK=16

  echo "========================================"
  echo "Launching GLM5.2 Decode node ${NODE_RANK}"
  echo "dist-init-addr  : ${D_DIST_INIT}"
  echo "HCCL interface  : ${HCCL_SOCKET_IFNAME}"
  echo "log file        : ${LOG_FILE}"
  echo "========================================"

  python3 -m sglang.launch_server \
    --model-path "${MODEL_PATH}" \
    --served-model-name "${SERVED_MODEL_NAME}" \
    --reasoning-parser glm45 \
    --tool-call-parser glm47 \
    --host "${D_IPS[$NODE_RANK]}" \
    --port "${SERVER_PORT}" \
    --nnodes "${D_NNODES}" \
    --node-rank "${NODE_RANK}" \
    --dist-init-addr "${D_DIST_INIT}" \
    --tp-size "${D_TP_SIZE}" \
    --dp "${D_DP_SIZE}" \
    --dcp-size "${D_DCP_SIZE}" \
    --enable-dp-attention \
    --enable-dp-lm-head \
    --load-balance-method round_robin \
    --disaggregation-mode decode \
    --disaggregation-transfer-backend ascend \
    --trust-remote-code \
    --attention-backend ascend \
    --device npu \
    --watchdog-timeout 9000 \
    --max-running-requests 16 \
    --mem-fraction-static 0.86 \
    --quantization modelslim \
    --moe-a2a-backend deepep \
    --deepep-mode low_latency \
    --cuda-graph-max-bs-decode 4 \
    --speculative-algorithm NEXTN \
    --speculative-num-steps 3 \
    --speculative-eagle-topk 1 \
    --speculative-num-draft-tokens 4 \
    --dtype bfloat16 \
    --context-length 220000 \
    --disable-shared-experts-fusion \
    --enable-metrics \
    2>&1 | tee "${LOG_FILE}"
  exit 0
fi

# ========================= 场景二：双机混部（L2 HiCache 压测） =========================
if [[ "${ROLE}" == "mix" ]]; then
  # 节点 IP 为占位，按极光实际环境修改
  MIX_IPS=( "10.0.0.1" "10.0.0.2" )
  MIX_IFS=( "data0.173" "data0.173" )
  MIX_NNODES=${#MIX_IPS[@]}
  MIX_MASTER="${MIX_IPS[0]}"
  MIX_DIST_INIT="${MIX_MASTER}:5567"

  read -r NODE_RANK NIC_NAME <<< "$(detect_node MIX_IPS MIX_IFS)" || true
  if [ -z "${NODE_RANK}" ]; then
    echo "ERROR: local IPs [${LOCAL_HOST1} ${LOCAL_HOST2}] not in MIX_IPS=[${MIX_IPS[*]}]"
    exit 1
  fi
  export HCCL_SOCKET_IFNAME="${NIC_NAME}"
  export DEEPEP_HCCL_BUFFSIZE=2048
  # [DEEPEP]
  export SGLANG_DEEPEP_NUM_MAX_DISPATCH_TOKENS_PER_RANK=35
  # [Prefill Delay]
  export SGLANG_SCHEDULER_DECREASE_PREFILL_IDLE=1
  export SGLANG_PREFILL_DELAYER_MAX_DELAY_PASSES=200
  # [MTP]
  export SGLANG_ENABLE_SPEC_V2=1
  export SGLANG_ENABLE_OVERLAP_PLAN_STREAM=1

  echo "========================================"
  echo "Launching GLM5.2 Mix node ${NODE_RANK}"
  echo "dist-init-addr  : ${MIX_DIST_INIT}"
  echo "HCCL interface  : ${HCCL_SOCKET_IFNAME}"
  echo "log file        : ${LOG_FILE}"
  echo "========================================"

  python3 -m sglang.launch_server \
    --model-path "${MODEL_PATH}" \
    --served-model-name "${SERVED_MODEL_NAME}" \
    --tp-size 16 \
    --nnodes "${MIX_NNODES}" \
    --node-rank "${NODE_RANK}" \
    --dist-init-addr "${MIX_DIST_INIT}" \
    --trust-remote-code --device npu --attention-backend ascend --watchdog-timeout 9000 \
    --max-running-requests 52 \
    --mem-fraction-static 0.84 \
    --quantization modelslim \
    --max-prefill-tokens 2048000 \
    --max-total-tokens 65536 \
    --chunked-prefill-size 65536 \
    --kv-cache-dtype "fp8_e4m3" \
    --speculative-draft-kv-cache-dtype bf16 \
    --dp 4 \
    --enable-dp-attention \
    --enable-dp-lm-head \
    --load-balance-method round_robin \
    --moe-a2a-backend deepep \
    --deepep-mode auto \
    --speculative-algorithm NEXTN \
    --speculative-num-steps 4 --speculative-eagle-topk 1 --speculative-num-draft-tokens 5 \
    --enable-metrics \
    --enable-hierarchical-cache \
    --hicache-io-backend kernel_ascend \
    --enable-cache-report \
    --hicache-ratio 2 \
    --hicache-write-policy write_through \
    2>&1 | tee "${LOG_FILE}"
  exit 0
fi

echo "unknown role: ${ROLE}"
exit 1
```

启动方式：

```bash
chmod +x launch_glm52_a5.sh
# PD 分离：prefill 组两台节点执行，decode 组两台节点执行
./launch_glm52_a5.sh pd-prefill
./launch_glm52_a5.sh pd-decode
# 混部：两台节点执行
./launch_glm52_a5.sh mix
```

> 注：
> 1. PD 分离场景需要单独拉起 router 才能对外提供服务（见下）；
> 2. `--hicache-*` 为两个场景公共配置；decode 侧原脚本未配置 HiCache，保持不变；
> 3. 混部场景 `MIX_IPS` 为占位 IP，执行前必须改成实际节点 IP；
> 4. 服务日志通过 `tee` 输出到 `${SCRIPT_DIR}/server_${ROLE}.log`，三个角色各一份互不覆盖。

### Router 拉起（仅 PD 分离场景，在独立节点或任一 P/D 节点执行）

```bash
python3 -m sglang_router.launch_router \
    --pd-disaggregation --policy cache_aware \
    --prefill http://141.61.94.99:30000 \
    --prefill http://141.61.94.103:30000 \
    --decode http://141.61.94.107:30000 \
    --decode http://141.61.94.111:30000 \
    --host 141.61.94.99 --port 6611
```

> PD 分离场景下，后续精度/性能压测的请求地址均为 `http://<router节点>:6611`。

---

## 二、启动后 resolved 配置检查（每组必做）

服务 ready 后检查日志（脚本所在目录下 `server_<场景>.log`）：

```bash
# PD-DCP: 确认 prefill=deepep normal / decode=deepep low_latency
grep -E "moe_a2a_backend|deepep_mode" server_pd-prefill.log server_pd-decode.log

# PD-DCP: 确认并行策略 DP4TP16 PP4 / DP4TP16 DCP4、disaggregation 模式
grep -E "dcp_size|pp_size|disaggregation" server_pd-prefill.log server_pd-decode.log

# PD-DCP: 确认 device_urma 生效（memfabric/ASCEND_MF 相关日志无协议回退告警）
grep -iE "MF_TRANSFER|device_urma|memfabric" server_pd-prefill.log

# MIX: 确认 deepep_mode auto（Prefill normal / Decode low_latency）、kv fp8_e4m3
grep -E "moe_a2a_backend|deepep_mode|kv_cache_dtype" server_mix.log

# 两场景: 确认 HiCache L2 初始化完成
grep -iE "hierarchical|hicache" server_pd-decode.log server_mix.log
```

---

## 三、精度测试命令（GPQA，阈值 ≥0.912）

基于 evalscope，与 router（PD 场景）/ 服务（混部场景）同节点执行：

```bash
unset http_proxy https_proxy HTTP_PROXY HTTPS_PROXY

SCENARIO=${SCENARIO:-mix}   # mix | pd

# 端口: 混部直连服务 30000; PD 分离走 router 6611
[[ "${SCENARIO}" == "pd" ]] && PORT=6611 || PORT=30000

evalscope eval \
  --model glm52 \
  --api-url http://127.0.0.1:${PORT}/v1/chat/completions \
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

### 4.1 GSP 压测（触发 L1→L2 HiCache 驱逐/回取）

保存为 `bench_gsp_a5.sh`（混部场景 `PORT=30000` 直连服务；PD 分离场景 `PORT=6611` 走 router）：

```bash
#!/bin/bash
# GSP 压测：验证 L1(NPU HBM) -> L2(Host DRAM, HiCache) 驱逐/回取
unset http_proxy https_proxy HTTP_PROXY HTTPS_PROXY

MODEL_PATH="${MODEL_PATH:-/mnt/share/w00936111/GLM-5.2-W8A8C8-mxfp8}"
RUNS="${RUNS:-3}"
SCENARIO="${SCENARIO:-mix}"     # mix | pd
PORT="${PORT:-30000}"           # PD 分离场景改为 6611
BENCH_HOST="${BENCH_HOST:-127.0.0.1}"

GSP_ORDERED=""
python3 -m sglang.benchmark.serving --help 2>&1 | grep -q -- "--gsp-ordered" && GSP_ORDERED="--gsp-ordered"

for i in $(seq 1 "$RUNS"); do
  echo "================= ${SCENARIO} GSP RUN $i/$RUNS ================="
  python3 -m sglang.benchmark.serving \
    --host "${BENCH_HOST}" \
    --port "${PORT}" \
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

结合 `--cache-report` 输出验证 HiCache 驱逐/回取行为（cache report 中 L2 hit/evict 计数非 0 即功能生效）。

### 4.2 L2 ShareGPT TTFT 压测（A5 基线数据）

保存为 `bench_l2_a5.sh`。等 ready 后连续 3 轮 L2 负载（ShareGPT 离线数据集，输出固定 128 token），输出每轮 Mean TTFT 与中位数：

```bash
#!/bin/bash
# ============================================================================
# L2 ShareGPT 压测 + TTFT 汇总（A5 基线数据记录）
# 用法:
#   ./bench_l2_a5.sh mix   # 混部服务直连 (PORT 默认 30000)
#   ./bench_l2_a5.sh pd    # PD 分离走 router (PORT=6611, BENCH_HOST 填 router IP)
# 可选环境变量: SHAREGPT_PATH / BENCH_HOST / PORT / RUNS=3 / READY_TIMEOUT=3600
# ============================================================================
set -uo pipefail
unset http_proxy https_proxy HTTP_PROXY HTTPS_PROXY
# 压测端不访问外网：避免 bench 内部任何 HF 数据集探测触发 DNS 重试
export HF_HUB_OFFLINE=1
export HF_DATASETS_OFFLINE=1

SCENARIO="${1:?usage: $0 mix|pd}"
case "${SCENARIO}" in mix|pd) ;; *) echo "unknown scenario: ${SCENARIO}"; exit 1 ;; esac

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
MODEL_PATH="${MODEL_PATH:-/mnt/share/w00936111/GLM-5.2-W8A8C8-mxfp8}"
SHAREGPT_PATH="${SHAREGPT_PATH:-/home/l30056268/data/ShareGPT_V3_unfiltered_cleaned_split.json}"
BENCH_HOST="${BENCH_HOST:-127.0.0.1}"
PORT="${PORT:-30000}"            # PD 分离场景改为 6611
RUNS="${RUNS:-3}"
RESULT_DIR="${SCRIPT_DIR}/a5_l2_results"
READY_TIMEOUT="${READY_TIMEOUT:-3600}"

mkdir -p "${RESULT_DIR}"
log() { echo "[$(date '+%F %T')] $*"; }

# 校验离线数据集存在且为合法 JSON
if ! python3 -c "import json,sys; json.load(open(sys.argv[1]))" "${SHAREGPT_PATH}" 2>/dev/null; then
    log "ERROR: 离线 ShareGPT 数据集不存在或非法 JSON: ${SHAREGPT_PATH}"
    log "请通过 SHAREGPT_PATH=<路径> 指定本地文件"
    exit 1
fi
log "数据集: ${SHAREGPT_PATH}"

# 等待服务 ready
log "等待服务 ready (${BENCH_HOST}:${PORT}, 超时 ${READY_TIMEOUT}s)..."
t=0
while ! curl -sf "http://${BENCH_HOST}:${PORT}/health" >/dev/null 2>&1; do
    if [ "${t}" -ge "${READY_TIMEOUT}" ]; then
        log "ERROR: 服务 ${READY_TIMEOUT}s 未 ready, 请确认服务/路由已拉起"
        exit 1
    fi
    sleep 10
    t=$((t + 10))
done
log "服务 ready, 稳定 30s 后开始压测"
sleep 30

# 轮次编号基于已有结果自动递增（失败补跑不覆盖已有数据）
r=1
while [ -f "${RESULT_DIR}/result_L2_${SCENARIO}_r${r}.json" ]; do
    r=$((r + 1))
done

OK_RUNS=0
TTFTS=""
for i in $(seq "${r}" $((r + RUNS - 1))); do
    out="${RESULT_DIR}/result_L2_${SCENARIO}_r${i}.json"
    log "=== ${SCENARIO} L2 RUN ${i}: 压测开始 ==="
    python3 -m sglang.benchmark.serving \
        --host "${BENCH_HOST}" \
        --port "${PORT}" \
        --backend sglang \
        --model "${MODEL_PATH}" \
        --served-model-name glm52 \
        --dataset-name sharegpt \
        --dataset-path "${SHAREGPT_PATH}" \
        --sharegpt-output-len 128 \
        --num-prompts 256 \
        --max-concurrency 16 \
        --request-rate inf \
        --seed 42 \
        --warmup-requests 8 \
        --output-file "${out}" \
        > "${RESULT_DIR}/bench_L2_${SCENARIO}_r${i}.log" 2>&1
    if [ $? -eq 0 ] && [ -f "${out}" ]; then
        OK_RUNS=$((OK_RUNS + 1))
        v=$(python3 - "${out}" <<'PYEOF'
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
        echo "  >>> ${SCENARIO} L2 RUN ${i}: Mean TTFT = ${v} ms"
        TTFTS="${TTFTS} ${v}"
    else
        log "=== ${SCENARIO} L2 RUN ${i}: 压测失败, 见 bench_L2_${SCENARIO}_r${i}.log ==="
        rm -f "${out}"
    fi
done

# 本场景统计: 平均值 + 中位数
python3 - "${SCENARIO}" ${TTFTS} <<'PYEOF'
import statistics, sys
s, toks = sys.argv[1], [float(x) for x in sys.argv[2:] if x != "None"]
if not toks:
    print(f"  >>> {s}: 无有效轮次结果")
    sys.exit(1)
print(f"  >>> {s} 汇总: 有效 {len(toks)} 轮 | Mean TTFT 平均 = {sum(toks)/len(toks):.1f} ms | 中位数 = {statistics.median(toks):.1f} ms | 各轮 = {[f'{v:.1f}' for v in toks]}")
PYEOF
```

产物：结果目录 `a5_l2_results/`（脚本所在目录下），含 `result_L2_{场景}_r{轮}.json` 与压测日志；轮次号自动续接，失败重跑不覆盖已有数据。

> 说明：所有 sharegpt 模式压测统一追加 `--sharegpt-output-len 128`，固定输出长度以保证跨场景 TTFT 对比口径一致；压测请求经过 router（PD 分离）时 TTFT 含 router 转发开销，与混部直连数据对比时需注明口径。

---

## 五、各场景执行汇总

| 场景 | 拉起命令 | 精度 | 性能 | 特殊检查 |
|---|---|---|---|---|
| PD-DCP | 2×`./launch_glm52_a5.sh pd-prefill` + 2×`pd-decode` + router | GPQA（走 6611） | GSP + L2 ShareGPT（走 6611） | deepep normal/low_latency、DCP4、device_urma 生效 |
| MIX | 2×`./launch_glm52_a5.sh mix` | GPQA（走 30000） | GSP + L2 ShareGPT（走 30000） | deepep_mode auto、kv fp8_e4m3、HiCache L2 初始化 |
