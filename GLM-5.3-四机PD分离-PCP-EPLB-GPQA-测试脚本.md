# GLM-5.3-四机PD分离-PCP-EPLB-GPQA-测试脚本

将仓库内精度用例 `test/registered/npu/accuracy/glm5_3/test_npu_glm_5_3_w8a8_2p2d_32p_pcp_eplb_gpqa.py` 翻译为本地可执行的 shell 脚本，用于 GLM-5.3-w8a8 GPQA 精度失败时在真实环境手工拉起定位。

场景与用例完全对应：
- 四机 PD 分离（2P + 2D），Prefill：`tp8 + attn-cp8（PCP, interleave）+ pp4`；Decode：`tp32/dp8/ep32`；
- MoE A2A：deepep（P=normal / D=low_latency）；
- P/D 双端开启 EPLB（P：rebalance 50 iter / buffer 50；D：rebalance 4000 iter / buffer 1000，冗余专家 16）；
- 精度基线：GPQA ≥ 0.912（与 GLM-5.2 一致），evalscope 单次评测（max_retries=1）。

> 注意：本脚本节点 IP / 网卡名为占位，执行前必须按实际环境修改 `P_IPS/P_IFS/D_IPS/D_IFS`。每节点按 16 NPU（tp32/dp8/ep32、tp8×pp4 口径）准备。

## 一、服务拉起脚本

保存为 `launch_glm53_pcp_eplb.sh`。四台 P/D 节点执行同一条命令，脚本按本机 IP 自动判断 prefill/decode 角色（与 A3 四机 PD 分离脚本一致）；router 需显式传参，在独立节点或任一 P/D 节点执行 `router`。

```bash
#!/bin/bash
# GLM-5.3-w8a8 四机PD分离 PCP+EPLB 服务拉起脚本
# 对照 test_npu_glm_5_3_w8a8_2p2d_32p_pcp_eplb_gpqa.py
# 用法:
#   ./launch_glm53_pcp_eplb.sh          # 四台 P/D 节点执行同一条命令，按本机 IP 自动判断 P/D 角色
#   ./launch_glm53_pcp_eplb.sh router   # router 单节点执行（独立节点或任一 P/D 节点）
set -e
set -o pipefail

ROLE="${1:-}"
# 运行日志重定向到脚本所在目录
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
SERVER_PORT=30000
MODEL_PATH="${MODEL_PATH:-/home/weights/GLM-5.3-w8a8}"
SERVED_MODEL_NAME=glm-5.3-w8a8

# ===== Cleanup =====
unset https_proxy http_proxy HTTPS_PROXY HTTP_PROXY ASCEND_LAUNCH_BLOCKING
pkill -9 python 2>/dev/null || true
pkill -9 sglang 2>/dev/null || true

# ===== 系统级准备（沿用 A3 cpp-pcp 实测脚本） =====
# cpu高性能
echo performance | tee /sys/devices/system/cpu/cpu*/cpufreq/scaling_governor
sysctl -w vm.swappiness=0
sysctl -w kernel.numa_balancing=0
sysctl -w kernel.sched_migration_cost_ns=50000
source /usr/local/Ascend/ascend-toolkit/set_env.sh
source /usr/local/Ascend/nnal/atb/set_env.sh

# ========================= 公共环境变量（对照 Python prefill/decode envs） =========================
export ASCEND_MF_TRANSFER_PROTOCOL=sdma
export SGLANG_SET_CPU_AFFINITY=1
export TRANSFORMERS_VERBOSITY=error
export PYTORCH_NPU_ALLOC_CONF=expandable_segments:True
export STREAMS_PER_DEVICE=32
export SGLANG_DISAGGREGATION_BOOTSTRAP_TIMEOUT=1200
export SGLANG_DISAGGREGATION_WAITING_TIMEOUT=1200

# node-rank 自动探测
LOCAL_HOST1=$(hostname -I | awk '{print $1}')
LOCAL_HOST2=$(hostname -I | awk '{print $2}')

nic_of_ip() {  # $1=ip -> 按本机IP反查网卡名（避免写死 eth0 报 unable to find address）
  ip -o -4 addr show 2>/dev/null | awk -v ip="$1" '$4 ~ ip"/" {print $2; exit}'
}

detect_node() {  # $1=ips数组名 -> 输出 "rank ifname" 或空
  local -n _ips=$1
  for i in "${!_ips[@]}"; do
    if [[ "$LOCAL_HOST1" == "${_ips[$i]}" ]]; then
      echo "${i} $(nic_of_ip "${LOCAL_HOST1}")"
      return 0
    fi
    if [[ "$LOCAL_HOST2" == "${_ips[$i]}" ]]; then
      echo "${i} $(nic_of_ip "${LOCAL_HOST2}")"
      return 0
    fi
  done
  return 1
}

# 节点 IP 按实际环境填写；网卡名由本机 IP 自动反查，无需手填
P_IPS=( "61.47.19.68"  "61.47.19.69" )
D_IPS=( "61.47.19.70"  "61.47.19.71" )
P_MASTER="${P_IPS[0]}"
D_MASTER="${D_IPS[0]}"
P_DIST_INIT="${P_MASTER}:5567"
D_DIST_INIT="${D_MASTER}:5569"

# [MF] 对照 Python 框架代码: ASCEND_MF_STORE_URL=tcp://<prefill master>:24666
export ASCEND_MF_STORE_URL="tcp://${P_MASTER}:24666"

# ========================= 角色自动探测（无参数执行时按本机 IP 判断 P/D，与 A3 脚本一致） =========================
if [[ -z "${ROLE}" ]]; then
  for i in "${!P_IPS[@]}"; do
    if [[ "${LOCAL_HOST1}" == "${P_IPS[$i]}" || "${LOCAL_HOST2}" == "${P_IPS[$i]}" ]]; then
      ROLE="pd-prefill"; break
    fi
  done
fi
if [[ -z "${ROLE}" ]]; then
  for i in "${!D_IPS[@]}"; do
    if [[ "${LOCAL_HOST1}" == "${D_IPS[$i]}" || "${LOCAL_HOST2}" == "${D_IPS[$i]}" ]]; then
      ROLE="pd-decode"; break
    fi
  done
fi
if [[ -z "${ROLE}" ]]; then
  echo "ERROR: local IPs [${LOCAL_HOST1} ${LOCAL_HOST2}] not in P_IPS=[${P_IPS[*]}] / D_IPS=[${D_IPS[*]}]"
  echo "如本机为 router 节点，请执行: $0 router"
  exit 1
fi
LOG_FILE="${SCRIPT_DIR}/server_${ROLE}.log"
echo "Detected role: ${ROLE} (local IPs: ${LOCAL_HOST1} ${LOCAL_HOST2})"

# ========================= 场景一：Prefill（2P, tp8 + attn-cp8 PCP interleave + pp4 + EPLB） =========================
if [[ "${ROLE}" == "pd-prefill" ]]; then
  # Prefill envs
  export DEEP_NORMAL_MODE_USE_INT8_QUANT=1
  export TASK_QUEUE_ENABLE=2
  export ENABLE_PROFILING=0
  export DEEPEP_HCCL_BUFFSIZE=2500
  export SGLANG_PP_LAYER_PARTITION="18,20,24,16"
  export SGLANG_ENABLE_TP_MEMORY_INBALANCE_CHECK=0
  # ---- A3 实测脚本开启而 CI 用例注释的参数（定位时可按需打开）----
  # P 有 CP / D 无 CP 时 KV 传输需涉及全部 CP rank（拓扑与本场景一致，优先验证）
  # export SGLANG_DISAGGREGATION_ALL_CP_RANKS_TRANSFER=1
  # export SGLANG_DEEPEP_NUM_MAX_DISPATCH_TOKENS_PER_RANK=128
  # export SGLANG_ENABLE_SPEC_V2=1
  # export SGLANG_ENABLE_OVERLAP_PLAN_STREAM=1
  # export SGLANG_DISAGG_PREFILL_EARLY_SEND_CACHED_PREFIX=1

  read -r NODE_RANK NIC_NAME <<< "$(detect_node P_IPS)" || true
  if [ -z "${NODE_RANK}" ]; then
    echo "ERROR: local IPs [${LOCAL_HOST1} ${LOCAL_HOST2}] not in P_IPS=[${P_IPS[*]}]"
    exit 1
  fi
  if [ -z "${NIC_NAME}" ]; then
    echo "ERROR: failed to resolve NIC name for local IPs [${LOCAL_HOST1} ${LOCAL_HOST2}]"
    exit 1
  fi
  export HCCL_SOCKET_IFNAME="${NIC_NAME}"
  export GLOO_SOCKET_IFNAME="${NIC_NAME}"

  echo "========================================"
  echo "Launching GLM5.3 Prefill node ${NODE_RANK}"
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
    --trust-remote-code \
    --nnodes 2 \
    --node-rank "${NODE_RANK}" \
    --dist-init-addr "${P_DIST_INIT}" \
    --disaggregation-mode prefill \
    --disaggregation-transfer-backend ascend \
    --tp-size 8 \
    --attn-cp-size 8 \
    --enable-prefill-cp \
    --cp-strategy interleave \
    --enable-dp-attention \
    --pp-size 4 \
    --mem-fraction-static 0.88 \
    --attention-backend ascend \
    --device npu \
    --quantization modelslim \
    --max-running-requests 64 \
    --enable-metrics \
    --chunked-prefill-size 8192 \
    --max-prefill-tokens 65536 \
    --context-length 220000 \
    --moe-a2a-backend deepep \
    --deepep-mode normal \
    --disable-shared-experts-fusion \
    --disable-cuda-graph \
    --dtype bfloat16 \
    --enable-dp-lm-head \
    --moe-dense-tp 1 \
    --speculative-algorithm NEXTN \
    --speculative-num-steps 3 \
    --speculative-eagle-topk 1 \
    --speculative-num-draft-tokens 4 \
    --enable-hierarchical-cache \
    --hicache-io-backend kernel_ascend \
    --hicache-size 80 \
    --enable-cache-report \
    --enable-eplb \
    --expert-distribution-recorder-mode stat \
    --ep-num-redundant-experts 16 \
    --eplb-rebalance-num-iterations 50 \
    --expert-distribution-recorder-buffer-size 50 \
    2>&1 | tee "${LOG_FILE}"
  exit 0
fi

# ========================= 场景二：Decode（2D, tp32/dp8/ep32 + EPLB） =========================
if [[ "${ROLE}" == "pd-decode" ]]; then
  # Decode envs
  export SGLANG_ENABLE_OVERLAP_PLAN_STREAM=1
  export SGLANG_ENABLE_SPEC_V2=1
  export DEEPEP_HCCL_BUFFSIZE=1600
  export SGLANG_DEEPEP_NUM_MAX_DISPATCH_TOKENS_PER_RANK=16   # A3 实测脚本为 48
  export TASK_QUEUE_ENABLE=0
  # ---- A3 实测脚本开启而 CI 用例注释的参数（定位时可按需打开）----
  # export SGLANG_SPEC_ENABLE_OVERLAP_REFLOW=1
  # export SGLANG_NPU_USE_MULTI_STREAM=1

  read -r NODE_RANK NIC_NAME <<< "$(detect_node D_IPS)" || true
  if [ -z "${NODE_RANK}" ]; then
    echo "ERROR: local IPs [${LOCAL_HOST1} ${LOCAL_HOST2}] not in D_IPS=[${D_IPS[*]}]"
    exit 1
  fi
  if [ -z "${NIC_NAME}" ]; then
    echo "ERROR: failed to resolve NIC name for local IPs [${LOCAL_HOST1} ${LOCAL_HOST2}]"
    exit 1
  fi
  export HCCL_SOCKET_IFNAME="${NIC_NAME}"
  export GLOO_SOCKET_IFNAME="${NIC_NAME}"

  echo "========================================"
  echo "Launching GLM5.3 Decode node ${NODE_RANK}"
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
    --trust-remote-code \
    --nnodes 2 \
    --node-rank "${NODE_RANK}" \
    --dist-init-addr "${D_DIST_INIT}" \
    --disaggregation-mode decode \
    --disaggregation-transfer-backend ascend \
    --tp-size 32 \
    --dp-size 8 \
    --enable-dp-attention \
    --ep-size 32 \
    --mem-fraction-static 0.88 \
    --max-running-requests 48 \
    --attention-backend ascend \
    --device npu \
    --quantization modelslim \
    --enable-metrics \
    --moe-a2a-backend deepep \
    --deepep-mode low_latency \
    --cuda-graph-max-bs-decode 8 \
    --watchdog-timeout 9000 \
    --context-length 220000 \
    --tokenizer-worker-num 16 \
    --disable-shared-experts-fusion \
    --dtype bfloat16 \
    --load-balance-method round_robin \
    --speculative-algorithm NEXTN \
    --speculative-num-steps 3 \
    --speculative-eagle-topk 1 \
    --speculative-num-draft-tokens 4 \
    --enable-cache-report \
    --enable-eplb \
    --expert-distribution-recorder-mode stat \
    --ep-num-redundant-experts 16 \
    --eplb-rebalance-num-iterations 4000 \
    --expert-distribution-recorder-buffer-size 1000 \
    2>&1 | tee "${LOG_FILE}"
  exit 0
fi

# ========================= 场景三：Router（对照 Python router_args） =========================
if [[ "${ROLE}" == "router" ]]; then
  python3 -m sglang_router.launch_router \
    --pd-disaggregation \
    --policy round_robin \
    --request-timeout-secs 7200 \
    --disable-health-check \
    --disable-circuit-breaker \
    --prefill "http://${P_IPS[0]}:${SERVER_PORT}" \
    --prefill "http://${P_IPS[1]}:${SERVER_PORT}" \
    --decode "http://${D_IPS[0]}:${SERVER_PORT}" \
    --decode "http://${D_IPS[1]}:${SERVER_PORT}" \
    --host "0.0.0.0" --port 6611 \
    2>&1 | tee "${LOG_FILE}"
  exit 0
fi

echo "unknown role: ${ROLE}"
exit 1
```

启动方式：

```bash
chmod +x launch_glm53_pcp_eplb.sh
# 四台 P/D 节点执行同一条命令（按本机 IP 自动判断 P/D 角色）
./launch_glm53_pcp_eplb.sh
# router 在独立节点或任一 P/D 节点执行
./launch_glm53_pcp_eplb.sh router
```

> 注：
> 1. `HCCL_SOCKET_IFNAME/GLOO_SOCKET_IFNAME` 由本机 IP 自动反查网卡名（`ip -o -4 addr show`），无需手填；P 节点 61.47.19.68/69、D 节点 61.47.19.70/71；
> 2. 服务日志通过 `tee` 输出到脚本所在目录 `server_<role>.log`，三个角色各一份互不覆盖；
> 3. 与 GLM-5.2 A5 版的差异：本场景 **无 DCP**（`--dcp-size`），改用 PCP（`--attn-cp-size 8 --enable-prefill-cp --cp-strategy interleave`）+ **EPLB**；`ASCEND_MF_TRANSFER_PROTOCOL` 为 `sdma`（非 device_urma），无 memfabric_hybrid 依赖；
> 4. Decode 侧 EPLB `--eplb-rebalance-num-iterations 4000` 会在评测中段触发一次专家重平衡，观察精度波动时可先关注该时间点。

### 与 A3 cpp-pcp 实测脚本的参数差异对照

以 A3（GLM-5.2 本地实测通过版）为参照，本脚本与 CI 用例保持一致、未默认开启的项已按注释保留，定位时按需打开：

| 参数 | A3 实测脚本 | 本脚本（CI 口径） | 说明 |
|---|---|---|---|
| `SGLANG_DISAGGREGATION_ALL_CP_RANKS_TRANSFER` | 开启 | 注释 | P 有 CP / D 无 CP 拓扑下 KV 传输需覆盖全部 CP rank，**与本场景拓扑相同，定位精度问题时的第一调整项** |
| Prefill `SGLANG_ENABLE_SPEC_V2` / `SGLANG_ENABLE_OVERLAP_PLAN_STREAM` | 开启 | 注释 | A3 在 prefill 侧也开 |
| Prefill `SGLANG_DEEPEP_NUM_MAX_DISPATCH_TOKENS_PER_RANK` | 128 | 未设（默认） | A3 注释说明 native long-seq 路径在当前 deep_ep 构建 double-free，靠小 chunk 控制 dispatch 容量 |
| Prefill `SGLANG_DISAGG_PREFILL_EARLY_SEND_CACHED_PREFIX` | 开启 | 注释 | |
| Decode `SGLANG_DEEPEP_NUM_MAX_DISPATCH_TOKENS_PER_RANK` | 48 | 16 | |
| Decode `SGLANG_SPEC_ENABLE_OVERLAP_REFLOW` / `SGLANG_NPU_USE_MULTI_STREAM` | 开启 | 注释 | |
| `--trust-remote-code` / 系统级准备（CPU governor、sysctl、Ascend set_env.sh） | 有 | 已补齐 | 本脚本已加入 |
| MF store 端口 | 24670 | 24666 | 框架默认值，两端口只要 P/D 一致且未被占用即可 |
| Decode `--dp-size` / `--max-running-requests` / `cuda-graph-max-bs-decode` | 32 / 384 / 12 | 8 / 48 / 8 | CI 精度口径，勿改回压测配置 |

---

## 二、启动后 resolved 配置检查

服务 ready 后检查日志（脚本所在目录下 `server_<role>.log`）：

```bash
# 确认 prefill=deepep normal / decode=deepep low_latency
grep -E "moe_a2a_backend|deepep_mode" server_pd-prefill.log server_pd-decode.log

# 确认 PCP 并行策略（attn_cp_size/cp_strategy/pp_size）与 EPLB 生效
grep -E "attn_cp_size|cp_strategy|pp_size|eplb|redundant" server_pd-prefill.log
grep -E "dp_size|ep_size|eplb|redundant" server_pd-decode.log

# 确认 MF sdma 传输生效（无协议回退告警）
grep -iE "MF_TRANSFER|sdma" server_pd-prefill.log server_pd-decode.log

# 确认 NEXTN 投机解码与 SPEC_V2（decode 侧）
grep -iE "speculative|spec_v2" server_pd-decode.log | head
```

---

## 三、精度测试命令（GPQA，阈值 ≥0.912）

与 router 同节点执行，参数对照 Python 用例（`eval_batch_size=48`、`max_tokens=131072`、`temperature=1.0`、`top_p=0.95`、`remove_until </think>`、system_prompt）：

```bash
unset http_proxy https_proxy HTTP_PROXY HTTPS_PROXY

evalscope eval \
  --model glm-5.3-w8a8 \
  --api-url http://127.0.0.1:6611/v1/chat/completions \
  --eval-type openai_api \
  --datasets gpqa_diamond \
  --limit 198 \
  --eval-batch-size 48 \
  --stream \
  --generation-config '{"max_tokens":131072,"temperature":1.0,"top_p":0.95}' \
  --dataset-args '{"gpqa_diamond":{"filters":{"remove_until":"</think>"},"system_prompt":"Your response should be in the following format:\nExplanation: {your explanation for your final answer}\nExact Answer: {your succinct, final answer}\nConfidence: {your confidence score between 0% and 100% for your answer}."}}' \
  --work-dir ./evalscope_result_gpqa_glm53_pcp_eplb
```

判定：读取 `./evalscope_result_gpqa_glm53_pcp_eplb` 结果 JSON 中的分数，**≥0.912 通过**（与 CI 用例 `accuracy = 0.912` 一致）。

---

## 四、定位辅助：与 GLM-5.2 用例的参数差异清单

| 项 | GLM-5.2（改后基线） | GLM-5.3（本脚本） | 备注 |
|---|---|---|---|
| MoE A2A | deepep（normal/low_latency） | deepep（normal/low_latency） | 已对齐 |
| Decode 并发 | `--max-running-requests 48` / `cuda-graph-max-bs-decode 8` / bs 48 | 同左（已对齐） | 原为 56/8/56 |
| CP 策略 | PCP（attn-cp8 interleave） | 相同 | |
| EPLB | 无 | P/D 双端开启 | **5.3 独有，首要嫌疑** |
| draft 量化 | `--speculative-draft-model-quantization unquant` | 无（5.3 MTP 为 W8A8_DYNAMIC，加必崩） | |
| Prefill 独有 | `SGLANG_PP_OUTPUT_VIA_CPU=1` | `SGLANG_PP_LAYER_PARTITION=18,20,24,16`、`DEEP_NORMAL_MODE_USE_INT8_QUANT=1`、`TASK_QUEUE_ENABLE=2`、hicache | |

二分建议（按嫌疑顺序）：
1. 注释掉两端 `--enable-eplb` 及后续 4 个 EPLB 参数重跑 → 验证 EPLB 嫌疑；
2. Decode 并发降回 32/4/32 重跑 → 排除负载因素；
3. 若仍失败，对比 `server_pd-*.log` 中 rebalance 触发时间点与精度下降请求的时间相关性。

---

## 五、执行汇总

| 角色 | 执行节点 | 命令 | 检查点 |
|---|---|---|---|
| pd-prefill | 2 台 P 节点 | `./launch_glm53_pcp_eplb.sh`（自动识别为 P） | PCP interleave、pp4 分区 18,20,24,16、deepep normal、EPLB 生效 |
| pd-decode | 2 台 D 节点 | `./launch_glm53_pcp_eplb.sh`（自动识别为 D） | dp8/ep32、deepep low_latency、SPEC_V2、EPLB 生效 |
| router | 单节点 | `./launch_glm53_pcp_eplb.sh router` | round_robin、6611 端口、健康检查关闭 |
| 精度 | router 节点 | evalscope GPQA（走 6611） | ≥0.912 |
