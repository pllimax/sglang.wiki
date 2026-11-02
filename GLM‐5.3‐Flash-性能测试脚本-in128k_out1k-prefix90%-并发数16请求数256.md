```
#!/bin/bash
# GLM-5.3-Flash-W8A8 PD separation launch script (prefill + decode merged)
# Prefill: 61.47.19.70 (tp=4, pp=4, dp=1)
# Decode:  61.47.19.71 (tp=16, pp=1, dp=16, NEXTN speculative)

# cpu high performance
echo performance | tee /sys/devices/system/cpu/cpu*/cpufreq/scaling_governor
sysctl -w vm.swappiness=0
sysctl -w kernel.numa_balancing=0
sysctl -w kernel.sched_migration_cost_ns=50000
export SGLANG_SET_CPU_AFFINITY=1  # NEW: not in separate scripts

# CANN environment
source /usr/local/Ascend/cann-9.1.0/opp/vendors/customize/bin/set_env.bash
source /usr/local/Ascend/nnal/atb/set_env.sh

MODEL_PATH=/home/weights/GLM-5.3-Flash-W8A8-0907

# Node IPs
PREFILL_IP='61.47.19.70'
DECODE_IP='61.47.19.71'

# Detect local IP
LOCAL_HOST1=$(hostname -I | awk -F ' ' '{print $1}')
LOCAL_HOST2=$(hostname -I | awk -F ' ' '{print $2}')
echo "LOCAL_HOST1=${LOCAL_HOST1} LOCAL_HOST2=${LOCAL_HOST2}"

# Common environment variables
export PYTHONPATH=/home/luochen/glm/sglang_glm53_flash/glmx/python:$PYTHONPATH

# export PYTORCH_NPU_ALLOC_CONF=expandable_segments:True  # NEW: not in separate scripts
export STREAMS_PER_DEVICE=32  # NEW: not in separate scripts
export SGLANG_ENABLE_OVERLAP_PLAN_STREAM=1
export SGLANG_ENABLE_JIT_DEEPGEMM=False
export SGLANG_OPT_DEEPGEMM_HC_PRENORM=False
export SGLANG_OPT_USE_TILELANG_MHC_PRE=False
export SGLANG_OPT_USE_TILELANG_MHC_POST=False
export SGLANG_DSA_NPU_TOPK_NATIVE=False
export SGLANG_DSA_NPU_TOPK_TRITON=False

export HCCL_SOCKET_IFNAME=enp196s0f0
export GLOO_SOCKET_IFNAME=enp196s0f0
export ASCEND_MF_STORE_URL="tcp://${PREFILL_IP}:24707"

export SGLANG_DISAGGREGATION_BOOTSTRAP_TIMEOUT=1200
export SGLANG_DISAGGREGATION_WAITING_TIMEOUT=1200

unset ASCEND_LAUNCH_BLOCKING
unset http_proxy https_proxy HTTP_PROXY HTTPS_PROXY all_proxy ALL_PROXY
export no_proxy=${PREFILL_IP},${DECODE_IP},61.47.19.68,61.47.19.69,${no_proxy}

# Launch on matched node
if [[ "$LOCAL_HOST1" == "$PREFILL_IP" || "$LOCAL_HOST2" == "$PREFILL_IP" ]]; then
    echo "Starting PREFILL node on ${PREFILL_IP}"

    # Prefill specific environment
    export HCCL_BUFFSIZE=1200
    export DEEPEP_HCCL_BUFFSIZE=1200
    export DEEPEP_NORMAL_LONG_SEQ_ROUND=128
    export DEEPEP_NORMAL_LONG_SEQ_PER_ROUND_TOKENS=1024
    export DEEP_NORMAL_MODE_USE_INT8_QUANT=1  # NEW: not in separate scripts
    export TASK_QUEUE_ENABLE=2  # NEW: not in separate scripts
    export HCCL_IF_BASE_PORT=61000

    python3 -m sglang.launch_server \
        --model-path $MODEL_PATH \
        --quantization modelslim \
        --device npu \
        --disaggregation-mode prefill \
        --disaggregation-bootstrap-port 8998 \
        --disaggregation-transfer-backend ascend \
        --dist-init-addr ${PREFILL_IP}:5000 \
        --attention-backend ascend \
        --trust-remote-code \
        --enable-multimodal \
        --served-model-name GLM-NEXT \
        --tp-size 16 \
        --pp-size 1 \
        --dp-size 1 \
        --enable-dp-attention \
        --enable-dp-lm-head \
        --moe-dense-tp 1 \
        --nnodes 1 \
        --moe-a2a-backend deepep \
        --deepep-mode normal \
        --load-balance-method round_robin \
        --mem-fraction-static 0.78 \
        --page-size 128 \
        --max-running-requests 16 \
        --chunked-prefill-size 8192 \
        --max-prefill-tokens 300000 \
        --watchdog-timeout 9000 \
        --host ${PREFILL_IP} --port 8810

elif [[ "$LOCAL_HOST1" == "$DECODE_IP" || "$LOCAL_HOST2" == "$DECODE_IP" ]]; then
    echo "Starting DECODE node on ${DECODE_IP}"

    # Decode specific environment
    export HCCL_BUFFSIZE=512
    export DEEPEP_HCCL_BUFFSIZE=512
    export SGLANG_DEEPEP_NUM_MAX_DISPATCH_TOKENS_PER_RANK=32
    export SGLANG_ENABLE_SPEC_V2=1  # NEW: not in separate scripts
    export SGLANG_SPEC_ENABLE_OVERLAP_REFLOW=1  # NEW: not in separate scripts
    export SGLANG_NPU_USE_MULTI_STREAM=1  # NEW: not in separate scripts
    export TASK_QUEUE_ENABLE=0  # NEW: not in separate scripts
    export HCCL_IF_BASE_PORT=61010

    python3 -m sglang.launch_server \
        --model-path $MODEL_PATH \
        --speculative-draft-model-path $MODEL_PATH \
        --speculative-algorithm NEXTN \
        --speculative-num-steps 3 \
        --speculative-eagle-topk 1 \
        --speculative-num-draft-tokens 4 \
        --quantization modelslim \
        --device npu \
        --disaggregation-mode decode \
        --disaggregation-transfer-backend ascend \
        --dist-init-addr ${DECODE_IP}:5000 \
        --attention-backend ascend \
        --trust-remote-code \
        --enable-multimodal \
        --served-model-name GLM-NEXT \
        --tp-size 16 \
        --pp-size 1 \
        --dp-size 16 \
        --enable-dp-attention \
        --nnodes 1 \
        --moe-a2a-backend deepep \
        --deepep-mode low_latency \
        --load-balance-method round_robin \
        --mem-fraction-static 0.75 \
        --page-size 128 \
        --max-running-requests 128 \
        --cuda-graph-bs-decode 1 2 4 8\
        --watchdog-timeout 9000 \
        --host ${DECODE_IP} --port 8811

else
    echo "ERROR: Local IP (${LOCAL_HOST1}/${LOCAL_HOST2}) does not match prefill (${PREFILL_IP}) or decode (${DECODE_IP})"
    exit 1
fi
```


```
# 创建缓存
python -m sglang.bench_serving   --backend sglang   --host 61.47.19.70 --port 9999  \
--dataset-name generated-shared-prefix --gsp-num-groups 1 --gsp-prompts-per-group 4 \
--gsp-system-prompt-len 117964 --gsp-question-len 0 --gsp-output-len 1 \
--model /home/weights/GLM-5.3-Flash-W8A8-0907 --max-concurrency 4  \
--random-range-ratio 1.0  --warmup-requests 0

# 压测
python -m sglang.bench_serving   --backend sglang   --host 61.47.19.70 --port 9999  \
--dataset-name generated-shared-prefix --gsp-num-groups 1 --gsp-prompts-per-group 128 \
--gsp-system-prompt-len 117964 --gsp-question-len 13107 --gsp-output-len 1024 \
--model /home/weights/GLM-5.3-Flash-W8A8-0907 --max-concurrency 16  \
--random-range-ratio 1.0  --warmup-requests 0
```