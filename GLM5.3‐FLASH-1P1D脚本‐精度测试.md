服务拉起：
```
#!/bin/bash
# GLM-5.3-Flash-W8A8 PD separation launch script
# Prefill: 61.47.19.70 (tp=4, pp=4, dp=4)
# Decode:  61.47.19.71 (tp=16, pp=1, dp=16, NEXTN speculative)

export ASCEND_HOME_PATH=/usr/local/Ascend/ascend-toolkit/latest
source "${ASCEND_HOME_PATH}/set_env.sh"

# CANN environment
source /usr/local/Ascend/cann-9.2.0/set_env.sh
source /usr/local/Ascend/nnal/atb/set_env.sh

MODEL_PATH=/home/weights/GLM-5.3-Flash-W8A8-0907

# Usage: bash pd_w8a8_92_mooncake.sh [server|router]
# Node IPs
PREFILL_IP='61.47.19.75'
DECODE_IP='61.47.19.76'
PREFILL_PORT=8810
DECODE_PORT=8811
BOOTSTRAP_PORT=8998
ROUTER_HOST="$PREFILL_IP"
ROUTER_PORT=8000

# Detect local IP
LOCAL_HOST1=$(hostname -I | awk -F ' ' '{print $1}')
LOCAL_HOST2=$(hostname -I | awk -F ' ' '{print $2}')
echo "LOCAL_HOST1=${LOCAL_HOST1} LOCAL_HOST2=${LOCAL_HOST2}"

# Common environment variables
#export PYTHONPATH=/home/c/glm_5_3_flash/glmx/python:$PYTHONPATH

export SGLANG_ENABLE_OVERLAP_PLAN_STREAM=1
export SGLANG_OPT_USE_TILELANG_MHC_PRE=False
export SGLANG_OPT_USE_TILELANG_MHC_POST=False


export HCCL_SOCKET_IFNAME=enp196s0f0
export GLOO_SOCKET_IFNAME=enp196s0f0

# PD transfer
# export ASCEND_MF_LOG_LEVEL=2
export SGLANG_DISAGGREGATION_BOOTSTRAP_TIMEOUT=1200
export SGLANG_DISAGGREGATION_WAITING_TIMEOUT=1200
MOONCAKE_PACKAGE_DIR="$(python3 -c 'import pathlib,mooncake; print(pathlib.Path(mooncake.__file__).parent)' | tail -1)"
MEMFABRIC_PACKAGE_DIR="$(python3 -c 'import pathlib,memfabric_hybrid; print(pathlib.Path(memfabric_hybrid.__file__).parent)' | tail -1)"
export LD_LIBRARY_PATH="$MEMFABRIC_PACKAGE_DIR/lib:$MOONCAKE_PACKAGE_DIR${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export MC_USE_TENT=1
export MC_TENT_CONF="/home/y/glm5.3-flash-long-test/memfabric_tent.json"
export MF_PROTOCOL=device_sdma
export MF_TRANSFER_TIMEOUT=10000
export ENABLE_ASCEND_TRANSFER_WITH_MOONCAKE=true
unset MC_FORCE_TCP MF_DATA_OP_TYPE SGLANG_MF_SPLIT_PROTOCOLS

export TORCH_TRANSFER_TO_NPU=1
export TORCHINDUCTOR_NPU_BACKEND=ascendc

unset ASCEND_LAUNCH_BLOCKING
unset http_proxy https_proxy HTTP_PROXY HTTPS_PROXY all_proxy ALL_PROXY
export no_proxy=127.0.0.1,localhost,${PREFILL_IP},${DECODE_IP},${no_proxy:-}

# Router

# Launch on matched node
if [[ "$LOCAL_HOST1" == "$PREFILL_IP" || "$LOCAL_HOST2" == "$PREFILL_IP" ]]; then
    echo "Starting PREFILL node on ${PREFILL_IP}"

    # Prefill specific environment
    export HCCL_BUFFSIZE=1200
    export DEEPEP_HCCL_BUFFSIZE=1200
    export DEEPEP_NORMAL_LONG_SEQ_ROUND=128
    export DEEPEP_NORMAL_LONG_SEQ_PER_ROUND_TOKENS=1024
    export DEEP_NORMAL_MODE_USE_INT8_QUANT=1
    export HCCL_IF_BASE_PORT=61000
    export MC_USE_TENT=1
    export MF_PROTOCOL=device_sdma
    export MF_STORE_PROTOCOL=device_sdma
    export MF_TRANSFER_TIMEOUT=10000
    #export MC_TENT_CONF=/tmp/memfabric_tent.json
    export SGLANG_HICACHE_MOONCAKE_REUSE_TE=0

    # export ENABLE_PROFILING=1

    python3 -m sglang.launch_server \
        --model-path $MODEL_PATH \
        --speculative-draft-model-path $MODEL_PATH \
        --speculative-algorithm NEXTN \
        --speculative-num-steps 4 \
        --speculative-eagle-topk 1 \
        --speculative-num-draft-tokens 5 \
        --quantization modelslim \
        --device npu \
        --disaggregation-mode prefill \
        --disaggregation-bootstrap-port ${BOOTSTRAP_PORT} \
        --disaggregation-transfer-backend mooncake \
        --dist-init-addr ${PREFILL_IP}:5000 \
        --attention-backend ascend \
        --trust-remote-code \
        --enable-multimodal \
        --served-model-name GLM-NEXT \
        --tp-size 16 \
        --pp-size 1 \
        --nnodes 1 \
        --moe-a2a-backend ascend_ops \
        --moe-ascend-ops-config '{"prefill": "alltoallv", "decode": "low_latency"}' \
        --load-balance-method round_robin \
        --mem-fraction-static 0.78 \
        --page-size 128 \
        --max-running-requests 32 \
        --chunked-prefill-size 16384 \
        --max-prefill-tokens 16384 \
        --watchdog-timeout 9000 \
        --mamba-track-interval 512 \
        --enable-hierarchical-cache \
        --hicache-io-backend kernel_ascend \
        --hicache-ratio 1.5 \
        --hicache-write-policy write_through \
	--hicache-mem-layout page_first \
	--hicache-storage-prefetch-policy wait_complete \
        --hicache-storage-backend mooncake \
        --hicache-storage-backend-extra-config '{"master_server_address":"61.47.19.75:50051","master_metrics_port":9003,"metadata_server": "P2PHANDSHAKE",
	    "protocol": "ascend","global_segment_size": "16gb", "local_hostname": "61.47.19.75","extra_backend_tag": "GLM-NEXT-L3"}' \
        --enable-cache-report \
        --host 61.47.19.75 --port 30000 \
	--kv-cache-dtype int8 \
	--indexer-kv-cache-dtype int8 \
	--watchdog-timeout 9000 \
    	2>&1 | tee sglang_server_prefil_$(date +%Y%m%d_%H%M%S).log
        # --moe-dense-tp 1 \

elif [[ "$LOCAL_HOST1" == "$DECODE_IP" || "$LOCAL_HOST2" == "$DECODE_IP" ]]; then
    echo "Starting DECODE node on ${DECODE_IP}"

    export HCCL_BUFFSIZE=512
    export DEEPEP_HCCL_BUFFSIZE=512
    export SGLANG_DEEPEP_NUM_MAX_DISPATCH_TOKENS_PER_RANK=32 # 保证高于 NEXTN * BS
    export SGLANG_ENABLE_SPEC_V2=1
    export SGLANG_SPEC_ENABLE_OVERLAP_REFLOW=1
    export SGLANG_NPU_USE_MULTI_STREAM=1
    export TASK_QUEUE_ENABLE=0
    export HCCL_IF_BASE_PORT=61010

    python3 -m sglang.launch_server \
        --model-path $MODEL_PATH \
        --speculative-draft-model-path $MODEL_PATH \
        --speculative-algorithm NEXTN \
        --speculative-num-steps 4 \
        --speculative-eagle-topk 1 \
        --speculative-num-draft-tokens 5 \
        --quantization modelslim \
        --kv-cache-dtype int8 \
        --indexer-kv-cache-dtype int8 \
        --device npu \
        --disaggregation-mode decode \
        --disaggregation-decode-enable-radix-cache \
        --disaggregation-transfer-backend mooncake \
        --dist-init-addr ${DECODE_IP}:5000 \
        --attention-backend ascend \
        --trust-remote-code \
        --enable-multimodal \
        --served-model-name GLM-NEXT \
        --tp-size 16 \
        --pp-size 1 \
        --attn-dp-size 16 \
        --nnodes 1 \
        --moe-a2a-backend ascend_ops \
        --moe-ascend-ops-config '{"prefill": "alltoallv", "decode": "low_latency"}' \
        --load-balance-method round_robin \
        --mem-fraction-static 0.80 \
        --page-size 128 \
        --max-running-requests 64 \
        --cuda-graph-bs-decode 1 2 3 4 \
        --watchdog-timeout 9000 \
        --mamba-track-interval 512 \
        --host 61.47.19.76 --port 30000 \
	2>&1 | tee sglang_server_decode_$(date +%Y%m%d_%H%M%S).log

else
    echo "ERROR: Local IP (${LOCAL_HOST1}/${LOCAL_HOST2}) does not match prefill (${PREFILL_IP}) or decode (${DECODE_IP})"
    exit 1
fi
```

router：
```
# 取消代理设置
unset HTTP_PROXY HTTPS_PROXY http_proxy https_proxy
unset ALL_PROXY all_proxy
export NO_PROXY=127.0.0.1,localhost
export no_proxy=127.0.0.1,localhost

sgl-router \
    --model-id GLM-NEXT \
    --no-tokenizer \
    --worker-urls http://127.0.0.1:30000 http://61.47.19.76:30000 \
    --host 127.0.0.1 \
    --port 6688 \
    --request-timeout-secs 7200 \
    --stale-request-timeout-secs 7200 \
    2>&1 | tee sglang_server_roter_$(date +%Y%m%d_%H%M%S).log
```

L3:
```
{
  "metadata_type": "p2p",
  "rpc_server_hostname": "61.47.19.75",
  "rpc_server_port": 0,
  "log_level": "info",
  "transports": {
    "memfabric": {"enable": true},
    "ascend_direct": {"enable": false},
    "rdma": {"enable": false},
    "tcp": {"enable": false},
    "shm": {"enable": false},
    "gds": {"enable": false},
    "hp_tcp": {"enable": false},
    "fabric": {"enable": false},
    "mnnvl": {"enable": false},
    "nvlink": {"enable": false}
  },
  "policy": [{
    "name": "default_memory",
    "segment_type": "memory",
    "transports": ["memfabric"]
  }]
}
```

```
mooncake_master \
    --rpc_address=61.47.19.75 \
    --rpc_port=50051 \
    --metrics_host=61.47.19.75 \
    --metrics_port=9003 \
    --eviction_high_watermark_ratio=0.95

```

压测：
```
#!/usr/bin/env bash

# 取消代理设置
unset HTTP_PROXY HTTPS_PROXY http_proxy https_proxy
unset ALL_PROXY all_proxy
export NO_PROXY=127.0.0.1,localhost
export no_proxy=127.0.0.1,localhost

# 模型路径配置（根据需要选择）
# MODEL_PATH=/home/weights/DeepseekV4-Flash-0731-W4A8
MODEL_PATH=/home/weights/GLM-5.3-Flash-W8A8-0907

# 日志文件路径（文件名带启动时间戳）
LOG_FILE="./gpqa_run_$(date '+%Y%m%d_%H%M%S').log"

# 无限循环执行
loop_count=0
while true; do
    loop_count=$((loop_count + 1))
    timestamp=$(date '+%Y-%m-%d %H:%M:%S')
    echo "========== [${timestamp}] 开始第 ${loop_count} 次 GPQA+Bench 评测 ==========" | tee -a "${LOG_FILE}"
    
    # 执行评测命令，输出同时追加到日志文件
    # 随机参数
    # --gsp-num-groups: 3 ~ 10
    GSP_NUM_GROUPS=$(( 3 + RANDOM % (10 - 3 + 1) ))
    # --gsp-prompts-per-group: 20 ~ 40
    GSP_PROMPTS_PER_GROUP=$(( 20 + RANDOM % (40 - 20 + 1) ))
    # --gsp-system-prompt-len: 28800 ~ 43200
    GSP_SYS_PROMPT_LEN=$(( 28800 + RANDOM % (43200 - 28800 + 1) ))
    # --max-concurrency: 20 ~ 40
    MAX_CONCURRENCY=$(( 20 + RANDOM % (40 - 20 + 1) ))

    echo "本轮随机参数:"
    echo "  gsp-num-groups=${GSP_NUM_GROUPS}"
    echo "  gsp-prompts-per-group=${GSP_PROMPTS_PER_GROUP}"
    echo "  gsp-system-prompt-len=${GSP_SYS_PROMPT_LEN}"
    echo "  max-concurrency=${MAX_CONCURRENCY}"
    echo "====================================="

    python3 -m sglang.benchmark.serving \
        --host 127.0.0.1 \
        --port 6688 \
        --backend sglang \
        --dataset-name generated-shared-prefix \
        --gsp-num-groups "${GSP_NUM_GROUPS}" \
        --gsp-prompts-per-group "${GSP_PROMPTS_PER_GROUP}" \
        --gsp-system-prompt-len "${GSP_SYS_PROMPT_LEN}" \
        --gsp-question-len 3200 \
        --gsp-output-len 1024 \
	--max-concurrency "${MAX_CONCURRENCY}" \
        --random-range-ratio 1 \
        --seed 100 \
        --model "$MODEL_PATH" \
        --tokenizer "$MODEL_PATH" \
        --warmup-requests 16 \
        --cache-report \
        --dataset-path /home/y/dataset/ShareGPT_V3_unfiltered_cleaned_split.json \
        2>&1 | while IFS= read -r line; do
            echo "[$(date '+%Y-%m-%d %H:%M:%S')] ${line}" | tee -a "${LOG_FILE}"
        done

    python3 -m sglang.benchmark.serving \
        --host 127.0.0.1 \
        --port 6688 \
        --backend sglang \
        --dataset-name generated-shared-prefix \
        --gsp-num-groups 1 \
        --gsp-prompts-per-group 128 \
        --gsp-system-prompt-len 117965\
        --gsp-question-len 13107 \
        --gsp-output-len 1024 \
        --max-concurrency 16 \
        --random-range-ratio 1 \
        --seed 1 \
        --model "$MODEL_PATH" \
        --tokenizer "$MODEL_PATH" \
        --warmup-requests 16 \
	--max-concurrency 16 \
        --cache-report \
        --dataset-path /home/y/dataset/ShareGPT_V3_unfiltered_cleaned_split.json \
        2>&1 | while IFS= read -r line; do
            echo "[$(date '+%Y-%m-%d %H:%M:%S')] ${line}" | tee -a "${LOG_FILE}"
        done

    evalscope eval \
        --model ${MODEL_PATH} \
        --api-url http://0.0.0.0:6688/v1 \
        --api-key EMPTY \
        --eval-type openai_api \
        --generation-config '{"max_tokens":120000,"top_p":1,"temperature":1,"timeout":6000,"stream":true,"extra_body":{"chat_template_kwargs":{"thinking":true}}}' \
        --datasets gpqa_diamond \
        --dataset-args '{"gpqa_diamond":{"local_path":"/home/y/dataset/gpqa","subset_list":["gpqa_diamond"]}}' \
        --eval-batch-size 16 \
        --ignore-errors \
        --work-dir ./gpqa/ \
        2>&1 | while IFS= read -r line; do
            echo "[$(date '+%Y-%m-%d %H:%M:%S')] ${line}" | tee -a "${LOG_FILE}"
        done
    
    # 检查命令退出状态
    exit_code=${PIPESTATUS[0]}
    timestamp=$(date '+%Y-%m-%d %H:%M:%S')
    if [ ${exit_code} -ne 0 ]; then
        echo "!!! [${timestamp}] 第 ${loop_count} 次评测失败，退出码: ${exit_code} !!!" | tee -a "${LOG_FILE}"
    else
        echo "========== [${timestamp}] 第 ${loop_count} 次评测完成 ==========" | tee -a "${LOG_FILE}"
    fi
    
    # 可选：在每次循环之间添加短暂延迟，避免资源竞争
    # sleep 5
    
    echo "" >> "${LOG_FILE}"
done
```