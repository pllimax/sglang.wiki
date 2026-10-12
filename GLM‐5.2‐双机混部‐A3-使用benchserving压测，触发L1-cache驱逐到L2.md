```
#!/bin/bash
# ============================================================================
# 验证 L1(GPU HBM) -> L2(Host DRAM, HiCache) 驱逐/回取 的 GSP 压测脚本
# ============================================================================
unset http_proxy https_proxy HTTP_PROXY HTTPS_PROXY

MODEL_PATH="${MODEL_PATH:-/home/weights/GLM-5.2-w8a8}"
RUNS="${RUNS:-2}"

# 该 dev 版本若无 --gsp-ordered 参数则自动去掉
GSP_ORDERED=""
python3 -m sglang.benchmark.serving --help 2>&1 | grep -q -- "--gsp-ordered" && GSP_ORDERED="--gsp-ordered"

for i in $(seq 1 "$RUNS"); do
  echo "================= RUN $i/$RUNS ================="
  python3 -m sglang.benchmark.serving \
    --host 127.0.0.1 \
    --port 30195 \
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
    --cache-report
done
```