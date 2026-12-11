完整PD分离场景
```
#!/usr/bin/env bash
set -eo pipefail

work=/mnt/share/p00931643
run=/mnt/share/p00931643/glm53_flash_pd_ep8_batch_scope_20261201_121_122
model=/mnt/weight/GLM-5.3-Flash-w8a8-mxfp8
prefill_ip=141.61.45.121
decode_ip=141.61.45.122
prefill_port=18824
decode_port=18825
role=${1:-}
graph_bs=(1 4 8 12 16 24 32)

case "$role" in
    prefill)
        host=$prefill_ip port=$prefill_port chunk=40960 max_running=32
        role_args=(--enable-prefill-cp --attn-cp-size 8 --cp-strategy interleave --mamba-track-interval 512)
        ;;
    decode)
        host=$decode_ip port=$decode_port chunk=16384 max_running=48
        graph_bs+=(40 48)
        export SGLANG_DECODE_STATE_FREE_RADIX=1
        role_args=(--disaggregation-decode-enable-radix-cache)
        ;;
    router) host=$prefill_ip ;;
    *) printf '用法：bash %s {prefill|decode|router} [额外参数]\n' "$0" >&2; exit 2 ;;
esac
shift

if [[ " $(hostname -I) " != *" $host "* ]]; then
    printf '%s 应在 %s 的 pxc_glm53_flash 容器内启动。\n' "$role" "$host" >&2
    exit 2
fi
cd "$work"
unset http_proxy https_proxy HTTP_PROXY HTTPS_PROXY all_proxy ALL_PROXY
export no_proxy="127.0.0.1,localhost,$prefill_ip,$decode_ip" NO_PROXY="127.0.0.1,localhost,$prefill_ip,$decode_ip"

if [[ $role == router ]]; then
    exec /usr/local/bin/sgl-router --model-id GLM-5.3-Flash --no-tokenizer \
        --worker-urls "http://$prefill_ip:$prefill_port" "http://$decode_ip:$decode_port" \
        --host "$host" --port 8001 --policy round_robin --request-timeout-secs 600 "$@"
fi

for dep in sglang/python/sglang kernel-post17 cann-memfabric; do
    if [[ ! -d "$run/$dep" ]]; then
        printf '部署目录缺少 %s，检查 PD_RUN_DIR。\n' "$run/$dep" >&2
        exit 1
    fi
done

source /usr/local/Ascend/ascend-toolkit/set_env.sh
for vendor in customize custom_transformer; do
    vendor_env="$ASCEND_OPP_PATH/vendors/$vendor/bin/set_env.bash"
    if [[ -r "$vendor_env" ]]; then
        source "$vendor_env"
    fi
done
if [[ $role == prefill && ${PD_DEBUG_ROWS:-0} == 1 ]]; then
    export SGLANG_DIAG_ASCEND_ROW_SIZES=1
    sglang_repo="$run/sglang-diagnostic"
else
    sglang_repo="$run/sglang"
fi
export PYTHONPATH="$sglang_repo/python:$run/kernel-post17${PYTHONPATH:+:$PYTHONPATH}"
export ASCEND_HOME_PATH="$run/cann-memfabric" SGLANG_HOST_IP="$host"
export SGLANG_MOONCAKE_TRANSFER_ENGINE=tent MF_PROTOCOL=device_urma
export SGLANG_TENT_CONFIG_OVERRIDE='{"log_level":"info","metrics":{"enabled":false},"transports":{"rdma":{"enable":false},"tcp":{"enable":false},"nvlink":{"enable":false},"ascend_direct":{"enable":false},"memfabric":{"enable":true}}}'
mf_dir=$(python3 -c 'from importlib.metadata import distribution; print(distribution("memfabric_hybrid").locate_file("memfabric_hybrid/lib"))')
test -r "$mf_dir/libmf_smem.so"
export LD_LIBRARY_PATH="$mf_dir${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"

unset ASCEND_LAUNCH_BLOCKING
export SGLANG_NPU_PROFILING=0 SGLANG_OPT_FUSE_MHC_POST_PRE=0
export SGLANG_ENABLE_JIT_DEEPGEMM=False SGLANG_OPT_DEEPGEMM_HC_PRENORM=False
export SGLANG_OPT_USE_TILELANG_MHC_PRE=False SGLANG_OPT_USE_TILELANG_MHC_POST=False
export HCCL_BUFFSIZE=1024 DEEPEP_HCCL_BUFFSIZE=1024 TORCHDYNAMO_DISABLE=1 TASK_QUEUE_ENABLE=0 PYTHONUNBUFFERED=1

args=(
    --model-path "$model" --served-model-name GLM-5.3-Flash \
    --quantization modelslim --load-format auto --trust-remote-code \
    --device npu --attention-backend ascend --tp-size 8 --pp-size 1 --attn-dp-size 1 --ep-size 8 --moe-a2a-backend ascend_ops --speculative-moe-a2a-backend ascend_ops --moe-ascend-ops-config '{"prefill":"allgather","decode":"low_latency"}' --nnodes 1 \
    --disaggregation-mode "$role" --disaggregation-bootstrap-port 19003 --disaggregation-transfer-backend mooncake \
    --context-length 133120 --chunked-prefill-size "$chunk" --max-prefill-tokens "$chunk" \
    --mem-fraction-static 0.86 --page-size 64 --max-running-requests "$max_running" \
    --kv-cache-dtype fp8_e4m3 --speculative-draft-model-path "$model" --speculative-draft-kv-cache-dtype bf16 \
    --speculative-algorithm NEXTN --speculative-num-steps 4 --speculative-eagle-topk 1 --speculative-num-draft-tokens 5 \
    --pre-warm-nccl --watchdog-timeout 1200 --cuda-graph-bs-decode "${graph_bs[@]}" \
    --enable-metrics --enable-cache-report --host "$host" --port "$port" "${role_args[@]}"
)
profile_key_file=/mnt/share/p00931643/glm53_flash_pd_ep8_batch_scope_20261201_121_122/.admin-key
read -r profile_admin_key < "$profile_key_file"
args+=(--admin-api-key "$profile_admin_key")
unset profile_admin_key
if [[ ${CHECK_ARGS:-0} == 1 ]]; then
    exec python3 -c 'import sys; from sglang.srt.plugins import load_plugins; from sglang.srt.server_args import prepare_server_args; from sglang.srt.arg_groups.model_override_base import resolved_view; load_plugins(); args=prepare_server_args(sys.argv[1:]); args.resolve_once(); v=resolved_view(args); print({n:getattr(v,n,None) for n in ("disaggregation_mode","tp_size","attn_cp_size","attn_dp_size","ep_size","moe_dp_size","moe_a2a_backend","enable_cp_tp_group_sharing","disaggregation_decode_enable_radix_cache","kv_cache_dtype","page_size")})' "${args[@]}" "$@"
fi
exec python3 -m sglang.launch_server "${args[@]}" "$@"
```
纯P或纯D场景
```
#!/usr/bin/env bash
# ============================================================================
# GLM-5.3-Flash @ Ascend 950DT — PD 分离部署脚本（R6 最优配置，2026-12-10）
#
#   P 节点 (.96): TP8 EP8 CP8, chunk 40960, max_run 32,  moe prefill=fused_op cap=5120
#   D 节点 (.97): TP8 EP8,       chunk 16384, max_run 128, moe decode=fused_op
#   router (.96): sgl-router PD 感知，round_robin
#   投机: NEXTN 4 步 / 5 draft（P D 必须一致）
#   代码: sglang main@35aa932 + PR55315 + PR56494（sglang-pr2）
#
# 实测（R6, 16k→1k, c=128, 走 router）: TPOT 17.2ms / 吞吐 4634 tok/s / 单卡 579
#
# 用法（在各自节点的容器内执行，前台运行）：
#   bash serve_r6.sh prefill        # .96
#   bash serve_r6.sh decode         # .97
#   bash serve_r6.sh router         # .96，等 P D 都 ready 后
#
# 环境变量可覆盖：RUN MODEL P_HOST P_PORT D_HOST D_PORT R_PORT SGLANG_REPO MEM_FRAC
# ============================================================================
set -eo pipefail

RUN=${RUN:-/home/t00906307}
MODEL=${MODEL:-/home/weight/GLM-5.3-Flash-w8a8-mxfp8}
P_HOST=${P_HOST:-192.168.45.96}; P_PORT=${P_PORT:-18824}
D_HOST=${D_HOST:-192.168.45.97}; D_PORT=${D_PORT:-18825}
R_PORT=${R_PORT:-8001}
SGLANG_REPO=${SGLANG_REPO:-$RUN/sglang-pr2}

role=${1:-}
shift || true

case "$role" in
    prefill)
        host=$P_HOST; port=$P_PORT
        chunk=40960; max_running=32; mem_frac=${MEM_FRAC:-0.86}
        graph_bs=(1 4 8 12 16 24 32)
        role_args=(--enable-prefill-cp --attn-cp-size 8 --cp-strategy interleave --mamba-track-interval 512)
        moe_cfg='{"prefill":"fused_op","decode":"low_latency","fused_op_max_tokens_per_rank":5120}'
        ;;
    decode)
        host=$D_HOST; port=$D_PORT
        chunk=16384; max_running=128; mem_frac=${MEM_FRAC:-0.82}
        graph_bs=(1 4 8 12 16 24 32 40 48 56 64 80 96 112 128)
        export SGLANG_DECODE_STATE_FREE_RADIX=1
        role_args=(--disaggregation-decode-enable-radix-cache --max-mamba-cache-size 128)
        moe_cfg='{"prefill":"allgather","decode":"fused_op"}'
        ;;
    router)
        exec /usr/local/bin/sgl-router --model-id GLM-5.3-Flash --no-tokenizer \
            --worker-urls "http://$P_HOST:$P_PORT" "http://$D_HOST:$D_PORT" \
            --host "$P_HOST" --port "$R_PORT" --policy round_robin \
            --request-timeout-secs 600 "$@"
        ;;
    *) printf '用法：bash %s {prefill|decode|router}\n' "$0" >&2; exit 2 ;;
esac

if [[ " $(hostname -I) " != *" $host "* ]]; then
    printf '%s 应在 %s 的容器内启动（当前 hostname -I: %s）\n' "$role" "$host" "$(hostname -I)" >&2
    exit 2
fi
cd "$RUN"
unset http_proxy https_proxy HTTP_PROXY HTTPS_PROXY all_proxy ALL_PROXY
export no_proxy="127.0.0.1,localhost,$P_HOST,$D_HOST" NO_PROXY="127.0.0.1,localhost,$P_HOST,$D_HOST"

[[ -d "$SGLANG_REPO" ]] || { printf '缺少代码目录 %s\n' "$SGLANG_REPO" >&2; exit 1; }
[[ -r "$RUN/.admin-key" ]] || { printf '缺少 %s/.admin-key（profiling 鉴权用）\n' "$RUN" >&2; exit 1; }

# ---- CANN / kernel：沿用镜像自带；若 $RUN 下有 kernel-post17 / cann-memfabric 则优先 ----
source /usr/local/Ascend/ascend-toolkit/set_env.sh
for vendor in customize custom_transformer; do
    v="$ASCEND_OPP_PATH/vendors/$vendor/bin/set_env.bash"
    [[ -r "$v" ]] && source "$v"
done
export PYTHONPATH="$SGLANG_REPO/python${PYTHONPATH:+:$PYTHONPATH}"
[[ -d "$RUN/kernel-post17" ]] && export PYTHONPATH="$RUN/kernel-post17:$PYTHONPATH"
[[ -d "$RUN/cann-memfabric" ]] && export ASCEND_HOME_PATH="$RUN/cann-memfabric"
export SGLANG_HOST_IP="$host"

# ---- KV 传输：mooncake + memfabric ----
export SGLANG_MOONCAKE_TRANSFER_ENGINE=tent MF_PROTOCOL=device_urma
export SGLANG_TENT_CONFIG_OVERRIDE='{"log_level":"info","metrics":{"enabled":false},"transports":{"rdma":{"enable":false},"tcp":{"enable":false},"nvlink":{"enable":false},"ascend_direct":{"enable":false},"memfabric":{"enable":true}}}'
mf_dir=$(python3 -c 'from importlib.metadata import distribution; print(distribution("memfabric_hybrid").locate_file("memfabric_hybrid/lib"))' 2>/dev/null || true)
[[ -n ${mf_dir} && -r "$mf_dir/libmf_smem.so" ]] && export LD_LIBRARY_PATH="$mf_dir${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"

# ---- 运行时开关 ----
unset ASCEND_LAUNCH_BLOCKING
export SGLANG_NPU_PROFILING=0 SGLANG_OPT_FUSE_MHC_POST_PRE=0
export SGLANG_ENABLE_JIT_DEEPGEMM=False SGLANG_OPT_DEEPGEMM_HC_PRENORM=False
export SGLANG_OPT_USE_TILELANG_MHC_PRE=False SGLANG_OPT_USE_TILELANG_MHC_POST=False
export HCCL_BUFFSIZE=1024 DEEPEP_HCCL_BUFFSIZE=1024
export TORCHDYNAMO_DISABLE=1 TASK_QUEUE_ENABLE=0 PYTHONUNBUFFERED=1
# 可选（待验证）：export SGLANG_SET_CPU_AFFINITY=1

args=(
    --model-path "$MODEL" --served-model-name GLM-5.3-Flash
    --quantization modelslim --load-format auto --trust-remote-code
    --device npu --attention-backend ascend
    --tp-size 8 --pp-size 1 --attn-dp-size 1 --ep-size 8 --nnodes 1
    --moe-a2a-backend ascend_ops --speculative-moe-a2a-backend ascend_ops
    --moe-ascend-ops-config "$moe_cfg"
    --disaggregation-mode "$role" --disaggregation-bootstrap-port 19003
    --disaggregation-transfer-backend mooncake
    --context-length 133120 --chunked-prefill-size "$chunk" --max-prefill-tokens "$chunk"
    --mem-fraction-static "$mem_frac" --page-size 64 --max-running-requests "$max_running"
    --kv-cache-dtype fp8_e4m3
    --speculative-draft-model-path "$MODEL" --speculative-draft-kv-cache-dtype bf16
    --speculative-algorithm NEXTN --speculative-num-steps 4 --speculative-eagle-topk 1 --speculative-num-draft-tokens 5
    --pre-warm-nccl --watchdog-timeout 1200 --cuda-graph-bs-decode "${graph_bs[@]}"
    --enable-metrics --enable-cache-report
    --host "$host" --port "$port"
    "${role_args[@]}"
    --admin-api-key "$(cat "$RUN/.admin-key")"
)

echo "[serve_r6] role=$role host=$host port=$port repo=$SGLANG_REPO"
echo "[serve_r6] moe_cfg=$moe_cfg  max_run=$max_running  mem_frac=$mem_frac"
exec python3 -m sglang.launch_server "${args[@]}" "$@"
```