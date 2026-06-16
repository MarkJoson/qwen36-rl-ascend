#!/bin/bash
# Closed-loop GRPO on NPU for goal criterion #3 (reward convergence) — the REAL loop, not
# debug-train-only. slime native train.py: generate (vLLM, scripts/vllm_rollout.py) -> train
# (Megatron, proven, ~20% MFU) -> update_weights (disk: saves HF) -> restart vLLM from that HF
# -> generate again. mean_reward is logged each step (the convergence curve).
#
# Architecture (see scripts/vllm_rollout.py):
#   --rollout-num-gpus 0          -> slime launches NO SGLang engines (no sglang runtime dep)
#   --update-weight-transport disk-> update_weights() just writes HF to weight_v{N}/ (engine
#                                    loop is empty -> no-op); the rollout fn restarts vLLM from it
#   --rollout-function-path       -> our vLLM OpenAI-API generator + deepscaler reward
#
# STATUS: SCAFFOLD — training (#2/#4) is proven; this non-debug rollout+disk-restart loop is
# NOT yet verified end-to-end on NPU. Expect to iterate on: RolloutManager init with 0 engines,
# data_source creation, and the vLLM restart orchestration. vLLM must already be serving on NPU 0.
set -e
source /usr/local/Ascend/ascend-toolkit/set_env.sh >/dev/null 2>&1
source /usr/local/Ascend/nnal/atb/set_env.sh >/dev/null 2>&1

W=/data/home/3120235672/home/slime-rl
export PATH=$W/venv/bin:$PATH
export PYTHONPATH=$W/Megatron-LM:$W/slime:$W:$PYTHONPATH   # $W so `vllm_rollout` is importable
export ASCEND_RT_VISIBLE_DEVICES=4,5,6,7                    # train on 4-7; vLLM serves on NPU 0
export NUM_NPUS=4
export TASK_QUEUE_ENABLE=0
export TORCHDYNAMO_DISABLE=1
export HCCL_CONNECT_TIMEOUT=7200
export RAY_EXPERIMENTAL_NOSET_ASCEND_RT_VISIBLE_DEVICES=1
export PYTORCH_NPU_ALLOC_CONF=expandable_segments:True
export PYTHONUNBUFFERED=1
export TRITON_CACHE_DIR=/tmp/tc_qwen3_8b_npu

# env read by scripts/vllm_rollout.py
export RL_BASE_HF=/data/home/3120235672/models/Qwen/Qwen3-8B
export RL_DATA_JSONL=$W/data/dapo-math-17k/dapo-math-17k.jsonl
export RL_VLLM_NPU=0
export VLLM_BASE_URL=http://127.0.0.1:8000
export VLLM_MODEL_NAME=qwen3-8b

cd $W/slime
source scripts/models/qwen3-8B.sh

CKPT_ARGS=(
   --hf-checkpoint $RL_BASE_HF
   --ref-load $W/Qwen3-8B_torch_dist
   --load $W/Qwen3-8B_rl/
   --save $W/Qwen3-8B_rl/
   --save-interval 1000
)
ROLLOUT_ARGS=(
   --rollout-function-path vllm_rollout.generate_rollout
   --rollout-num-gpus 0
   --prompt-data $RL_DATA_JSONL
   --rollout-global-dataset
   --rm-type deepscaler
   --num-rollout 8
   --rollout-batch-size 8
   --n-samples-per-prompt 8
   --global-batch-size 64
   --rollout-max-response-len 1024
   --rollout-temperature 1.0
)
WEIGHT_SYNC_ARGS=(
   --update-weight-transport disk
   --update-weight-disk-dir $W/rl_weights
)
PERF_ARGS=(
   --tensor-model-parallel-size 2 --sequence-parallel
   --pipeline-model-parallel-size 1 --context-parallel-size 1 --expert-model-parallel-size 1
   --recompute-granularity full --recompute-method uniform --recompute-num-layers 1
   --use-dynamic-batch-size --max-tokens-per-gpu 8192
)
GRPO_ARGS=( --advantage-estimator grpo --use-kl-loss --kl-loss-coef 0.00 --kl-loss-type low_var_kl --entropy-coef 0.00 --eps-clip 0.2 --eps-clip-high 0.28 )
OPT_ARGS=( --optimizer adam --lr 1e-6 --lr-decay-style constant --weight-decay 0.1 --adam-beta1 0.9 --adam-beta2 0.98 )
MISC_ARGS=( --attention-dropout 0.0 --hidden-dropout 0.0 --accumulate-allreduce-grads-in-fp32 --attention-softmax-in-fp32 --attention-backend flash --no-gradient-accumulation-fusion --use-flash-attn )

export MASTER_ADDR=${MASTER_ADDR:-127.0.0.1}
ray stop --force 2>/dev/null || true; sleep 2
ray start --head --node-ip-address ${MASTER_ADDR} --num-gpus 0 --resources "{\"NPU\": ${NUM_NPUS}}" --disable-usage-stats --dashboard-host=0.0.0.0 --dashboard-port=8265

RUNTIME_ENV_JSON="{\"env_vars\": {\"PYTHONPATH\": \"${W}/Megatron-LM:${W}/slime:${W}\", \"TASK_QUEUE_ENABLE\": \"0\", \"TORCHDYNAMO_DISABLE\": \"1\", \"CUDA_DEVICE_MAX_CONNECTIONS\": \"1\", \"RAY_EXPERIMENTAL_NOSET_ASCEND_RT_VISIBLE_DEVICES\": \"1\", \"ASCEND_RT_VISIBLE_DEVICES\": \"4,5,6,7\", \"RL_BASE_HF\": \"${RL_BASE_HF}\", \"RL_DATA_JSONL\": \"${RL_DATA_JSONL}\", \"RL_VLLM_NPU\": \"0\", \"VLLM_BASE_URL\": \"${VLLM_BASE_URL}\", \"VLLM_MODEL_NAME\": \"${VLLM_MODEL_NAME}\"}}"

ray job submit --address="http://127.0.0.1:8265" --runtime-env-json="${RUNTIME_ENV_JSON}" \
   -- python3 train.py \
   --actor-num-nodes 1 --actor-num-gpus-per-node ${NUM_NPUS} \
   --distributed-backend nccl \
   ${MODEL_ARGS[@]} ${CKPT_ARGS[@]} ${ROLLOUT_ARGS[@]} ${WEIGHT_SYNC_ARGS[@]} ${OPT_ARGS[@]} ${GRPO_ARGS[@]} ${PERF_ARGS[@]} ${MISC_ARGS[@]}
