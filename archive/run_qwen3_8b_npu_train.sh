#!/bin/bash
# Launch slime GRPO TRAINING ONLY on NPU (rollout phase decoupled via --debug-train-only +
# --load-debug-rollout-data) to (a) prove Math-RL training launches on NPU and (b) measure
# training-phase MFU. Requires the converted ref ckpt (scripts/convert_qwen3_8b.sh) and a
# debug rollout-data dump (scripts/gen_rollout_data.py -> .../rollout_data/{rollout_id}.pt).
set -e
source /usr/local/Ascend/ascend-toolkit/set_env.sh >/dev/null 2>&1
source /usr/local/Ascend/nnal/atb/set_env.sh >/dev/null 2>&1

W=/data/home/3120235672/home/slime-rl
export PATH=$W/venv/bin:$PATH   # use the slime venv's ray/python3
export PYTHONPATH=$W/Megatron-LM:$W/slime:$PYTHONPATH
export ASCEND_RT_VISIBLE_DEVICES=${ASCEND_RT_VISIBLE_DEVICES:-4,5,6,7}   # NPU 0 serves vLLM; train on free cards
export NUM_NPUS=$(echo $ASCEND_RT_VISIBLE_DEVICES | tr ',' '\n' | wc -l)
# NPU runtime knobs (from the validated SFT env)
export TASK_QUEUE_ENABLE=0
export TORCHDYNAMO_DISABLE=1   # torch.compile/inductor unsupported on Ascend -> run eager
export HCCL_CONNECT_TIMEOUT=7200
export RAY_EXPERIMENTAL_NOSET_ASCEND_RT_VISIBLE_DEVICES=1
export PYTORCH_NPU_ALLOC_CONF=expandable_segments:True
export PYTHONUNBUFFERED=1
export TRITON_CACHE_DIR=/tmp/tc_qwen3_8b_npu   # persistent: reuse first-step kernel compile across re-runs

cd $W/slime
source scripts/models/qwen3-8B.sh

CKPT_ARGS=(
   --hf-checkpoint /data/home/3120235672/models/Qwen/Qwen3-8B
   --ref-load $W/Qwen3-8B_torch_dist
   --load $W/Qwen3-8B_slime/
   --save $W/Qwen3-8B_slime/
   --save-interval 200
)
# Decouple rollout: replay a saved rollout dump (skip_sglang + debug_train_only auto-set).
ROLLOUT_ARGS=(
   --debug-train-only
   --load-debug-rollout-data $W/rollout_data/{rollout_id}.pt
   --rm-type deepscaler
   --num-rollout 2
   --rollout-batch-size 4
   --n-samples-per-prompt 4
   --global-batch-size 16
)
PERF_ARGS=(
   --tensor-model-parallel-size 2
   --sequence-parallel
   --pipeline-model-parallel-size 1
   --context-parallel-size 1
   --expert-model-parallel-size 1
   --recompute-granularity full
   --recompute-method uniform
   --recompute-num-layers 1
   --use-dynamic-batch-size
   --max-tokens-per-gpu 9216
)
GRPO_ARGS=( --advantage-estimator grpo --use-kl-loss --kl-loss-coef 0.00 --kl-loss-type low_var_kl --entropy-coef 0.00 --eps-clip 0.2 --eps-clip-high 0.28 )
OPT_ARGS=( --optimizer adam --lr 1e-6 --lr-decay-style constant --weight-decay 0.1 --adam-beta1 0.9 --adam-beta2 0.98 )
MISC_ARGS=( --attention-dropout 0.0 --hidden-dropout 0.0 --accumulate-allreduce-grads-in-fp32 --attention-softmax-in-fp32 --attention-backend flash --no-gradient-accumulation-fusion --use-flash-attn )

export MASTER_ADDR=${MASTER_ADDR:-127.0.0.1}
ray stop --force 2>/dev/null || true; sleep 2
ray start --head --node-ip-address ${MASTER_ADDR} --num-gpus 0 --resources "{\"NPU\": ${NUM_NPUS}}" --disable-usage-stats --dashboard-host=0.0.0.0 --dashboard-port=8265

RUNTIME_ENV_JSON="{\"env_vars\": {\"PYTHONPATH\": \"${W}/Megatron-LM:${W}/slime\", \"TASK_QUEUE_ENABLE\": \"0\", \"TORCHDYNAMO_DISABLE\": \"1\", \"CUDA_DEVICE_MAX_CONNECTIONS\": \"1\", \"RAY_EXPERIMENTAL_NOSET_ASCEND_RT_VISIBLE_DEVICES\": \"1\", \"ASCEND_RT_VISIBLE_DEVICES\": \"${ASCEND_RT_VISIBLE_DEVICES}\"}}"

ray job submit --address="http://127.0.0.1:8265" --runtime-env-json="${RUNTIME_ENV_JSON}" \
   -- python3 train.py \
   --actor-num-nodes 1 --actor-num-gpus-per-node ${NUM_NPUS} \
   --distributed-backend nccl \
   ${MODEL_ARGS[@]} ${CKPT_ARGS[@]} ${ROLLOUT_ARGS[@]} ${OPT_ARGS[@]} ${GRPO_ARGS[@]} ${PERF_ARGS[@]} ${MISC_ARGS[@]}
