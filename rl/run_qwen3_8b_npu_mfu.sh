#!/bin/bash
# Measure TRAINING-phase MFU (goal criterion #4) on NPU with FILLED sequences.
# The first run (run_qwen3_8b_npu_train.sh, short ~256-tok data) proved the GRPO step
# completes on NPU (job succeeded) but logged only ~21 TFLOPS/card = ~6.9% MFU, because
# short sequences let fixed overhead dominate (SFT report §5.3: "sequence length is the
# #1 lever"). This run replays synthetic ~3840-tok sequences (scripts/synth_rollout_data.py,
# same bench_long.json methodology) so the step is compute-bound and MFU is real vs the
# 313 TFLOPS/card 910B3 peak. Decoupled from rollout via --debug-train-only.
set -e
source /usr/local/Ascend/ascend-toolkit/set_env.sh >/dev/null 2>&1
source /usr/local/Ascend/nnal/atb/set_env.sh >/dev/null 2>&1

W=/data/home/3120235672/home/slime-rl
export PATH=$W/venv/bin:$PATH
export PYTHONPATH=$W/Megatron-LM:$W/slime:$PYTHONPATH
export ASCEND_RT_VISIBLE_DEVICES=${ASCEND_RT_VISIBLE_DEVICES:-4,5,6,7}   # NPU 0 serves vLLM
export NUM_NPUS=$(echo $ASCEND_RT_VISIBLE_DEVICES | tr ',' '\n' | wc -l)
export TASK_QUEUE_ENABLE=0
export TORCHDYNAMO_DISABLE=1
export HCCL_CONNECT_TIMEOUT=7200
export RAY_EXPERIMENTAL_NOSET_ASCEND_RT_VISIBLE_DEVICES=1
export PYTORCH_NPU_ALLOC_CONF=expandable_segments:True
export PYTHONUNBUFFERED=1
export TRITON_CACHE_DIR=/tmp/tc_qwen3_8b_npu   # reuse warm kernel cache from the successful run

cd $W/slime
source scripts/models/qwen3-8B.sh

CKPT_ARGS=(
   --hf-checkpoint /data/home/3120235672/models/Qwen/Qwen3-8B
   --ref-load $W/Qwen3-8B_torch_dist
   --load $W/Qwen3-8B_slime_mfu/
   --save $W/Qwen3-8B_slime_mfu/
   --save-interval 1000
)
# Replay FILLED synthetic sequences (16 samples = 2 groups x 8); rollout decoupled.
ROLLOUT_ARGS=(
   --debug-train-only
   --load-debug-rollout-data $W/rollout_data_long/{rollout_id}.pt
   --rm-type deepscaler
   --num-rollout 2
   --rollout-batch-size 2
   --n-samples-per-prompt 8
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
   --max-tokens-per-gpu 8192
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
