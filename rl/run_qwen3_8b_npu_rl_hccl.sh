#!/bin/bash
# Disaggregated 4+4 GRPO on NPU, NO-DISK in-memory HCCL weight-sync, optimized throughput.
#   rollout: vLLM TP=4 + ACL graph (FULL_DECODE_ONLY, ~7.4x) on NPUs 0-3
#   train  : Megatron TP=2 DP=2 on NPUs 4-7
#   weight : trainer rank0 -> 4 vLLM workers, HCCL broadcast in NPU memory (no disk)
#   batch  : rollout-batch-size 16 x n-samples 16 = global-batch 256
# rl_loop_hccl.py overlaps generate(step+1) with train(step) = fully-async.
set -e
source /usr/local/Ascend/ascend-toolkit/set_env.sh >/dev/null 2>&1
source /usr/local/Ascend/nnal/atb/set_env.sh >/dev/null 2>&1

W=/data/home/3120235672/home/slime-rl
export PATH=$W/venv/bin:$PATH
export PYTHONPATH=$W/Megatron-LM:$W/slime:$W:$PYTHONPATH

# ---- NPU/HCCL throughput tuning (shared) ----
[ -f /usr/lib/aarch64-linux-gnu/libjemalloc.so.2 ] && export LD_PRELOAD=/usr/lib/aarch64-linux-gnu/libjemalloc.so.2:$LD_PRELOAD
export PYTORCH_NPU_ALLOC_CONF=expandable_segments:True
export HCCL_OP_EXPANSION_MODE=AIV
export HCCL_BUFFERSIZE=1024
export HCCL_INTRA_ROCE_ENABLE=1
export HCCL_INTRA_PCIE_ENABLE=0
export CPU_AFFINITY_CONF=1
export VLLM_ASCEND_ENABLE_NZ=1
export VLLM_WORKER_MULTIPROC_METHOD=spawn   # TP>1 vLLM on Ascend needs spawn (fork breaks OpenMP)
export TORCHDYNAMO_DISABLE=1
export HCCL_CONNECT_TIMEOUT=7200
export RAY_EXPERIMENTAL_NOSET_ASCEND_RT_VISIBLE_DEVICES=1
export PYTHONUNBUFFERED=1
export CUDA_DEVICE_MAX_CONNECTIONS=1
export TRITON_CACHE_DIR=/tmp/tc_qwen3_8b_npu
# CRITICAL split: training side MUST keep TASK_QUEUE_ENABLE=0 (precision). VLLMEngine.__init__
# force-sets it =1 for the vLLM process + its spawned workers (inference only).
export TASK_QUEUE_ENABLE=0

export ASCEND_RT_VISIBLE_DEVICES=4,5,6,7          # TRAIN cards; VLLMEngine grabs 0-3 itself
export RL_BASE_HF=/data/home/3120235672/models/Qwen/Qwen3-8B
export RL_DATA_JSONL=$W/data/dapo-math-17k/dapo-math-17k.jsonl
export RL_VLLM_NPUS=0,1,2,3
export RL_VLLM_TP=4
export RL_VLLM_MAXLEN=4096
export RL_VLLM_MAXSEQS=128

cd $W/slime
source scripts/models/qwen3-8B.sh

ARGS=(
  --actor-num-nodes 1 --actor-num-gpus-per-node 4 --distributed-backend nccl
  --hf-checkpoint $RL_BASE_HF --ref-load $W/Qwen3-8B_torch_dist
  --load $W/Qwen3-8B_rl_hccl/ --save $W/Qwen3-8B_rl_hccl/ --save-interval 100000
  --rollout-function-path rl_loop_hccl.generate_rollout
  --rollout-num-gpus 0
  --prompt-data $RL_DATA_JSONL --rollout-global-dataset
  --rm-type deepscaler
  --num-rollout ${RL_NUM_ROLLOUT:-200} --rollout-batch-size 16 --n-samples-per-prompt 16 --global-batch-size 256
  --rollout-max-response-len 1536 --rollout-temperature 0.8
  --update-weight-transport nccl
  --tensor-model-parallel-size 2 --sequence-parallel
  --pipeline-model-parallel-size 1 --context-parallel-size 1 --expert-model-parallel-size 1
  --recompute-granularity full --recompute-method uniform --recompute-num-layers 1
  --use-dynamic-batch-size --max-tokens-per-gpu 8192
  --advantage-estimator grpo --use-kl-loss --kl-loss-coef 0.00 --kl-loss-type low_var_kl
  --entropy-coef 0.00 --eps-clip 0.2 --eps-clip-high 0.28
  --optimizer adam --lr 1e-6 --lr-decay-style constant --weight-decay 0.1 --adam-beta1 0.9 --adam-beta2 0.98
  --attention-dropout 0.0 --hidden-dropout 0.0 --accumulate-allreduce-grads-in-fp32
  --attention-softmax-in-fp32 --attention-backend flash --no-gradient-accumulation-fusion --use-flash-attn
)

export MASTER_ADDR=${MASTER_ADDR:-127.0.0.1}
ray stop --force 2>/dev/null || true
pkill -9 -f "VLLM::EngineCore" 2>/dev/null || true
pkill -9 -f "vllm serve" 2>/dev/null || true
sleep 4
ray start --head --node-ip-address ${MASTER_ADDR} --num-gpus 0 --resources "{\"NPU\": 4}" --disable-usage-stats --dashboard-host=0.0.0.0 --dashboard-port=8265

python3 $W/rl_loop_hccl.py ${MODEL_ARGS[@]} "${ARGS[@]}"
