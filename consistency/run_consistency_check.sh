#!/bin/bash
# Train/inference consistency check: vLLM (TP=4, NPU 0-3) generates with per-token logprobs;
# Megatron (TP=2, DP=1, NO sequence-parallel, NPU 4-5) computes train log-probs on the SAME
# tokens with the SAME (just-synced) weights; policy_loss_function dumps both -> analyze offline.
# No SP so the dumped response log-probs are full per-token (not sequence-sharded); 1 rollout.
set -e
source /usr/local/Ascend/ascend-toolkit/set_env.sh >/dev/null 2>&1
source /usr/local/Ascend/nnal/atb/set_env.sh >/dev/null 2>&1

W=/data/home/3120235672/home/slime-rl
export PATH=$W/venv/bin:$PATH
export PYTHONPATH=$W/Megatron-LM:$W/slime:$W:$PYTHONPATH
[ -f /usr/lib/aarch64-linux-gnu/libjemalloc.so.2 ] && export LD_PRELOAD=/usr/lib/aarch64-linux-gnu/libjemalloc.so.2:$LD_PRELOAD
export PYTORCH_NPU_ALLOC_CONF=expandable_segments:True
export HCCL_OP_EXPANSION_MODE=AIV HCCL_BUFFERSIZE=1024 HCCL_INTRA_ROCE_ENABLE=1 HCCL_INTRA_PCIE_ENABLE=0
export CPU_AFFINITY_CONF=1 VLLM_ASCEND_ENABLE_NZ=1 VLLM_WORKER_MULTIPROC_METHOD=spawn
export TORCHDYNAMO_DISABLE=1 HCCL_CONNECT_TIMEOUT=7200 RAY_EXPERIMENTAL_NOSET_ASCEND_RT_VISIBLE_DEVICES=1
export PYTHONUNBUFFERED=1 CUDA_DEVICE_MAX_CONNECTIONS=1 TRITON_CACHE_DIR=/tmp/tc_qwen3_8b_npu
export TASK_QUEUE_ENABLE=0
export ASCEND_RT_VISIBLE_DEVICES=4,5                # actor TP=2 DP=1
export RL_BASE_HF=/data/home/3120235672/models/Qwen/Qwen3-8B
export RL_DATA_JSONL=$W/data/dapo-math-17k/dapo-math-17k.jsonl
export RL_VLLM_NPUS=0,1,2,3 RL_VLLM_TP=4 RL_VLLM_MAXLEN=4096 RL_VLLM_MAXSEQS=64
# --- consistency-check switches ---
export RL_CONSISTENCY=1                              # capture vLLM token_ids + per-token logprobs
export RL_DUMP_CONSISTENCY=$W/consistency_dump.pt    # policy_loss_function dumps (train,infer) logprobs here

cd $W/slime
source scripts/models/qwen3-8B.sh

ARGS=(
  --actor-num-nodes 1 --actor-num-gpus-per-node 2 --distributed-backend nccl
  --hf-checkpoint $RL_BASE_HF --ref-load $W/Qwen3-8B_torch_dist
  --load $W/Qwen3-8B_cc/ --save $W/Qwen3-8B_cc/ --save-interval 100000
  --rollout-function-path rl_loop_hccl.generate_rollout
  --rollout-num-gpus 0
  --prompt-data $RL_DATA_JSONL --rollout-global-dataset
  --rm-type deepscaler
  --num-rollout 1 --rollout-batch-size 4 --n-samples-per-prompt 4 --global-batch-size 16
  --rollout-max-response-len 1024 --rollout-temperature 0.8
  --use-rollout-logprobs
  --update-weight-transport nccl
  --tensor-model-parallel-size 2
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
rm -f $RL_DUMP_CONSISTENCY
ray start --head --node-ip-address ${MASTER_ADDR} --num-gpus 0 --resources "{\"NPU\": 2}" --disable-usage-stats --dashboard-host=0.0.0.0 --dashboard-port=8265

python3 $W/rl_loop_hccl.py ${MODEL_ARGS[@]} "${ARGS[@]}"
