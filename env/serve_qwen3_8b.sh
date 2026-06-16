#!/bin/bash
# Smoke-serve Qwen3-8B (standard dense, non-GDN) on vLLM-Ascend NPU.
# Run detached: setsid bash serve_qwen3_8b.sh > ~/slime-rl/serve.log 2>&1 < /dev/null &
source /usr/local/Ascend/ascend-toolkit/set_env.sh >/dev/null 2>&1
source /usr/local/Ascend/nnal/atb/set_env.sh >/dev/null 2>&1
export ASCEND_RT_VISIBLE_DEVICES=0
export VLLM_USE_V1=1
echo "[serve] $(date +%T) starting vllm serve Qwen3-8B on NPU 0 ..."
exec ~/slime-rl/venv/bin/vllm serve /data/home/3120235672/models/Qwen/Qwen3-8B \
  --tensor-parallel-size 1 \
  --port 8000 \
  --max-model-len 4096 \
  --enforce-eager \
  --served-model-name qwen3-8b \
  --trust-remote-code
