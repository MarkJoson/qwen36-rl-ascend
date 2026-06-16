#!/bin/bash
# Convert Qwen3-8B HF -> Megatron torch_dist. Import mindspeed.megatron_adaptor FIRST
# so megatron's TransformerEngine extension is replaced by torch_npu (no real TE on NPU).
source /usr/local/Ascend/ascend-toolkit/set_env.sh >/dev/null 2>&1
cd ~/slime-rl/slime || exit 2
source scripts/models/qwen3-8B.sh
export PYTHONPATH=/data/home/3120235672/home/slime-rl/Megatron-LM:$PYTHONPATH
export ASCEND_RT_VISIBLE_DEVICES=1   # NPU 0 is busy serving vLLM; use a free card
# single-process distributed env for Megatron init on NPU (HCCL backend)
export MASTER_ADDR=127.0.0.1 MASTER_PORT=29511 RANK=0 WORLD_SIZE=1 LOCAL_RANK=0
echo "[convert] $(date +%T) starting (adaptor-first, hccl)..."
~/slime-rl/venv/bin/python -c "
import mindspeed.megatron_adaptor  # patch megatron for NPU before convert imports it
import sys, runpy
sys.argv = ['tools/convert_hf_to_torch_dist.py'] + sys.argv[1:]
runpy.run_path('tools/convert_hf_to_torch_dist.py', run_name='__main__')
" "${MODEL_ARGS[@]}" \
    --hf-checkpoint /data/home/3120235672/models/Qwen/Qwen3-8B \
    --save /data/home/3120235672/home/slime-rl/Qwen3-8B_torch_dist
echo "[convert] $(date +%T) CONVERT_DONE rc=$?"
ls /data/home/3120235672/home/slime-rl/Qwen3-8B_torch_dist 2>/dev/null | head
echo "[convert] $(date +%T) ALL_DONE"
