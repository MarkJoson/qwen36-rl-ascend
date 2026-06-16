#!/bin/bash
# Install vLLM's pure-Python runtime deps that --no-deps skipped (cbor2, blake3, gguf, ...).
# torch/torch-npu pinned via constraints so nothing upgrades them. Run detached.
source /usr/local/Ascend/ascend-toolkit/set_env.sh >/dev/null 2>&1
cd ~/slime-rl/vllm_build_dir/vllm-0.20.2 || exit 2
echo "[deps] $(date +%T) installing vllm common deps (torch pinned to 2.10)..."
~/slime-rl/venv/bin/pip install -r requirements/common.txt \
  -c ~/slime-rl/constraints.txt \
  --extra-index-url https://download.pytorch.org/whl/cpu
echo "[deps] $(date +%T) DEPS_DONE rc=$?"
~/slime-rl/venv/bin/python -c "import cbor2, vllm; print('vllm import OK', vllm.__version__)" 2>&1 | tail -3
echo "[deps] $(date +%T) ALL_DONE"
