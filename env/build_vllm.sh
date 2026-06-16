#!/bin/bash
# Build vLLM 0.20.2 base for the Ascend rollout engine (empty target -> uses box torch_npu 2.10).
# Run detached: nohup bash build_vllm.sh > ~/slime-rl/vllm_install.log 2>&1 &
set -e
cd ~/slime-rl
rm -rf vllm_build_dir && mkdir -p vllm_build_dir && cd vllm_build_dir
echo "[build_vllm] $(date +%T) downloading vllm 0.20.2 sdist from aliyun mirror..."
curl -sL -o vllm.tar.gz "https://mirrors.aliyun.com/pypi/packages/cd/23/4a5dc23600be07407835e404d06a2fcd587c8dcaebeab314b5c3593509ce/vllm-0.20.2.tar.gz"
ls -la vllm.tar.gz
tar xzf vllm.tar.gz
cd vllm-0.20.2
echo "[build_vllm] $(date +%T) sourcing CANN set_env..."
source /usr/local/Ascend/ascend-toolkit/set_env.sh >/dev/null 2>&1
echo "[build_vllm] $(date +%T) building vllm (VLLM_TARGET_DEVICE=empty, --no-deps --no-build-isolation)..."
VLLM_TARGET_DEVICE=empty ~/slime-rl/venv/bin/pip install . --no-deps --no-build-isolation
echo "[build_vllm] $(date +%T) VLLM_INSTALL_DONE rc=$?"
~/slime-rl/venv/bin/python -c "import vllm; print('vllm', vllm.__version__)"
~/slime-rl/venv/bin/python -c "import vllm, vllm_ascend; print('vllm + vllm_ascend OK')"
echo "[build_vllm] $(date +%T) ALL_DONE"
