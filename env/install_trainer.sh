#!/bin/bash
# Install the Megatron+MindSpeed trainer stack into the slime venv (reuse on-box repos; no github).
source /usr/local/Ascend/ascend-toolkit/set_env.sh >/dev/null 2>&1
V=~/slime-rl/venv
C=~/slime-rl/constraints.txt
log(){ echo "[trainer] $(date +%T) $*"; }

log "ray[default]..."
$V/bin/pip install "ray[default]==2.55.1" -c $C --extra-index-url https://download.pytorch.org/whl/cpu 2>&1 | tail -4

log "Megatron-LM (reuse /data/.../LLM/Megatron-LM, --no-deps)..."
$V/bin/pip install -e /data/home/3120235672/LLM/Megatron-LM --no-deps 2>&1 | tail -4

log "MindSpeed (reuse ~/MindSpeed-gitcode, has megatron_adaptor, --no-deps)..."
$V/bin/pip install -e ~/MindSpeed-gitcode --no-deps 2>&1 | tail -4

log "mbridge..."
$V/bin/pip install "mbridge==0.15.1" --no-deps 2>&1 | tail -3

log "slime (editable, --no-deps)..."
$V/bin/pip install -e ~/slime-rl/slime --no-deps 2>&1 | tail -4

log "=== IMPORT CHECKS ==="
$V/bin/python - <<'PY' 2>&1 | tail -20
for name, imp in [
    ("ray", "import ray; print('ray', ray.__version__)"),
    ("megatron.core", "import megatron.core; print('megatron.core OK')"),
    ("mindspeed.megatron_adaptor", "import mindspeed.megatron_adaptor; print('mindspeed adaptor OK')"),
    ("mbridge", "import mbridge; print('mbridge OK')"),
    ("slime", "import slime; print('slime OK')"),
]:
    try:
        exec(imp)
    except Exception as e:
        print(f"FAIL {name}: {type(e).__name__}: {str(e)[:200]}")
PY
log "ALL_DONE"
