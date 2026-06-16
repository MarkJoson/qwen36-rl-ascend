#!/usr/bin/env python3
"""Closed-loop vLLM rollout for slime on Ascend (goal criterion #3: reward convergence).

slime's native train loop (train.py) is: generate -> train -> update_weights, repeat.
We plug into the two integration points without touching slime's SGLang-coupled engine path:

  * GENERATE  -> this module via `--rollout-function-path scripts.vllm_rollout.generate_rollout`.
                 Pulls dapo-math prompts, generates n_samples via the vLLM-Ascend OpenAI server
                 (already proven by gen_rollout_data.py), scores with the deepscaler rule-based
                 math reward, returns grouped Samples. Mean reward is logged each step -> the
                 convergence curve.
  * WEIGHTS   -> run with `--rollout-num-gpus 0` (no SGLang engines launched) and
                 `--update-weight-transport disk`. slime's UpdateWeightFromDisk.update_weights()
                 then just saves an HF checkpoint to `<update_weight_disk_dir>/weight_v{N}` each
                 step (the engine.update_weights_from_disk loop is empty -> no-op). At the start
                 of the next rollout we restart the vLLM server from that fresh HF dir, so the
                 next generation uses the updated policy. This is the disk path that ports to
                 Ascend (CUDA-IPC / NCCL push do not). Restart is ~90s/step but uses only the
                 PROVEN serve path.

STATUS: generation + reward are proven; the disk-restart weight-sync (restart_vllm_from_latest)
is implemented straightforwardly but NOT yet verified end-to-end on NPU — that is the remaining
work for #3. Launch via scripts/run_qwen3_8b_npu_rl.sh.
"""
from __future__ import annotations

import glob
import json
import logging
import os
import re
import shutil
import subprocess
import time

import requests

from slime.rollout.base_types import RolloutFnTrainOutput
from slime.rollout.rm_hub.deepscaler import get_deepscaler_rule_based_reward
from slime.utils.types import Sample

logger = logging.getLogger(__name__)

VLLM_BASE = os.environ.get("VLLM_BASE_URL", "http://127.0.0.1:8000")
VLLM_MODEL = os.environ.get("VLLM_MODEL_NAME", "qwen3-8b")
# Static config read from env so this module stays a pure slime rollout fn.
BASE_HF = os.environ["RL_BASE_HF"]                       # original HF ckpt (tokenizer source)
VLLM_NPU = os.environ.get("RL_VLLM_NPU", "0")            # NPU id the vLLM server runs on
DATA_JSONL = os.environ["RL_DATA_JSONL"]                 # dapo-math jsonl


def _tokenizer():
    from transformers import AutoTokenizer

    if not hasattr(_tokenizer, "tok"):
        _tokenizer.tok = AutoTokenizer.from_pretrained(BASE_HF, trust_remote_code=True)
    return _tokenizer.tok


def _wait_healthy(timeout=300):
    deadline = time.time() + timeout
    while time.time() < deadline:
        try:
            if requests.get(f"{VLLM_BASE}/health", timeout=5).status_code == 200:
                return True
        except requests.RequestException:
            pass
        time.sleep(3)
    raise RuntimeError("vLLM server did not become healthy in time")


def restart_vllm_from_latest(args) -> None:
    """Restart the vLLM server from the newest HF weight dir slime saved (disk weight-sync)."""
    disk_dir = args.update_weight_disk_dir
    versions = sorted(
        glob.glob(os.path.join(disk_dir, "weight_v*")),
        key=lambda p: int(re.search(r"weight_v(\d+)", p).group(1)),
    )
    if not versions:
        logger.info("[vllm_rollout] no saved weights yet; keep serving base model")
        return
    latest = versions[-1]
    # vLLM needs tokenizer + generation config alongside the safetensors.
    for fn in os.listdir(BASE_HF):
        if fn.startswith("tokenizer") or fn in ("special_tokens_map.json", "generation_config.json", "vocab.json", "merges.txt"):
            dst = os.path.join(latest, fn)
            if not os.path.exists(dst):
                shutil.copy2(os.path.join(BASE_HF, fn), dst)
    logger.info(f"[vllm_rollout] restarting vLLM from {latest}")
    subprocess.run(["pkill", "-f", "vllm serve"], check=False)
    time.sleep(8)
    env = dict(os.environ, ASCEND_RT_VISIBLE_DEVICES=VLLM_NPU)
    subprocess.Popen(
        ["vllm", "serve", latest, "--served-model-name", VLLM_MODEL,
         "--port", "8000", "--tensor-parallel-size", "1", "--enforce-eager"],
        env=env, stdout=open("/tmp/vllm_rl.log", "a"), stderr=subprocess.STDOUT,
    )
    _wait_healthy()


def _gen(prompt_text, n, max_tokens, temperature):
    r = requests.post(f"{VLLM_BASE}/v1/completions",
                      json={"model": VLLM_MODEL, "prompt": prompt_text, "n": n,
                            "max_tokens": max_tokens, "temperature": temperature},
                      timeout=1200)
    r.raise_for_status()
    return [c["text"] for c in r.json()["choices"]]


def _load_prompts():
    if not hasattr(_load_prompts, "rows"):
        _load_prompts.rows = [json.loads(l) for l in open(DATA_JSONL)]
    return _load_prompts.rows


def generate_rollout(args, rollout_id, data_source):
    """slime --rollout-function-path entrypoint. Returns grouped Samples + mean-reward metric."""
    if rollout_id > 0:
        restart_vllm_from_latest(args)   # policy from the previous train step

    tok = _tokenizer()
    rows = _load_prompts()
    bs = args.rollout_batch_size
    n = args.n_samples_per_prompt
    start = (rollout_id * bs) % max(1, len(rows) - bs)

    groups: list[list[Sample]] = []
    all_rewards = []
    for g in range(bs):
        rec = rows[(start + g) % len(rows)]
        prompt_msgs = rec.get("prompt") or rec.get("question") or rec.get("input")
        if isinstance(prompt_msgs, str):
            prompt_msgs = [{"role": "user", "content": prompt_msgs}]
        label = rec.get("label") or rec.get("answer") or rec.get("ground_truth")
        prompt_text = tok.apply_chat_template(prompt_msgs, tokenize=False, add_generation_prompt=True)
        prompt_ids = tok(prompt_text, add_special_tokens=False)["input_ids"]
        responses = _gen(prompt_text, n, args.rollout_max_response_len, args.rollout_temperature)
        group = []
        for j, resp in enumerate(responses):
            resp_ids = tok(resp, add_special_tokens=False)["input_ids"]
            s = Sample(
                index=g * n + j, group_index=g,
                prompt=prompt_text, response=resp, label=label,
                tokens=prompt_ids + resp_ids,
                response_length=len(resp_ids),
                loss_mask=[1] * len(resp_ids),
                status=Sample.Status.COMPLETED,
            )
            s.rollout_id = rollout_id   # required by _validate_rollout_id_annotated
            try:
                s.reward = float(get_deepscaler_rule_based_reward(resp, label))
            except Exception:
                s.reward = 0.0
            all_rewards.append(s.reward)
            group.append(s)
        groups.append(group)

    mean_reward = sum(all_rewards) / max(1, len(all_rewards))
    logger.info(f"[vllm_rollout] rollout {rollout_id}: mean_reward={mean_reward:.4f} over {len(all_rewards)} samples")
    return RolloutFnTrainOutput(samples=groups, metrics={"rollout/mean_reward": mean_reward})
