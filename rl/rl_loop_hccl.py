#!/usr/bin/env python3
"""Closed-loop GRPO on NPU with IN-MEMORY HCCL weight-sync (NO DISK) — goal criterion #3.

Reuses slime's proven train actor + a RolloutManager (for sample->train-data conversion) and
the proven VLLMEngine (scripts/vllm_hccl_engine.py) for BOTH generation and the in-memory
HCCL weight push. Loop = generate(vLLM) -> reward -> train(Megatron) -> update_weights(HCCL
broadcast trainer->vLLM) -> repeat; logs mean_reward each step (the convergence curve).

Weight-sync path (all proven): actor.update_weights() -> UpdateWeightFromDistributed
(TP all-gather + Megatron->HF convert + broadcast on rank0; patched nccl->hccl) ->
VLLMEngine.update_weights_from_distributed -> worker dist.broadcast(recv,src=0) +
model.load_weights. The 2-rank {trainer rank0, vLLM} group is exactly end_to_end_xfer_test.

Launch: scripts/run_qwen3_8b_npu_rl_hccl.sh (sets the slime args + NPU env).
STATUS: integration scaffold — every primitive is proven (HCCL bcast, worker-ext collective_rpc,
1.2GB transfer-into-live-model, the nccl->hccl patch, engine alignment); this ties them into the
live loop and needs on-NPU debugging of the actor<->engine connection + data plumbing.
"""
import os

import ray

from slime.utils.arguments import parse_args
from slime.ray.placement_group import create_placement_groups, create_rollout_manager, create_training_models
from slime.utils.types import Sample
from slime.rollout.rm_hub.math_utils import extract_answer, grade_answer_mathd, grade_answer_sympy
from slime.rollout.base_types import RolloutFnTrainOutput


def _math_reward(resp, label):
    """Lenient rule-based math reward — grades the answer WITHOUT requiring a </think> tag
    (deepscaler does, but Qwen3 with thinking off answers directly). Accepts 'Answer: X'
    (the dapo-math prompt format) or \\boxed{X}."""
    import re

    sol = resp.split("</think>")[-1] if "</think>" in resp else resp
    cand = None
    m = re.findall(r"(?im)Answer:\s*\$?\\?\(?\s*([^\n$]+?)\s*\)?\$?\s*$", sol)
    if m:
        cand = m[-1].strip().rstrip(".")
    elif "\\boxed" in sol:
        cand = extract_answer(sol)
    if not cand:
        return 0.0
    gt = str(label)
    try:
        return 1.0 if (grade_answer_mathd(cand, gt) or grade_answer_sympy(cand, gt)) else 0.0
    except Exception:
        return 1.0 if cand.strip() == gt.strip() else 0.0
from vllm_hccl_engine import _build_vllm_engine_actor

VLLMEngine = _build_vllm_engine_actor()

# Module-global engine handle so the slime --rollout-function-path callable can reach it
# without threading it through slime's RolloutManager.
_ENGINE = None


def generate_rollout(args, rollout_id, data_source, evaluation=False):
    """slime rollout fn: generate via the in-process VLLMEngine + deepscaler reward."""
    import json
    from transformers import AutoTokenizer

    # runs INSIDE the RolloutManager actor -> fetch the engine via Ray's named registry.
    engine = ray.get_actor("vllm_engine")
    if not hasattr(generate_rollout, "tok"):
        generate_rollout.tok = AutoTokenizer.from_pretrained(os.environ["RL_BASE_HF"], trust_remote_code=True)
        generate_rollout.rows = [json.loads(l) for l in open(os.environ["RL_DATA_JSONL"])]
    tok, rows = generate_rollout.tok, generate_rollout.rows

    bs, n = args.rollout_batch_size, args.n_samples_per_prompt
    start = (rollout_id * bs) % max(1, len(rows) - bs)
    prompts, metas = [], []
    for g in range(bs):
        rec = rows[(start + g) % len(rows)]
        msgs = rec.get("prompt") or rec.get("question")
        if isinstance(msgs, str):
            msgs = [{"role": "user", "content": msgs}]
        try:  # thinking OFF: Qwen3 answers directly+concisely (its <think> rambles past any max_tokens)
            text = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False)
        except TypeError:
            text = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        prompts.append(text)
        metas.append((text, rec.get("label") or rec.get("answer")))

    consistency = os.environ.get("RL_CONSISTENCY", "0") == "1"
    sp = {"n": n, "max_tokens": args.rollout_max_response_len, "temperature": args.rollout_temperature}
    if consistency:  # capture vLLM token_ids + per-token logprobs for the train/infer consistency check
        gen = ray.get(engine.generate_with_logprobs.remote(prompts, sp))
    else:
        gen = ray.get(engine.generate.remote(prompts, sp))  # list[bs] of list[n] texts

    groups, rewards = [], []
    for g, (text, label) in enumerate(metas):
        prompt_ids = tok(text, add_special_tokens=False)["input_ids"]
        grp = []
        for j, item in enumerate(gen[g]):
            if consistency:
                resp, rid, rlp = item["text"], item["token_ids"], item["logprobs"]  # vLLM's own ids
            else:
                resp, rid, rlp = item, tok(item, add_special_tokens=False)["input_ids"], None
            s = Sample(index=g * n + j, group_index=g, prompt=text, response=resp, label=label,
                       tokens=prompt_ids + rid, response_length=len(rid),
                       loss_mask=[1] * len(rid), status=Sample.Status.COMPLETED)
            s.rollout_id = rollout_id * (bs * n) + g * n + j  # unique per sample (GRPO: each is a rollout)
            if rlp is not None:
                s.rollout_log_probs = rlp  # inference-engine per-token log-probs (aligned to rid)
            try:
                s.reward = float(_math_reward(resp, label))
            except Exception:
                s.reward = 0.0
            rewards.append(s.reward)
            grp.append(s)
        groups.append(grp)
    mean_r = sum(rewards) / max(1, len(rewards))
    print(f"[rl_loop] rollout {rollout_id}: mean_reward={mean_r:.4f}", flush=True)
    return RolloutFnTrainOutput(samples=groups, metrics={"rollout/mean_reward": mean_r})


def main():
    global _ENGINE
    args = parse_args()
    ray.init(address="auto")
    pgs = create_placement_groups(args)
    # in-process vLLM engine on NPU 0 (worker ext = HCCLWeightUpdater); generation + HCCL sync.
    # Disaggregated 4+4: vLLM (TP=4, ACL graph) on NPUs 0-3; Megatron train (TP=2,DP=2) on 4-7.
    vllm_npus = os.environ.get("RL_VLLM_NPUS", "0,1,2,3")
    vllm_tp = int(os.environ.get("RL_VLLM_TP", "4"))
    _ENGINE = VLLMEngine.options(name="vllm_engine").remote(
        args, rank_offset=1, npu_ids=vllm_npus, tp=vllm_tp,
        max_model_len=int(os.environ.get("RL_VLLM_MAXLEN", "4096")),
        max_num_seqs=int(os.environ.get("RL_VLLM_MAXSEQS", "128")), graph=True)
    ray.get(_ENGINE.ready.remote())

    rollout_manager, _ = create_rollout_manager(args, pgs["rollout"])
    # inject our engine; gpu_count=tp so the HCCL weight group is trainer rank0 + tp vLLM workers.
    ray.get(rollout_manager.set_external_engine.remote(_ENGINE, vllm_tp))

    actor_model, _ = create_training_models(args, pgs, rollout_manager)
    actor_model.update_weights()  # initial in-memory sync trainer -> vLLM

    # FULLY ASYNC: overlap generate(step+1) on the rollout NPUs (0-3) with train(step) on the
    # train NPUs (4-7). The weight sync runs only after BOTH finish (no generate is in flight),
    # so there's no weight-update/generation race; rollouts are ~1 step off-policy (standard async).
    gen_future = rollout_manager.generate.remote(args.start_rollout_id)
    for rollout_id in range(args.start_rollout_id, args.num_rollout):
        data_ref = ray.get(gen_future)                       # rollout `rollout_id` ready
        train_refs = actor_model.async_train(rollout_id, data_ref)  # fire train (async, NPUs 4-7)
        if rollout_id + 1 < args.num_rollout:
            gen_future = rollout_manager.generate.remote(rollout_id + 1)  # concurrent gen (NPUs 0-3)
            ray.get(gen_future)                              # finish gen before sync (overlaps train)
        ray.get(train_refs)                                  # finish train
        actor_model.update_weights()                         # in-memory HCCL sync (vLLM idle now)
    print("[rl_loop] done", flush=True)


if __name__ == "__main__":
    main()
