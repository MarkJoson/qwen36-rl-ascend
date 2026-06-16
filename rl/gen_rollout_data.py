#!/usr/bin/env python3
"""Generate slime debug rollout-data dumps from dapo-math using the vLLM-Ascend server.
Run in the slime venv on the box (vLLM serving Qwen3-8B on :8000):
  PYTHONPATH=$W/slime python scripts/gen_rollout_data.py \
    --out $W/rollout_data --num-rollout 20 --prompts-per-rollout 32 --n-samples 8

Produces $W/rollout_data/{0..num-1}.pt, each = {"samples": [Sample.to_dict(), ...]},
replayed by run_qwen3_8b_npu_train.sh via --debug-train-only --load-debug-rollout-data.
"""
import argparse, json, os, random
import requests
import torch
from transformers import AutoTokenizer
from slime.utils.types import Sample
from slime.rollout.rm_hub.deepscaler import get_deepscaler_rule_based_reward

VLLM = "http://127.0.0.1:8000/v1/completions"
MODEL = "qwen3-8b"


def gen(prompt_text, n, max_tokens, temperature):
    r = requests.post(VLLM, json={"model": MODEL, "prompt": prompt_text, "n": n,
                                  "max_tokens": max_tokens, "temperature": temperature}, timeout=600)
    r.raise_for_status()
    return [c["text"] for c in r.json()["choices"]]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--hf", default="/data/home/3120235672/models/Qwen/Qwen3-8B")
    ap.add_argument("--data", default="/data/home/3120235672/home/slime-rl/data/dapo-math-17k/dapo-math-17k.jsonl")
    ap.add_argument("--num-rollout", type=int, default=20)
    ap.add_argument("--prompts-per-rollout", type=int, default=32)
    ap.add_argument("--n-samples", type=int, default=8)
    ap.add_argument("--max-tokens", type=int, default=1024)
    ap.add_argument("--temperature", type=float, default=1.0)
    args = ap.parse_args()

    os.makedirs(args.out, exist_ok=True)
    tok = AutoTokenizer.from_pretrained(args.hf, trust_remote_code=True)
    prompts = [json.loads(l) for l in open(args.data)][: args.num_rollout * args.prompts_per_rollout]

    pi = 0
    for rid in range(args.num_rollout):
        samples = []
        for g in range(args.prompts_per_rollout):
            rec = prompts[pi % len(prompts)]; pi += 1
            prompt_msgs = rec.get("prompt") or rec.get("question") or rec.get("input")
            if isinstance(prompt_msgs, str):
                prompt_msgs = [{"role": "user", "content": prompt_msgs}]
            label = rec.get("label") or rec.get("answer") or rec.get("ground_truth")
            prompt_text = tok.apply_chat_template(prompt_msgs, tokenize=False, add_generation_prompt=True)
            prompt_ids = tok(prompt_text, add_special_tokens=False)["input_ids"]
            responses = gen(prompt_text, args.n_samples, args.max_tokens, args.temperature)
            for j, resp in enumerate(responses):
                resp_ids = tok(resp, add_special_tokens=False)["input_ids"]
                s = Sample(
                    index=g * args.n_samples + j, group_index=g,
                    prompt=prompt_text, response=resp, label=label,
                    tokens=prompt_ids + resp_ids,
                    response_length=len(resp_ids),
                    loss_mask=[1] * len(resp_ids),  # slime: loss_mask covers the response only (len == response_length)
                    status=Sample.Status.COMPLETED,
                )
                try:
                    s.reward = float(get_deepscaler_rule_based_reward(resp, label))
                except Exception:
                    s.reward = 0.0
                samples.append(s)
        path = os.path.join(args.out, f"{rid}.pt")
        torch.save({"samples": [s.to_dict() for s in samples]}, path)
        print(f"[gen] rollout {rid}: {len(samples)} samples -> {path}  "
              f"mean_reward={sum(s.reward for s in samples)/len(samples):.3f}")


if __name__ == "__main__":
    main()
