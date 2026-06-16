#!/usr/bin/env python3
"""Synthesize FILLED-SEQUENCE rollout data to measure TRAINING-phase MFU (goal criterion #4),
mirroring the SFT report's bench_long.json methodology (ASCEND_QWEN36_SFT_REPORT.md §5.3):
long sequences fill the compute so MFU is real and comparable to the 313 TFLOPS/card 910B3
peak. MFU depends only on token counts + model config, NOT on token *values*, so synthetic
ids are valid for this measurement (the report used the same trick). Rewards are varied so the
GRPO group-relative advantage is non-zero and the full forward+backward actually runs.

  PYTHONPATH=$W/slime python3 scripts/synth_rollout_data.py \
      --out $W/rollout_data_long --num-rollout 2 --groups 2 --n-samples 8 --seq 4096
"""
import argparse, os, random
import torch
from slime.utils.types import Sample


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--num-rollout", type=int, default=2)
    ap.add_argument("--groups", type=int, default=2)      # == rollout-batch-size
    ap.add_argument("--n-samples", type=int, default=8)   # == n-samples-per-prompt
    ap.add_argument("--seq", type=int, default=4096)      # total tokens (prompt+response)
    ap.add_argument("--prompt-len", type=int, default=256)
    ap.add_argument("--vocab", type=int, default=151936)  # Qwen3-8B vocab
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    random.seed(args.seed)
    os.makedirs(args.out, exist_ok=True)
    resp_target = args.seq - args.prompt_len
    for rid in range(args.num_rollout):
        samples, rls = [], []
        for g in range(args.groups):
            prompt_ids = [random.randrange(0, args.vocab) for _ in range(args.prompt_len)]
            for j in range(args.n_samples):
                rl = resp_target + random.randint(-128, 128)   # jitter -> exercise dyn-batching
                resp_ids = [random.randrange(0, args.vocab) for _ in range(rl)]
                s = Sample(
                    index=g * args.n_samples + j, group_index=g,
                    prompt="synthetic", response="synthetic", label="0",
                    tokens=prompt_ids + resp_ids,
                    response_length=len(resp_ids),
                    loss_mask=[1] * len(resp_ids),            # response-only, len == response_length
                    status=Sample.Status.COMPLETED,
                )
                s.reward = float((j % 4) - 1.5)               # varied -> non-zero GRPO advantage
                samples.append(s); rls.append(rl)
        path = os.path.join(args.out, f"{rid}.pt")
        torch.save({"samples": [s.to_dict() for s in samples]}, path)
        print(f"[synth] rollout {rid}: {len(samples)} samples, resp_len mean={sum(rls)//len(rls)} "
              f"(~{args.seq} tok/seq) -> {path}")


if __name__ == "__main__":
    main()
