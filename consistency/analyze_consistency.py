#!/usr/bin/env python3
"""Analyze train/inference log-prob consistency from consistency_dump.pt.
Per response token: train_logprob (Megatron) vs infer_logprob (vLLM). Reports Pearson r,
the TIS ratio exp(train-infer) and |ratio-1|, |Δlogprob|, and a scatter (PNG + ASCII)."""
import sys

import numpy as np
import torch

path = sys.argv[1] if len(sys.argv) > 1 else "consistency_dump.pt"
d = torch.load(path, weights_only=False)
train, infer, masks = d["train_log_probs"], d["rollout_log_probs"], d["loss_masks"]


def collect(shift=0):
    T, I = [], []
    for t, i, m in zip(train, infer, masks):
        t = t.float().flatten().numpy(); i = i.float().flatten().numpy(); m = m.flatten().numpy().astype(bool)
        if shift > 0:
            t = t[shift:]; m2 = m[: len(i)]
        n = min(len(t), len(i), len(m)); t, i, mm = t[:n], i[:n], m[:n]
        T.append(t[mm]); I.append(i[mm])
    return np.concatenate(T), np.concatenate(I)


T, I = collect()
# guard against a possible 1-token alignment offset: pick the shift with the best correlation
best = (np.corrcoef(T, I)[0, 1], 0, T, I)
for sh in (1,):
    try:
        Ts, Is = collect(sh)
        r = np.corrcoef(Ts, Is)[0, 1]
        if r > best[0]:
            best = (r, sh, Ts, Is)
    except Exception:
        pass
pear, shift, T, I = best
print(f"N response tokens: {len(T)}   (alignment shift={shift})")
print(f"Pearson r(train, infer)      : {pear:.6f}")
sp = np.corrcoef(np.argsort(np.argsort(T)), np.argsort(np.argsort(I)))[0, 1]
print(f"Spearman r                   : {sp:.6f}")
ratio = np.exp(np.clip(T - I, -20, 20))
print(f"TIS ratio exp(train-infer)   : mean={ratio.mean():.4f} median={np.median(ratio):.4f} std={ratio.std():.4f}")
print(f"|ratio-1|                    : mean={np.abs(ratio-1).mean():.4f} p95={np.percentile(np.abs(ratio-1),95):.4f} max={np.abs(ratio-1).max():.4f}")
print(f"|Δ logprob| (train-infer)    : mean={np.abs(T-I).mean():.4f} p95={np.percentile(np.abs(T-I),95):.4f} max={np.abs(T-I).max():.4f}")
frac = (np.abs(ratio - 1) < 0.2).mean()
print(f"fraction with |ratio-1|<0.2  : {frac:.3f}")
np.save("cc_train.npy", T); np.save("cc_infer.npy", I)

# ASCII scatter (20x20 density on the common range)
lo, hi = float(min(T.min(), I.min())), float(max(T.max(), I.max()))
G = 20
grid = [[0] * G for _ in range(G)]
for x, y in zip(I, T):
    gx = min(G - 1, int((x - lo) / (hi - lo + 1e-9) * G)); gy = min(G - 1, int((y - lo) / (hi - lo + 1e-9) * G))
    grid[G - 1 - gy][gx] += 1
chars = " .:-=+*#%@"
print(f"\nscatter  x=infer  y=train   range[{lo:.1f},{hi:.1f}]   (' '=0 .. '@'=dense)")
mx = max(max(r) for r in grid) or 1
for r in grid:
    print("  " + "".join(chars[min(len(chars) - 1, int(c / mx * (len(chars) - 1)))] for c in r))

try:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.figure(figsize=(6, 6)); plt.scatter(I, T, s=2, alpha=0.3)
    plt.plot([lo, hi], [lo, hi], "r--", label="y=x (perfect consistency)")
    plt.xlabel("vLLM inference logprob"); plt.ylabel("Megatron train logprob")
    plt.title(f"train-infer consistency  r={pear:.4f}, mean|ratio-1|={np.abs(ratio-1).mean():.3f}")
    plt.legend(); plt.tight_layout(); plt.savefig("consistency_scatter.png", dpi=110)
    print("\nsaved consistency_scatter.png")
except Exception as e:
    print("\n(matplotlib unavailable, saved cc_train.npy/cc_infer.npy for local plotting):", e)
