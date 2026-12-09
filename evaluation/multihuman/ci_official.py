"""Paired CIs (2000 resamples over samples) for MultiHuman's official per-image scores (scores.jsonl): face similarity, HPS, count accuracy."""
import os as _release_os
from pathlib import Path as _ReleasePath
_RELEASE_ROOT = _ReleasePath(__file__).resolve().parents[2]
_PROJECT = _release_os.environ.get("X_P", str(_RELEASE_ROOT))

import json, numpy as np, pandas as pd
M = f"{_PROJECT}/checks/mht"; RUNS = ["mht_plain", "mht_ig3", "mht_uni"]; rng = np.random.default_rng(0)
meta = json.load(open(f"{_PROJECT}/MultiHuman-Testbench/data/multihuman_metadata.json"))
D = {}
for r in RUNS:
    for l in open(f"{M}/out/{r}/scores.jsonl"):
        x = json.loads(l); D.setdefault(x["idx"], {})[r] = (float(x["id_match"]), float(x["hps"]), float(x["accuracy"]))
idx = sorted(k for k, v in D.items() if len(v) == 3)
T = pd.DataFrame([{"idx": k, "n": len(meta[k]["people"]), **{f"{r}_{m}": D[k][r][j] for r in RUNS for j, m in enumerate(["sim", "hps", "acc"])}} for k in idx])
def ci(d):
    out = [d[rng.integers(0, len(d), len(d))].mean() for _ in range(2000)]
    return f"{d.mean():+.4f} [{np.percentile(out, 2.5):+.4f}, {np.percentile(out, 97.5):+.4f}]"
print(f"{len(T)} samples in all three runs")
for m in ["sim", "hps", "acc"]:
    print(f"\n== {m} (plain / IG3 / ours; paired differences)")
    for sub, S in [("all", T)] + [(f"{k} people", T[T.n == k]) for k in (2, 3, 4, 5)]:
        print(f"  {sub:9s} n={len(S):3d} " + " / ".join(f"{S[f'{r}_{m}'].mean():.4f}" for r in RUNS)
              + f" | ours-plain {ci((S[f'mht_uni_{m}'] - S[f'mht_plain_{m}']).values)} | ours-IG3 {ci((S[f'mht_uni_{m}'] - S[f'mht_ig3_{m}']).values)} | IG3-plain {ci((S[f'mht_ig3_{m}'] - S[f'mht_plain_{m}']).values)}")
