"""Reliability of who-is-who: agreement between ArcFace, AdaFace, FaceNet (2+ character shots, Lite runs and published methods)."""
import os as _release_os
from pathlib import Path as _ReleasePath
_RELEASE_ROOT = _ReleasePath(__file__).resolve().parents[2]
_PROJECT = _release_os.environ.get("X_P", str(_RELEASE_ROOT))

import glob, os, numpy as np, pandas as pd
L = f"{_PROJECT}/checks/leak"; MS = ["arcface", "adaface", "facenet"]
FILES = ["lite3_plain_ig4_uni.csv", "bagel_lite3.csv", "qie3.csv", "uno_pair.csv"] + sorted(os.path.basename(f) for f in glob.glob(f"{L}/prior3_*.csv"))
NAME = {"20261114_030357": "uno_plain", "20261114_063323": "uno_uni"}
rows, summ = [], []
for f in FILES:
    T = pd.read_csv(f"{L}/{f}", dtype={"story": str, "shot": str}); T = T[T.nchar >= 2]
    for r in [c[:-12] for c in T.columns if c.endswith("_arcface_own")]:
        d = pd.DataFrame({m: T[f"{r}_{m}_margin"].values for m in MS}); d["run"] = NAME.get(r, r); rows.append(d)
        summ.append({"run": NAME.get(r, r), "faces": len(d), **{m: 100 * (d[m] < 0).mean() for m in MS}})
R = pd.concat(rows, ignore_index=True); C = (R[MS] < 0).astype(int)
def cohen(a, b):
    po = (a == b).mean(); pe = a.mean() * b.mean() + (1 - a.mean()) * (1 - b.mean()); return (po - pe) / (1 - pe)
def fleiss(X):                                           # X: n x raters binary
    n, k = X.shape; p1 = X.values.sum() / (n * k); P = ((X.sum(1) ** 2 + (k - X.sum(1)) ** 2 - k) / (k * (k - 1))).mean()
    pe = p1 ** 2 + (1 - p1) ** 2; return (P - pe) / (1 - pe)
print(f"faces pooled over {R.run.nunique()} runs: {len(R)}")
print(f"  confused agreement: Fleiss kappa (3 recognisers) {fleiss(C):.3f} | all three agree on {100 * ((C.sum(1) == 0) | (C.sum(1) == 3)).mean():.1f}% of faces")
for a, b in [("arcface", "adaface"), ("arcface", "facenet"), ("adaface", "facenet")]:
    print(f"  {a} vs {b}: Cohen kappa {cohen(C[a], C[b]):.3f} | margin Spearman {R[a].corr(R[b], method='spearman'):.3f}")
S = pd.DataFrame(summ).set_index("run")
print(f"\nmethod ranking by confused share ({len(S)} runs):")
for a, b in [("arcface", "adaface"), ("arcface", "facenet"), ("adaface", "facenet")]:
    print(f"  {a} vs {b}: Kendall tau {S[a].corr(S[b], method='kendall'):.3f} | Spearman {S[a].corr(S[b], method='spearman'):.3f}")
print(S.round(1).sort_values("arcface").to_string())
