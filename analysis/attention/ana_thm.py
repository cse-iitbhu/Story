"""Check Thm 3 on dev captures: binding margin b_k (total-attention units) keeps its sign under the gain and scales by kappa = g/(1-rho+g*rho)."""
import os as _release_os
from pathlib import Path as _ReleasePath
_RELEASE_ROOT = _ReleasePath(__file__).resolve().parents[2]
_PROJECT = _release_os.environ.get("X_P", str(_RELEASE_ROOT))

import numpy as np, pandas as pd
D = f"{_PROJECT}/checks/diag_out"; rng = np.random.default_rng(0); G = 3.0
A = pd.concat([pd.read_csv(f"{D}/attn_rows{s}.csv.gz") for s in ["_dg_plain", ""]], ignore_index=True)
A = A[(A["pass"] == "c") & (A.nfaces >= 2) & (A.step >= 15)].copy()
V = A[[f"m{i}" for i in range(6)]].astype(float).fillna(0).values; i = np.arange(len(V)); k = A.k.values
own = V[i, k].copy(); W = V.copy(); W[i, k] = -1; A["b"] = own - W.max(1); A["rho"] = V.sum(1)
K = ["sid", "shot", "char", "step", "block"]
M = A[A.run == "dg_plain"].set_index(K)[["b", "rho"]].join(A[A.run == "dg_uni"].set_index(K)[["b"]].rename(columns={"b": "b_g"}), how="inner").reset_index()
M["kappa"] = G / (1 - M.rho + G * M.rho)
print(f"matched rows {len(M)}, faces {M.groupby(['sid','shot','char']).ngroups}")
F = M.groupby(["sid", "shot", "char"])[["b", "b_g", "kappa"]].mean().reset_index()   # per face, mean over steps 15-49 and blocks
agree = (np.sign(F.b) == np.sign(F.b_g)).mean()
def boot(fn):
    g = [d for _, d in F.groupby(["sid", "shot"])]; out = [fn(pd.concat([g[j] for j in rng.integers(0, len(g), len(g))])) for _ in range(2000)]
    return f"{fn(F):.3f} [{np.percentile(out, 2.5):.3f}, {np.percentile(out, 97.5):.3f}]"
print(f"per face: sign agreement plain vs gain {boot(lambda d: (np.sign(d.b) == np.sign(d.b_g)).mean())} (chance ~0.5); plain negative share {(F.b < 0).mean():.2f}")
print(f"  ratio of margins, regression b_g on b through 0: {boot(lambda d: (d.b * d.b_g).sum() / (d.b ** 2).sum())} | mean predicted kappa {boot(lambda d: d.kappa.mean())}")
print(f"  rank correlation b vs b_g: {boot(lambda d: d.b.rank().corr(d.b_g.rank()))}")
