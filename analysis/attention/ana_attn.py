"""Analysis 1: does the attention margin at step s predict final who-is-who confusion? AUC vs x0 margin, bootstrap over shots."""
import os as _release_os
from pathlib import Path as _ReleasePath
_RELEASE_ROOT = _ReleasePath(__file__).resolve().parents[2]
_PROJECT = _release_os.environ.get("X_P", str(_RELEASE_ROOT))

import pandas as pd, numpy as np
D = f"{_PROJECT}/checks/diag_out"; SUF = {"dg_plain": "_dg_plain", "dg_ig4": "_dg_ig4", "dg_uni": ""}; rng = np.random.default_rng(0)
A = pd.concat([pd.read_csv(f"{D}/attn_rows{s}.csv.gz") for s in SUF.values()], ignore_index=True); A = A[(A["pass"] == "c") & (A.nfaces >= 2)]
X = pd.concat([pd.read_csv(f"{D}/x0_rows{s}.csv.gz") for s in SUF.values()], ignore_index=True); X = X[(X.nfaces >= 2) & (X.branch == "guided")]
V = A[[f"m{i}" for i in range(6)]].astype(float).fillna(0).values; S = V / V.sum(1, keepdims=True); r = np.arange(len(S))
own = S[r, A.k.values]; S2 = S.copy(); S2[r, A.k.values] = -1; A["am"] = own - S2.max(1)
F = ["run", "sid", "shot", "char"]
for Z in (A, X): Z["sid"] = Z.sid.astype(int); Z["shot"] = Z.shot.astype(int); Z["char"] = Z["char"].astype(str)
print("attn faces:", A.groupby(F).ngroups, "| x0 faces:", X.groupby(F).ngroups, "| attn steps:", sorted(A.step.unique())[:6], "| x0 steps:", sorted(X.step.unique()))
y = X[X.step == 49].pivot_table(index=F, columns="model", values="margin"); y = ((y < 0).sum(1) >= 2).astype(int).rename("conf")
print(f"faces (run x face): {len(y)}, confused (2-of-3 vote): {y.mean():.1%}")
def auc(p, c):                                           # P(confused face has lower predictor than a clean one)
    rk = pd.Series(-p).rank().values; n1 = c.sum(); n0 = len(c) - n1
    return (rk[c == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)
def boot(df, col):
    g = [d for _, d in df.groupby(["run", "sid", "shot"])]; out = []
    for _ in range(1000):
        b = pd.concat([g[i] for i in rng.integers(0, len(g), len(g))])
        if 0 < b.conf.sum() < len(b): out.append(auc(b[col].values, b.conf.values))
    return f"{auc(df[col].values, df.conf.values):.3f} [{np.percentile(out, 2.5):.3f}, {np.percentile(out, 97.5):.3f}]"
for s in [5, 10, 15, 20, 30]:
    a = A[A.step == s]; P = a.groupby(F).am.mean().rename("attn_all").to_frame()
    P["attn_b16_23"] = a[(a.block >= 16) & (a.block <= 23)].groupby(F).am.mean()
    P["x0_margin"] = X[X.step == s].groupby(F).margin.mean()
    P = P.join(y, how="inner"); print("   coverage:", P.notna().sum().to_dict()); P = P.dropna().reset_index()
    print(f"step {s:2d} (n={len(P)}): attention all blocks {boot(P, 'attn_all')} | blocks 16-23 {boot(P, 'attn_b16_23')} | x0 face margin {boot(P, 'x0_margin')}")
for s in [15, 20]:                                       # per run, attention all blocks
    a = A[A.step == s]; P = a.groupby(F).am.mean().rename("attn_all").to_frame().join(y, how="inner")
    print(f"  step {s} per run:", {rn: round(auc(d.attn_all.values, d.conf.values), 3) for rn, d in P.groupby(level=0) if 0 < d.conf.sum() < len(d)})
