"""Summaries A-D of the capture analysis. CPU, a few minutes. Writes diag_out/sum_*.csv for figures."""
import os as _release_os
from pathlib import Path as _ReleasePath
_RELEASE_ROOT = _ReleasePath(__file__).resolve().parents[2]
_PROJECT = _release_os.environ.get("X_P", str(_RELEASE_ROOT))

import pandas as pd, numpy as np
D = f"{_PROJECT}/checks/diag_out"
F = {"dg_plain": "_dg_plain", "dg_ig4": "_dg_ig4", "dg_uni": ""}
A = pd.concat([pd.read_csv(f"{D}/attn_rows{s}.csv.gz") for s in F.values()], ignore_index=True)
X = pd.concat([pd.read_csv(f"{D}/x0_rows{s}.csv.gz") for s in F.values()], ignore_index=True)
M = [f"m{i}" for i in range(6)]; A[M] = A[M].astype(float)
A["refsum"] = A[M].sum(1); A["own"] = A[M].values[np.arange(len(A)), A.k.values]; A["share_own"] = A.own / A.refsum
rng = np.random.default_rng(0); RUNS = ["dg_plain", "dg_ig4", "dg_uni"]
def ci(v):
    v = np.asarray(v, float); v = v[~np.isnan(v)]; b = [rng.choice(v, len(v)).mean() for _ in range(2000)]
    return f"{v.mean():+.4f} [{np.percentile(b, 2.5):+.4f}, {np.percentile(b, 97.5):+.4f}] n={len(v)}"
def per_shot(df, col):                                   # one value per shot and run, then paired across runs
    return df.groupby(["run", "sid", "shot"])[col].mean().unstack("run")
band = lambda s: pd.cut(s, [-1, 14, 29, 49], labels=["steps 0-14 (no gain)", "steps 15-29", "steps 30-49"])
bblk = lambda b: pd.cut(b, [-1, 7, 15, 23, 31], labels=["blocks 0-7", "8-15", "16-23", "24-31"])

# ---- A: binding index on 2+ character shots, text+refs pass
G = ["run", "sid", "shot", "step", "pass", "block"]
A2 = A[(A.nfaces >= 2) & (A["pass"] == "c")].copy()
J = A2[G + ["char", "k"]].merge(A2[G + ["char"] + M + ["refsum"]], on=G, suffixes=("", "_g"))
J = J[J.char != J.char_g]; J["sk_g"] = J[M].values[np.arange(len(J)), J.k.values] / J.refsum.values
A2 = A2.merge(J.groupby(G + ["char"])["sk_g"].mean().rename("share_k_other_faces").reset_index(), on=G + ["char"])
A2["BI"] = A2.share_own - A2.share_k_other_faces
print(f"=== A. Binding index (own-reference share at own face minus at other faces), 2+ character shots, {A2.groupby(['sid','shot']).ngroups} shots")
print(A2.assign(sb=band(A2.step)).pivot_table(index="sb", columns="run", values="BI", aggfunc="mean", observed=True)[RUNS].round(4).to_string())
print(A2.assign(bb=bblk(A2.block)).pivot_table(index="bb", columns="run", values="BI", aggfunc="mean", observed=True)[RUNS].round(4).to_string())
ps = per_shot(A2, "BI")
for r in RUNS: print(f"  {r:9s} binding index, all blocks and steps: {ci(ps[r])}")
print(f"  ours - plain: {ci(ps.dg_uni - ps.dg_plain)} | IG - plain: {ci(ps.dg_ig4 - ps.dg_plain)} | ours - IG: {ci(ps.dg_uni - ps.dg_ig4)}")
print(f"  plain own-reference share at own face {A2[A2.run=='dg_plain'].share_own.mean():.4f}, at other faces {A2[A2.run=='dg_plain'].share_k_other_faces.mean():.4f}")
A2.groupby(["run", "block", "step"]).BI.mean().reset_index().to_csv(f"{D}/sum_binding.csv", index=False)

# ---- B: reference share at face tokens, text+refs pass, all faces
Ac = A[A["pass"] == "c"]
print("\n=== B. Reference share of attention at face tokens (all faces)")
print(Ac.assign(sb=band(Ac.step)).pivot_table(index="sb", columns="run", values="refsum", aggfunc="mean", observed=True)[RUNS].round(4).to_string())
print(Ac.assign(bb=bblk(Ac.block)).pivot_table(index="bb", columns="run", values="refsum", aggfunc="mean", observed=True)[RUNS].round(4).to_string())
post = Ac[Ac.step >= 15]; pr = per_shot(post, "refsum")
print(f"  steps 15-49, ratio ours / plain per shot: {ci(pr.dg_uni / pr.dg_plain)} | IG / plain: {ci(pr.dg_ig4 / pr.dg_plain)}")
Ac.groupby(["run", "block", "step"]).refsum.mean().reset_index().to_csv(f"{D}/sum_refshare.csv", index=False)

# ---- C and D: x0 identity by step and branch, 2+ character shots
X2 = X[X.nfaces >= 2]
for mdl in ["arcface", "adaface", "facenet"]:
    Xm = X2[X2.model == mdl]
    print(f"\n=== C/D. x0 who-is-who margin by step and branch, {mdl}, 2+ character shots ({Xm.groupby(['sid','shot','char']).ngroups} faces)")
    t = Xm.pivot_table(index=["run", "branch"], columns="step", values="margin", aggfunc="mean").round(3)
    print(t.to_string())
    if mdl == "arcface":
        print(Xm[Xm.step == 49].pivot_table(index="run", columns="branch", values=["own", "other"], aggfunc="mean").round(3).to_string())
        print("  confused share at step 49 (guided):", {r: round(100 * (Xm[(Xm.run == r) & (Xm.step == 49) & (Xm.branch == 'guided')].margin < 0).mean(), 1) for r in RUNS})
    for r in RUNS:                                        # does the guided mix separate less than the reference branch alone?
        w = Xm[Xm.run == r].pivot_table(index=["sid", "shot", "char", "step"], columns="branch", values="margin")
        print(f"  {r:9s} guided - ref branch, all steps 5-49: {ci((w.guided - w.ref).dropna())} | guided - cond: {ci((w.guided - w.cond).dropna())}")
X2.groupby(["run", "model", "branch", "step"])[["own", "other", "margin"]].mean().reset_index().to_csv(f"{D}/sum_x0.csv", index=False)
print("\nwritten: sum_binding.csv, sum_refshare.csv, sum_x0.csv")

# ---- E: Eq. 4 per row. plain rho at the same shot, face, step, block -> predicted share with gamma=3
K = ["sid", "shot", "char", "step", "block"]
print("\n=== E. Eq. 4 check, per row (Jensen-correct), steps >= 15")
E = pd.concat([Ac[Ac.run == "dg_plain"].set_index(K).refsum.rename("rho"), Ac[Ac.run == "dg_uni"].set_index(K).refsum.rename("obs")], axis=1, join="inner").reset_index()
E = E[E.step >= 15]; E["pred"] = 3 * E.rho / (1 - E.rho + 3 * E.rho)
for lo, hi in [(15, 29), (30, 49), (15, 49)]:
    e = E[(E.step >= lo) & (E.step <= hi)]
    print(f"  steps {lo}-{hi}: plain rho {e.rho.mean():.4f} | Eq.4 predicted {e.pred.mean():.4f} | measured {e.obs.mean():.4f} | rows {len(e)}")
pe = E.groupby(["sid", "shot"])[["pred", "obs"]].mean(); print(f"  per-shot measured / predicted: {ci(pe.obs / pe.pred)}")
S = A[(A["pass"] == "c") & (A.nfaces >= 2) & (A.step >= 15)]
for a, b in [("dg_uni", "dg_plain"), ("dg_ig4", "dg_plain"), ("dg_uni", "dg_ig4")]:
    w = pd.concat([S[S.run == a].set_index(K).share_own.rename("a"), S[S.run == b].set_index(K).share_own.rename("b")], axis=1, join="inner").reset_index().groupby(["sid", "shot"])[["a", "b"]].mean()
    print(f"  split: own share of reference mass at own face, {a} - {b}: {ci(w.a - w.b)} ({a} {w.a.mean():.3f}, {b} {w.b.mean():.3f})")

# ---- F: step 49 guided, faces present in all three runs, paired per face
print("\n=== F. Step 49 guided x0, 2+ character shots, faces present in all runs, paired")
for mdl in ["arcface", "adaface", "facenet"]:
    Xm = X[(X.nfaces >= 2) & (X.model == mdl) & (X.step == 49) & (X.branch == "guided")]
    w = Xm.pivot_table(index=["sid", "shot", "char"], columns="run", values="margin").dropna(); c = (w < 0).astype(float) * 100
    print(f"  {mdl} n={len(w)} confused: " + ", ".join(f"{r} {c[r].mean():.1f}" for r in RUNS))
    for a, b in [("dg_uni", "dg_plain"), ("dg_ig4", "dg_plain"), ("dg_uni", "dg_ig4")]:
        print(f"    {a} - {b}: margin {ci(w[a] - w[b])} | confused pts {ci(c[a] - c[b])}")
