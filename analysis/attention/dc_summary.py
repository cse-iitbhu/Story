"""Summary of the dc captures (run after dc_analyze.py). Faces in 2+ character shots; label = confused if >= 2 of 3 recognisers give margin < 0.
A: confused vs correct in representation space; B: attention split vs contribution split; C: ours vs plain, paired per face. CIs over shots."""
import os as _release_os
from pathlib import Path as _ReleasePath
_RELEASE_ROOT = _ReleasePath(__file__).resolve().parents[2]
_PROJECT = _release_os.environ.get("X_P", str(_RELEASE_ROOT))

import numpy as np, pandas as pd
D = f"{_PROJECT}/checks/diag_out"; rng = np.random.default_rng(0); RUNS = ["dc_plain", "dc_ig4", "dc_uni"]; K = ["run", "sid", "shot", "char"]
C = pd.read_csv(f"{D}/contrib_rows_dc.csv.gz", dtype={"sid": str, "shot": str}); C = C[C.nfaces >= 2]
Fn = pd.read_csv(f"{D}/final_rows_dc.csv.gz", dtype={"sid": str, "shot": str})
lab = Fn.pivot_table(index=K, columns="model", values="margin").dropna(); lab = ((lab < 0).sum(1) >= 2).astype(int).rename("conf")
V = C[[f"v{i}" for i in range(6)]].astype(float).fillna(0).values; i = np.arange(len(V)); k = C.k.values; nr = C.nref.values
own = V[i, k]; W = V.copy(); W[i, k] = -np.inf
for j in range(6): W[nr <= j, j] = -np.inf
C["own"] = own; C["wrong"] = np.where(np.isfinite(W.max(1)), W.max(1), 0); C["refsum"] = V.sum(1)
C["band"] = np.where(C.step <= 10, "early (0-10)", "late (15-49)"); C = C[(C.step <= 10) | (C.step >= 15)]
R = C[C.kind == "contrib"].copy(); Am = C[C.kind == "mass"].copy()
for X, tot in ((R, R.total.astype(float)), (Am, 1.0)):
    X["own_s"] = X.own / tot; X["wrong_s"] = X.wrong / tot; X["ref_s"] = X.refsum / tot; X["split"] = X.own / (X.own + X.wrong)
R["text_s"] = R.text.astype(float) / R.total.astype(float); R["img_s"] = R.img.astype(float) / R.total.astype(float)
def agg(X, cols): return X.groupby(K + ["band"])[cols].mean().reset_index()
r = agg(R, ["own_s", "wrong_s", "ref_s", "text_s", "img_s", "split"]).merge(lab.reset_index(), on=K)
a = agg(Am, ["own_s", "wrong_s", "ref_s", "split"]).merge(lab.reset_index(), on=K)
def boot(d, f):
    g = [x for _, x in d.groupby(["sid", "shot"])]; out = [f(pd.concat([g[j] for j in rng.integers(0, len(g), len(g))])) for _ in range(2000)]
    return f"{f(d):+.4f} [{np.nanpercentile(out, 2.5):+.4f}, {np.nanpercentile(out, 97.5):+.4f}]"
print("=== A. Representation space: confused - correct (contribution norms relative to the face's total attention output)")
for band in ["early (0-10)", "late (15-49)"]:
    for run in RUNS:
        d = r[(r.run == run) & (r.band == band)]
        print(f"  {band:13s} {run:9s} confused {int(d.conf.sum()):2d} / correct {int((d.conf == 0).sum()):2d}")
        for col, lab_ in [("ref_s", "all references"), ("own_s", "own character"), ("wrong_s", "largest wrong character"), ("split", "own / (own + wrong)"), ("text_s", "text"), ("img_s", "image tokens")]:
            print(f"      {lab_:24s} confused {d[d.conf == 1][col].mean():.4f} correct {d[d.conf == 0][col].mean():.4f} | diff {boot(d, lambda z, c=col: z[z.conf == 1][c].mean() - z[z.conf == 0][c].mean())}")
print("\n=== B. Does the attention split carry over? Spearman between attention split and contribution split, per face")
m = r.merge(a, on=K + ["band", "conf"], suffixes=("_rep", "_att"))
for band in ["early (0-10)", "late (15-49)"]:
    print("  " + band + ": " + " | ".join(f"{run} {m[(m.run == run) & (m.band == band)].split_rep.corr(m[(m.run == run) & (m.band == band)].split_att, method='spearman'):.3f}" for run in RUNS))
print("\n=== C. Ours vs plain, paired per face (late band)")
p = r[r.band == "late (15-49)"].pivot_table(index=["sid", "shot", "char"], columns="run", values=["ref_s", "own_s", "wrong_s", "split", "text_s"]).dropna().reset_index()
for col in ["ref_s", "own_s", "wrong_s", "split", "text_s"]:
    print(f"  {col:8s} plain {p[(col, 'dc_plain')].mean():.4f} ours {p[(col, 'dc_uni')].mean():.4f} IG4 {p[(col, 'dc_ig4')].mean():.4f} | ours-plain {boot(p, lambda z, c=col: (z[(c, 'dc_uni')] - z[(c, 'dc_plain')]).mean())}")
print(f"  faces paired: {len(p)}")
