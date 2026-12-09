"""Bootstrap CIs (2000 resamples of shots) for difficulty bins, error types and block bands. ArcFace, 2+ character shots."""
import os as _release_os
from pathlib import Path as _ReleasePath
_RELEASE_ROOT = _ReleasePath(__file__).resolve().parents[2]
_PROJECT = _release_os.environ.get("X_P", str(_RELEASE_ROOT))

import os, glob, numpy as np, pandas as pd
from PIL import Image
P = f"{_PROJECT}"; L = f"{P}/checks/leak"; BR = f"{P}/vistorybench/data/bench_results/omnigen2/parallel/en"; rng = np.random.default_rng(0)
FILES = {"OmniGen2 Lite": ("lite3_plain_ig4_uni.csv", ["lite_lite_plain", "lite_lite_ig4", "lite_lite_uni"]),
         "BAGEL Lite": ("bagel_lite3.csv", ["bgl_plain", "bgl_ig4", "bgl_uni"]), "Qwen Lite": ("qie3.csv", ["qie_base", "qie_uni"]),
         "UNO Lite": ("uno_pair.csv", ["20261114_030357", "20261114_063323"]), "dev joint": ("dev_all15.csv", ["atlasx", "rt_ig4.0", "rt_uni"])}
LOOK = f"{P}/checks/ana/look.csv"
if os.path.exists(LOOK): LK = pd.read_csv(LOOK, dtype={"story": str})
else:
    src = open(_RELEASE_ROOT / "evaluation/identity/leak3.py").read(); exec(compile(src[:src.index("stories, tag, dirs = sys.argv")], "leak3_setup", "exec"))
    rows = []
    for sid in sorted(set().union(*[set(pd.read_csv(f"{L}/{f}", dtype={"story": str}).story) for f, _ in FILES.values()])):
        C = {k: v for k, v in ds._load_story_json(sid).get("Characters", {}).items() if v.get("tag", "") == "realistic_human"}; R = {}
        for c in C:
            es = [e for e in map(emb, sorted(glob.glob(f"{VB}/data/dataset/ViStory/{sid}/image/{c}/*"))) if e is not None]
            if es: R[c] = _n(np.mean([e["arcface"] for e in es], 0))
        rows += [(sid, c, max(float(R[c] @ R[d]) for d in R if d != c)) for c in R if len(R) > 1]
    LK = pd.DataFrame(rows, columns=["story", "char", "look"]); LK.to_csv(LOOK, index=False)
def ci(T, fn, nb=2000):
    g = list(T.groupby(["story", "shot"]).indices.values()); est = fn(T)
    out = [fn(T.iloc[np.concatenate([g[i] for i in rng.integers(0, len(g), len(g))])]) for _ in range(nb)]
    lo, hi = np.nanpercentile(out, [2.5, 97.5]); return f"{est:+6.1f} [{lo:+6.1f},{hi:+6.1f}]"
cf = lambda D, r: 100 * (D[f"{r}_arcface_margin"] < 0).mean() if len(D) else np.nan
def kind(D, r, k):
    o, t, c = D[f"{r}_arcface_own"], D[f"{r}_arcface_other"], D[f"{r}_arcface_margin"] < 0
    return 100 * (c & (t < .30) & (o < .15)).mean() if k == "weak" else 100 * (c & (t >= .30)).mean()
def area(s, sh, c):
    p = f"{BR}/lite_lite_plain/metrics/cids/mid_results/{s}/shot{sh}-{c}.png"
    return Image.open(p).size[0] * Image.open(p).size[1] / (1344 * 768) if os.path.exists(p) else np.nan
for lab, (f, runs) in FILES.items():
    T = pd.read_csv(f"{L}/{f}", dtype={"story": str, "shot": str}); T = T[T.nchar >= 2].merge(LK, on=["story", "char"], how="left").reset_index(drop=True)
    p, u = runs[0], runs[-1]; g = runs[1] if len(runs) == 3 else None
    print(f"\n######## {lab}: {len(T)} faces, {T.groupby(['story','shot']).ngroups} shots | plain={p} ours={u}" + (f" IG={g}" if g else ""))
    print("  error types (% of faces):")
    for k in ["weak", "swap"]:
        line = f"    {k:5s} plain {ci(T, lambda D: kind(D, p, k))} | ours {ci(T, lambda D: kind(D, u, k))} | ours-plain {ci(T, lambda D: kind(D, u, k) - kind(D, p, k))}"
        if g: line += f" | IG-plain {ci(T, lambda D: kind(D, g, k) - kind(D, p, k))}"
        print(line)
    T["chars"] = np.where(T.nchar == 2, "2", np.where(T.nchar == 3, "3", "4+"))
    T["look_bin"] = pd.qcut(T.look, 3, labels=["distinct", "middle", "lookalike"]).astype(str)
    facs = [("chars", ["2", "3", "4+"]), ("look_bin", ["distinct", "middle", "lookalike"])]
    if lab == "OmniGen2 Lite":
        T["area"] = [area(s, sh, c) for s, sh, c in zip(T.story, T.shot, T["char"])]
        T["size"] = pd.qcut(T.area, 3, labels=["small", "medium", "large"]).astype(str); facs.append(("size", ["large", "medium", "small"]))
    for col, bins in facs:
        print(f"  {col} (confused %, ArcFace):")
        for b in bins:
            n = int((T[col] == b).sum())
            if n < 5: continue
            S = lambda D, r, b=b: cf(D[D[col] == b], r)
            line = f"    {b:9s} n={n:3d} plain {ci(T, lambda D: S(D, p))} | ours {ci(T, lambda D: S(D, u))} | ours-plain {ci(T, lambda D: S(D, u) - S(D, p))}"
            if g: line += f" | ours-IG {ci(T, lambda D: S(D, u) - S(D, g))}"
            print(line)
        b0, b1 = bins[0], bins[-1]
        if (T[col] == b1).sum() >= 5:
            print(f"    interaction: (ours-plain in {b1}) - (ours-plain in {b0}) = {ci(T, lambda D: (cf(D[D[col] == b1], u) - cf(D[D[col] == b1], p)) - (cf(D[D[col] == b0], u) - cf(D[D[col] == b0], p)))}")

print("\n######## Blocks: AUC of attention margin by band (dev captures, 2-of-3 vote), CIs over shots")
D = f"{P}/checks/diag_out"; SUF = {"dg_plain": "_dg_plain", "dg_ig4": "_dg_ig4", "dg_uni": ""}
A = pd.concat([pd.read_csv(f"{D}/attn_rows{s}.csv.gz") for s in SUF.values()], ignore_index=True); A = A[(A["pass"] == "c") & (A.nfaces >= 2) & A.step.isin([5, 15])]
X = pd.concat([pd.read_csv(f"{D}/x0_rows{s}.csv.gz") for s in SUF.values()], ignore_index=True); X = X[(X.nfaces >= 2) & (X.branch == "guided") & (X.step == 49)]
for Z in (A, X): Z["sid"] = Z.sid.astype(int); Z["shot"] = Z.shot.astype(int); Z["char"] = Z["char"].astype(str)
V = A[[f"m{i}" for i in range(6)]].astype(float).fillna(0).values; S = V / V.sum(1, keepdims=True); i = np.arange(len(S))
own = S[i, A.k.values]; S[i, A.k.values] = -1; A["am"] = own - S.max(1)
F = ["run", "sid", "shot", "char"]; y = X.pivot_table(index=F, columns="model", values="margin"); y = ((y < 0).sum(1) >= 2).astype(int).rename("conf")
def auc(p, c):
    n1 = c.sum(); n0 = len(c) - n1
    if n1 == 0 or n0 == 0: return np.nan
    rk = pd.Series(-p).rank().values; return 100 * (rk[c == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)
BANDS = {"0-7": range(0, 8), "8-15": range(8, 16), "16-23": range(16, 24), "24-31": range(24, 32)}
for s in [5, 15]:
    Q = A[A.step == s].groupby(F + ["block"]).am.mean().unstack("block")
    for k, bl in BANDS.items(): Q[k] = Q[[b for b in bl if b in Q.columns]].mean(1)
    Q = Q[list(BANDS)].join(y, how="inner").reset_index().rename(columns={"sid": "story"})
    print(f"  step {s:2d} (AUC x100): " + " | ".join(f"{k} {ci(Q, lambda D, k=k: auc(D[k].values, D.conf.values))}" for k in BANDS))
    print(f"           16-23 minus 0-7: {ci(Q, lambda D: auc(D['16-23'].values, D.conf.values) - auc(D['0-7'].values, D.conf.values))} | 16-23 minus 24-31: {ci(Q, lambda D: auc(D['16-23'].values, D.conf.values) - auc(D['24-31'].values, D.conf.values))}")
