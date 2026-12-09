"""Who-is-who on MultiHuman (160 samples x 3 runs): all faces per image (leak3 detector, alignment, three models), Hungarian matching
to the sample's references per model (as their scorer), margin = own - max other reference; joint over runs; CIs over samples."""
import os as _release_os
from pathlib import Path as _ReleasePath
_RELEASE_ROOT = _ReleasePath(__file__).resolve().parents[2]
_PROJECT = _release_os.environ.get("X_P", str(_RELEASE_ROOT))

import json, os, sys, numpy as np, pandas as pd, torch, cv2
from scipy.optimize import linear_sum_assignment
L = f"{_PROJECT}/checks/leak"; src = open(_RELEASE_ROOT / "evaluation/identity/leak3.py").read()
exec(compile(src[:src.index("stories, tag, dirs = sys.argv")], "leak3_setup", "exec"))
R = f"{_PROJECT}/MultiHuman-Testbench"; M = f"{_PROJECT}/checks/mht"; rng = np.random.default_rng(0)
meta = json.load(open(f"{R}/data/multihuman_metadata.json")); ids = json.load(open(f"{M}/mht_subset.json")); RUNS = ["mht_plain", "mht_ig3", "mht_uni"]
def emb_all(path):                                                       # every face, same alignment and models as leak3.emb
    im = np.array(Image.open(path).convert("RGB"))[:, :, ::-1].copy(); out = []
    for f in app.get(im):
        a112 = norm_crop(im, f.kps, 112); t = torch.tensor(((a112 / 255.0) - 0.5) / 0.5).permute(2, 0, 1)[None].float(); e_ada = ada(t)[0][0].numpy()
        a160 = cv2.resize(norm_crop(im, f.kps, 224), (160, 160), interpolation=cv2.INTER_AREA)[:, :, ::-1].copy()
        t = torch.tensor((a160 - 127.5) / 128.0).permute(2, 0, 1)[None].float(); e_fn = fnet(t)[0].numpy()
        out.append({"arcface": _n(f.normed_embedding), "adaface": _n(e_ada), "facenet": _n(e_fn)})
    return out
rows = []
for n_done, i in enumerate(ids):
    refs = [emb(f"{R}/{p}") for p in meta[i]["people"]]
    if any(r is None for r in refs): continue
    for run in RUNS:
        G = emb_all(f"{M}/out/{run}/{i}.png")
        for m in MODELS:
            if not G: break
            S = np.array([[float(r[m] @ g[m]) for g in G] for r in refs])          # refs x faces
            pi, gi = linear_sum_assignment(-S)
            for p, g in zip(pi, gi):
                oth = max(S[q, g] for q in range(len(refs)) if q != p) if len(refs) > 1 else np.nan
                rows.append((run, i, len(refs), p, m, S[p, g], oth, S[p, g] - oth))
    if n_done % 20 == 0: print(f"{n_done}/{len(ids)}", flush=True)
T = pd.DataFrame(rows, columns=["run", "idx", "n", "person", "model", "own", "other", "margin"]); T.to_csv(f"{M}/whoiswho_mht.csv", index=False)
def ci(D, fn):
    g = list(D.groupby("idx").indices.values()); est = fn(D)
    out = [fn(D.iloc[np.concatenate([g[k] for k in rng.integers(0, len(g), len(g))])]) for _ in range(2000)]
    return f"{est:+.3f} [{np.percentile(out, 2.5):+.3f}, {np.percentile(out, 97.5):+.3f}]"
for m in MODELS:
    W = T[T.model == m].pivot_table(index=["idx", "n", "person"], columns="run", values="margin").dropna().reset_index()
    print(f"\n== {m}: {len(W)} matched persons in all runs ({W.idx.nunique()} samples)")
    for sub, D in [("all", W)] + [(f"{k} people", W[W.n == k]) for k in (2, 3, 4, 5)]:
        D = D.reset_index(drop=True); c = lambda r: 100 * (D[r] < 0).mean()
        print(f"  {sub:9s} n={len(D):3d} margin " + " / ".join(f"{D[r].mean():+.3f}" for r in RUNS) + " | confused " + " / ".join(f"{c(r):4.1f}" for r in RUNS)
              + f" | ours-plain {ci(D, lambda X: (X.mht_uni - X.mht_plain).mean())} | ours-IG3 {ci(D, lambda X: (X.mht_uni - X.mht_ig3).mean())}"
              + f" | conf ours-plain {ci(D, lambda X: 100 * ((X.mht_uni < 0).mean() - (X.mht_plain < 0).mean()))}")
