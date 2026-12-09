"""CIDS cross-similarity by character type (realistic human vs others), paired across runs, bootstrap over shots."""
import os as _release_os
from pathlib import Path as _ReleasePath
_RELEASE_ROOT = _ReleasePath(__file__).resolve().parents[2]
_PROJECT = _release_os.environ.get("X_P", str(_RELEASE_ROOT))

import glob, json, numpy as np, pandas as pd
P = f"{_PROJECT}"; BR = f"{P}/vistorybench/data/bench_results"; DS = f"{P}/vistorybench/data/dataset/ViStory"; rng = np.random.default_rng(0)
SETS = {"OmniGen2 Lite": ["lite_lite_plain", "lite_lite_ig4", "lite_lite_uni"], "BAGEL Lite": ["bgl_plain", "bgl_ig4", "bgl_uni"],
        "Qwen Lite": ["qie_base", "qie_uni"], "UNO Lite": ["uno_g1", "uno_uni"]}
def items(run):
    fs = glob.glob(f"{BR}/*/*/en/{run}/metrics/cids/items.jsonl")
    if len(fs) != 1: print(f"  !! {run}: {fs}"); return None
    rows = [json.loads(l) for l in open(fs[0])]
    return pd.DataFrame([(r["scope"]["story_id"], r["scope"]["shot_index"], r["scope"]["character_key"], r["value"]) for r in rows
                         if r["metric"].get("submetric") == "cross_sim"], columns=["story", "shot", "char", run])
tagc = {}
def tag(s, c):
    if s not in tagc: tagc[s] = {k: v.get("tag", "?") for k, v in json.load(open(f"{DS}/{s}/story.json", encoding="utf-8-sig")).get("Characters", {}).items()}
    return tagc[s].get(c, "?")
def ci(T, fn):
    g = list(T.groupby(["story", "shot"]).indices.values()); est = fn(T)
    out = [fn(T.iloc[np.concatenate([g[i] for i in rng.integers(0, len(g), len(g))])]) for _ in range(2000)]
    return f"{est:+.4f} [{np.nanpercentile(out, 2.5):+.4f}, {np.nanpercentile(out, 97.5):+.4f}]"
for lab, runs in SETS.items():
    ds = [items(r) for r in runs]
    if any(d is None for d in ds): continue
    T = ds[0]
    for d in ds[1:]: T = T.merge(d, on=["story", "shot", "char"], how="inner")
    T["tag"] = [tag(s, c) for s, c in zip(T.story, T["char"])]; T["grp"] = np.where(T.tag == "realistic_human", "human", "non-human")
    T["nchar"] = T.groupby(["story", "shot"])["char"].transform("size"); T = T.reset_index(drop=True)
    p, u = runs[0], runs[-1]; g = runs[1] if len(runs) == 3 else None
    print(f"\n######## {lab}: {len(T)} (shot, character) items | tags: {T.tag.value_counts().to_dict()}")
    for grp in ["human", "non-human"]:
        for sub, M in [("all shots", T.grp == grp), ("2+ char shots", (T.grp == grp) & (T.nchar >= 2))]:
            S = T[M].reset_index(drop=True)
            if len(S) < 10: continue
            line = f"  {grp:9s} {sub:13s} n={len(S):4d} plain {S[p].mean():.4f} ours {S[u].mean():.4f} | ours-plain {ci(S, lambda D: (D[u] - D[p]).mean())}"
            if g: line += f" | ours-IG {ci(S, lambda D: (D[u] - D[g]).mean())} | IG-plain {ci(S, lambda D: (D[g] - D[p]).mean())}"
            print(line)
