"""Runtime and peak memory of Reference Gain vs plain (and IG 3), paired per shot/image, from the per-shot stats written by the backend."""
import os as _release_os
from pathlib import Path as _ReleasePath
_RELEASE_ROOT = _ReleasePath(__file__).resolve().parents[2]
_PROJECT = _release_os.environ.get("X_P", str(_RELEASE_ROOT))

import glob, json, os, numpy as np, pandas as pd
rng = np.random.default_rng(0); LG = os.environ.get("REFGAIN_OMNIGEN2_LOGS", str(_RELEASE_ROOT / "shottree/runs/logs/omnigen2/parallel")); M = f"{_PROJECT}/checks/mht/out"
def load(files, key):
    out = {}
    for f in files:
        try: s = json.load(open(f))
        except Exception: continue
        if "seconds" in s: out[key(s, f)] = (float(s["seconds"]), float(s.get("peak_mem_gb", np.nan)))
    return out
def report(name, A, B, la, lb):
    k = sorted(set(A) & set(B)); a = np.array([A[x][0] for x in k]); b = np.array([B[x][0] for x in k]); r = a / b
    bs = [np.median(r[rng.integers(0, len(r), len(r))]) for _ in range(2000)]
    ma = np.nanmax([A[x][1] for x in k]); mb = np.nanmax([B[x][1] for x in k])
    print(f"{name}: {len(k)} paired | median s {np.median(a):.1f} ({la}) vs {np.median(b):.1f} ({lb}) | median ratio {np.median(r):.3f} [{np.percentile(bs, 2.5):.3f}, {np.percentile(bs, 97.5):.3f}] | mean s {a.mean():.1f} vs {b.mean():.1f} | peak mem {ma:.1f} vs {mb:.1f} GB")
fk = lambda s, f: (str(s.get("story_id")), int(s.get("shot_index", -1)))
F = {r: load(glob.glob(f"{LG}/{r}/**/shot_*.json", recursive=True), fk) for r in ["full_uni", "full_plain"]}
print({r: len(v) for r, v in F.items()})
report("Full split, GPU1", F["full_uni"], F["full_plain"], "ours", "plain")
mk = lambda s, f: int(s.get("index", os.path.basename(f).split(".")[0]))
H = {r: load([f for f in glob.glob(f"{M}/{r}/*.json")], mk) for r in ["mht_uni", "mht_plain", "mht_ig3"]}
report("MultiHuman, GPU2", H["mht_uni"], H["mht_plain"], "ours", "plain")
report("MultiHuman, GPU2", H["mht_ig3"], H["mht_plain"], "IG3", "plain")
