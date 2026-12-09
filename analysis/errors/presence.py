"""Presence per run: required (shot, character) pairs -> crop found (all chars) -> face found (realistic humans).
Usage: python presence.py <stories|all> <tag> <mid_results dirs...>. Same detector and rules as leak3.py."""
import os as _release_os
from pathlib import Path as _ReleasePath
_RELEASE_ROOT = _ReleasePath(__file__).resolve().parents[2]
_PROJECT = _release_os.environ.get("X_P", str(_RELEASE_ROOT))

import sys, os, re, glob, json, numpy as np
P = f"{_PROJECT}"
src = open(_RELEASE_ROOT / "evaluation/identity/leak3.py").read(); exec(compile(src[:src.index("stories, tag, dirs = sys.argv")], "leak3_setup", "exec"))
stories, tag, dirs = sys.argv[1], sys.argv[2], sys.argv[3:]
names = [d.rstrip("/").split("/")[-4] for d in dirs]
sids = sorted(os.listdir(dirs[0])) if stories == "all" else stories.split(",")
def onstage(shot):                                       # the shot's character list, whatever the key is called
    for k, v in shot.items():
        if ("charact" in k.lower() or "on-stage" in k.lower()) and isinstance(v, list): return v
    return []
rows = []                                                # run, sid, shot, char, human, crop, face
for sid in sids:
    st = ds._load_story_json(sid); C = st.get("Characters", {}); shots = st.get("Shots", [])
    if sid == sids[0]: print("shot keys:", list(shots[0].keys()) if shots else None, flush=True)
    for i, sh in enumerate(shots, 1):
        for c in onstage(sh):
            if c not in C: continue
            human = C[c].get("tag", "") == "realistic_human"
            for d, n in zip(dirs, names):
                fs = [f for f in glob.glob(f"{d}/{sid}/shot*-{glob.escape(c)}.png") if int(re.match(r"shot(\d+)-", os.path.basename(f)).group(1)) == i]
                face = (emb(fs[0]) is not None) if (fs and human) else False
                rows.append((n, sid, i, c, human, bool(fs), face))
    print(f"story {sid} done", flush=True)
import pandas as pd
R = pd.DataFrame(rows, columns=["run", "sid", "shot", "char", "human", "crop", "face"]); R.to_csv(f"presence_{tag}.csv", index=False)
