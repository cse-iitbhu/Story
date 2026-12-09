"""Face coverage per run, same inputs and filters as leak3.py (CPU only; detection only, no recognisers).
usage: cov_faces.py <stories|all> <mid_results_dir>...      (exactly the directories passed to leak3.py)
For each realistic-human character crop (shot*-<char>.png) in stories with 2+ realistic characters that have references:
  crop present per run, face detected per run, and the joint set leak3 scores (present and detected in every run).
Shows whether the joint filter drops more faces from one method than another (it would hide that method's failures)."""
import os as _release_os
from pathlib import Path as _ReleasePath
_RELEASE_ROOT = _ReleasePath(__file__).resolve().parents[2]
_PROJECT = _release_os.environ.get("X_P", str(_RELEASE_ROOT))

import sys, os, glob, re, numpy as np
from PIL import Image
VB = f"{_PROJECT}/vistorybench"; sys.path.insert(0, VB)
from vistorybench.dataset_loader.dataset_load import StoryDataset
from insightface.app import FaceAnalysis
app = FaceAnalysis(root=f"{VB}/data/pretrain/insightface", name="antelopev2", providers=["CPUExecutionProvider"]); app.prepare(ctx_id=-1, det_size=(320, 320))
ds = StoryDataset(f"{VB}/data/dataset/ViStory")
has_face = lambda p: bool(app.get(np.array(Image.open(p).convert("RGB"))[:, :, ::-1].copy()))

stories, dirs = sys.argv[1], sys.argv[2:]
names = [d.rstrip("/").split("/")[-4] for d in dirs]
sids = sorted(os.listdir(dirs[0])) if stories == "all" else stories.split(",")
T = {"union": 0, "joint": 0, "union2": 0, "joint2": 0}
per = {n: {"crop": 0, "face": 0, "crop2": 0, "face2": 0} for n in names}
for sid in sids:
    chars = {k for k, v in ds._load_story_json(sid).get("Characters", {}).items() if v.get("tag", "") == "realistic_human"}
    if len(chars) < 2: continue
    R = {c for c in chars if any(has_face(p) for p in sorted(glob.glob(f"{VB}/data/dataset/ViStory/{sid}/image/{c}/*")))}
    if len(R) < 2: continue
    keys = {}
    for d, n in zip(dirs, names):
        for f in glob.glob(f"{d}/{sid}/shot*-*.png"):
            mt = re.match(r"shot(\d+)-(.+)\.png$", os.path.basename(f))
            if mt and mt.group(2) in R: keys.setdefault((mt.group(1), mt.group(2)), {})[n] = f
    nper = {}
    for (sh, _c) in keys: nper[sh] = nper.get(sh, 0) + 1          # characters with a crop in any run (leak3 counts within the joint key set)
    for (sh, c), byrun in keys.items():
        multi = nper[sh] >= 2
        T["union"] += 1; T["union2"] += multi
        ok = 0
        for n in names:
            if n in byrun:
                per[n]["crop"] += 1; per[n]["crop2"] += multi
                if has_face(byrun[n]): per[n]["face"] += 1; per[n]["face2"] += multi; ok += 1
        if ok == len(names): T["joint"] += 1; T["joint2"] += multi
    print(f"story {sid}: {len(keys)} character crops in any run", flush=True)
print(f"\nCharacter crops (shot, character) found in any run: {T['union']} ({T['union2']} in 2+ character shots)")
print(f"Scored jointly (crop and face in every run): {T['joint']} ({T['joint2']} in 2+ character shots)  <- compare with leak3's face count")
for n in names:
    p = per[n]
    print(f"  {n:16s} crop {p['crop']:5d} ({100*p['crop']/T['union']:5.1f}%)  face detected {p['face']:5d} ({100*p['face']/T['union']:5.1f}%)"
          f" | 2+ char shots: crop {p['crop2']} ({100*p['crop2']/max(T['union2'],1):.1f}%), face {p['face2']} ({100*p['face2']/max(T['union2'],1):.1f}%)")
