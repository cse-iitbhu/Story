"""Identity leakage: score each generated face against its own reference and the other characters' references.
usage: leak.py <stories|all> <out_tag> <mid_results_dir>... (first dir = plain baseline)"""
import os as _release_os
from pathlib import Path as _ReleasePath
_RELEASE_ROOT = _ReleasePath(__file__).resolve().parents[2]
_PROJECT = _release_os.environ.get("X_P", str(_RELEASE_ROOT))

import sys, os, glob, re, csv, numpy as np
from PIL import Image
VB = f"{_PROJECT}/vistorybench"; sys.path.insert(0, VB)
from vistorybench.dataset_loader.dataset_load import StoryDataset
from insightface.app import FaceAnalysis
app = FaceAnalysis(root=f"{_PROJECT}/vistorybench/data/pretrain/insightface", name="antelopev2", providers=["CPUExecutionProvider"]); app.prepare(ctx_id=-1, det_size=(320, 320))
ds = StoryDataset(f"{VB}/data/dataset/ViStory")

def emb(path):
    im = np.array(Image.open(path).convert("RGB"))[:, :, ::-1]
    f = app.get(im)
    if not f: return None
    f = max(f, key=lambda x: (x.bbox[2] - x.bbox[0]) * (x.bbox[3] - x.bbox[1]))
    return f.normed_embedding

stories, tag, dirs = sys.argv[1], sys.argv[2], sys.argv[3:]
names = [d.rstrip("/").split("/")[-4] for d in dirs]
sids = sorted(os.listdir(dirs[0])) if stories == "all" else stories.split(",")
rows = []
for sid in sids:
    chars = {k: v for k, v in ds._load_story_json(sid).get("Characters", {}).items() if v.get("tag", "") == "realistic_human"}
    if len(chars) < 2: continue
    R = {}
    for c in chars:
        fs = sorted(glob.glob(f"{VB}/data/dataset/ViStory/{sid}/image/{c}/*"))
        es = [e for e in map(emb, fs) if e is not None]
        if not es: print(f"  [warn] story {sid} '{c}': no reference face in {len(fs)} files"); continue
        m = np.mean(es, 0); R[c] = m / np.linalg.norm(m)
    if len(R) < 2: continue
    keys = {}
    for d in dirs:
        for f in glob.glob(f"{d}/{sid}/shot*-*.png"):
            mt = re.match(r"shot(\d+)-(.+)\.png$", os.path.basename(f))
            if mt and mt.group(2) in R: keys.setdefault((mt.group(1), mt.group(2)), {})[d] = f
    nper = {}
    for (sh2, _c) in keys: nper[sh2] = nper.get(sh2, 0) + 1
    for (sh, c), byrun in sorted(keys.items()):
        if len(byrun) < len(dirs): continue
        rec = {"story": sid, "shot": sh, "char": c, "nchar": nper[sh]}
        for d, n in zip(dirs, names):
            e = emb(byrun[d])
            if e is None: rec = None; break
            own = float(e @ R[c]); oth = max(float(e @ R[o]) for o in R if o != c)
            rec[f"{n}_own"], rec[f"{n}_other"], rec[f"{n}_margin"] = own, oth, own - oth
        if rec: rows.append(rec)
    print(f"story {sid}: {len(R)} realistic chars with refs, {sum(r['story'] == sid for r in rows)} faces kept")
if not rows: sys.exit("no rows: check paths")
out = f"{_PROJECT}/checks/leak/{tag}.csv"
with open(out, "w", newline="") as fh:
    w = csv.DictWriter(fh, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
rng = np.random.default_rng(0); b = names[0]
print(f"\n{len(rows)} faces in multi-character shots (same faces in every run) -> {out}")
for gname, G in [("ALL", rows), ("1-char shots", [r for r in rows if r["nchar"] == 1]), ("2+ char shots", [r for r in rows if r["nchar"] >= 2])]:
  if not G: continue
  print(f"-- {gname}: {len(G)} faces")
  for n in names:
    m = np.array([r[f"{n}_margin"] for r in G]); line = f"{n:12s} own {np.mean([r[f'{n}_own'] for r in G]):.3f}  other {np.mean([r[f'{n}_other'] for r in G]):.3f}  margin {m.mean():+.3f}  confused {np.mean(m < 0)*100:5.1f}%"
    if n != b:
        d = m - np.array([r[f"{b}_margin"] for r in G]); bs = [rng.choice(d, len(d)).mean() for _ in range(2000)]
        line += f"  | margin vs {b} {d.mean():+.3f} [{np.percentile(bs, 2.5):+.3f},{np.percentile(bs, 97.5):+.3f}]"
    print(line)
