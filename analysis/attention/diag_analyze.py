"""Attention + x0 analysis of the capture runs (dg_plain, dg_ig4, dg_uni). CPU only.
Writes checks/diag_out/{faces.json, attn_rows.csv.gz, x0_rows.csv.gz, map.json}. Faces, references and embeddings are
exactly those of leak3.py: its setup code is executed verbatim."""
import os as _release_os
from pathlib import Path as _ReleasePath
_RELEASE_ROOT = _ReleasePath(__file__).resolve().parents[2]
_PROJECT = _release_os.environ.get("X_P", str(_RELEASE_ROOT))

import os, sys, re, glob, json, gzip, csv, tempfile, subprocess
import numpy as np, torch, cv2
from PIL import Image
P = f"{_PROJECT}"; VB_ = f"{P}/vistorybench"; OUT = f"{P}/checks/diag_out"
RUNS = sys.argv[1:] or ["dg_plain", "dg_ig4", "dg_uni"]
src = open(_RELEASE_ROOT / "evaluation/identity/leak3.py").read(); exec(compile(src[:src.index("stories, tag, dirs = sys.argv")], "leak3_setup", "exec"))
OG = f"{VB_}/data/outputs/omnigen2/parallel/en"; BR = f"{VB_}/data/bench_results/omnigen2/parallel/en"

def refs(sid):                                            # leak3.py's rule: realistic humans, mean of dataset images
    chars = {k: v for k, v in ds._load_story_json(sid).get("Characters", {}).items() if v.get("tag", "") == "realistic_human"}
    R = {}
    for c in chars:
        es = [e for e in map(emb, sorted(glob.glob(f"{VB_}/data/dataset/ViStory/{sid}/image/{c}/*"))) if e is not None]
        if es: R[c] = {m: _n(np.mean([e[m] for e in es], 0)) for m in MODELS}
    return R

def faces(run, sid, R):                                   # crop box by exact template match, face box by leak3's detector
    out = {}
    for f in sorted(glob.glob(f"{BR}/{run}/metrics/cids/mid_results/{sid}/shot*-*.png")):
        mt = re.match(r"shot(\d+)-(.+)\.png$", os.path.basename(f)); sh, c = mt.group(1), mt.group(2)
        if c not in R: continue
        img = cv2.imread(f"{OG}/{run}/{sid}/shot_{sh}.png"); cr = np.array(Image.open(f).convert("RGB"))[:, :, ::-1].copy()
        if img is None: continue
        r = cv2.matchTemplate(img, cr, cv2.TM_SQDIFF); mn, _, (x, y), _ = cv2.minMaxLoc(r)
        if mn / cr.size > 1.0: print(f"  {run} {sid} shot{sh} {c}: crop not found (err {mn / cr.size:.2f})"); continue
        fs = app.get(cr)
        if not fs: continue
        b = max(fs, key=lambda q: (q.bbox[2] - q.bbox[0]) * (q.bbox[3] - q.bbox[1])).bbox
        out.setdefault(sh, {})[c] = {"crop": [int(x), int(y), int(x + cr.shape[1]), int(y + cr.shape[0])],
                                     "face": [float(x + b[0]), float(y + b[1]), float(x + b[2]), float(y + b[3])], "H": img.shape[0], "W": img.shape[1]}
    return out

def tokens(fc, n_out, p=16):
    H, W = fc["H"], fc["W"]; w, h = W // p, H // p
    assert w * h == n_out, (W, H, n_out)
    x1, y1, x2, y2 = fc["face"]
    return np.array([r * w + c for r in range(h) if y1 <= (r + .5) * p <= y2 for c in range(w) if x1 <= (c + .5) * p <= x2], int)

def emb_crop(im, box):
    with tempfile.NamedTemporaryFile(suffix=".png", delete=False) as t: pass
    im.crop(box).save(t.name); e = emb(t.name); os.remove(t.name); return e

os.makedirs(OUT, exist_ok=True)
FA, MAP = {}, {}
if len(RUNS) > 1:
    for run in RUNS:
        subprocess.run([sys.executable, __file__, run], check=True)
    raise SystemExit(0)

suffix = "" if RUNS[0] == "dg_uni" else "_" + RUNS[0]
fa = gzip.open(f"{OUT}/attn_rows{suffix}.csv.gz", "wt", newline=""); fx = gzip.open(f"{OUT}/x0_rows{suffix}.csv.gz", "wt", newline="")
WA = csv.writer(fa); WA.writerow(["run", "sid", "shot", "char", "k", "nfaces", "nref", "step", "pass", "block", "m0", "m1", "m2", "m3", "m4", "m5", "text", "img"])
WX = csv.writer(fx); WX.writerow(["run", "sid", "shot", "char", "nfaces", "step", "branch", "model", "own", "other", "margin"])
for run in RUNS:
    A = glob.glob(f"{P}/diag/{run}/attn/*.pt"); X = glob.glob(f"{P}/diag/{run}/x0/*.png")
    for sid in sorted({os.path.basename(f).split("_")[0] for f in A}):
        R = refs(sid)
        if len(R) < 2: print(f"{run} {sid}: fewer than 2 realistic characters, skipped"); continue
        F = faces(run, sid, R); FA[f"{run}/{sid}"] = F
        shots = sorted(os.path.basename(f)[5:7] for f in glob.glob(f"{OG}/{run}/{sid}/shot_*.png"))
        af = sorted([f for f in A if os.path.basename(f).startswith(sid + "_")], key=lambda f: int(os.path.basename(f).split("_")[1]))
        xs = sorted({os.path.basename(f).split("_")[1] for f in X if os.path.basename(f).startswith(sid + "_")})
        assert len(af) == 100 * len(shots) and len(xs) == len(shots), (run, sid, len(af), len(xs), shots)
        for i, sh in enumerate(shots):                     # verify: x0 at step 49 must be this shot's saved image
            g = [f for f in X if os.path.basename(f).startswith(f"{sid}_{xs[i]}_") and f.endswith("_s49_guided.png")][0]
            d = np.abs(np.asarray(Image.open(g), float) - np.asarray(Image.open(f"{OG}/{run}/{sid}/shot_{sh}.png"), float)).mean()
            assert d < 2, (run, sid, sh, d); MAP[f"{run}/{sid}/{sh}"] = {"x0": xs[i], "check": round(float(d), 3)}
            chunk = af[100 * i:100 * (i + 1)]
            steps = sorted((torch.load(f)["meta"]["step"], os.path.basename(f)[-4]) for f in chunk)
            assert steps == sorted((s, p) for s in range(50) for p in "cr"), (run, sid, sh, "steps")
            fs = F.get(sh, {})
            for f in chunk:
                b = torch.load(f); names = b["meta"]["names"]; T, rl, n_out, nref = b["meta"]["layout"]; ps = os.path.basename(f)[-4]
                for c, fc in fs.items():
                    if names is None or c not in names[:nref]: continue
                    tk = tokens(fc, n_out); k = names.index(c)
                    for blk, M in b["blocks"].items():
                        m = M.float()[:, tk].mean(1).tolist(); refs_ = m[:nref] + [""] * (6 - nref)
                        WA.writerow([run, sid, sh, c, k, len(fs), nref, b["meta"]["step"], ps, blk] + [round(v, 5) if v != "" else "" for v in refs_] + [round(m[nref], 5), round(m[nref + 1], 5)])
            for f in [f for f in X if os.path.basename(f).startswith(f"{sid}_{xs[i]}_")]:
                parts = os.path.basename(f)[:-4].split("_"); st, br = int(parts[3][1:]), parts[4]; im = Image.open(f).convert("RGB")
                for c, fc in fs.items():
                    e = emb_crop(im, fc["crop"])
                    if e is None: continue
                    for mm in MODELS:
                        own = float(e[mm] @ R[c][mm]); oth = max(float(e[mm] @ R[o][mm]) for o in R if o != c)
                        WX.writerow([run, sid, sh, c, len(fs), st, br, mm, round(own, 5), round(oth, 5), round(own - oth, 5)])
            print(f"{run} {sid} shot {sh}: {len(fs)} faces, x0 check {d:.2f}", flush=True)
fa.close(); fx.close()
json.dump(FA, open(f"{OUT}/faces{suffix}.json", "w")); json.dump(MAP, open(f"{OUT}/map{suffix}.json", "w"))
print("DONE")
