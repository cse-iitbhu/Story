"""Who-is-who with three face models (ArcFace, AdaFace, FaceNet) and a 2-of-3 vote. CPU only.
usage: leak3.py <stories|all> <out_tag> <mid_results_dir>...   (first dir = baseline)
Uses the largest InsightFace detection in each benchmark-provided character crop,
kept only if present in every run. Each face is aligned once from its five landmarks and embedded by all three models."""
import os as _release_os
from pathlib import Path as _ReleasePath
_RELEASE_ROOT = _ReleasePath(__file__).resolve().parents[2]
_PROJECT = _release_os.environ.get("X_P", str(_RELEASE_ROOT))

import sys, os, glob, re, csv, numpy as np, torch, cv2
from pathlib import Path
from PIL import Image
VB = f"{_PROJECT}/vistorybench"; sys.path.insert(0, VB)
CT = f"{VB}/vistorybench/bench/content"
from vistorybench.dataset_loader.dataset_load import StoryDataset
from insightface.app import FaceAnalysis
from insightface.utils.face_align import norm_crop
torch.set_grad_enabled(False)
app = FaceAnalysis(root=f"{VB}/data/pretrain/insightface", name="antelopev2", providers=["CPUExecutionProvider"]); app.prepare(ctx_id=-1, det_size=(320, 320))
sys.path.insert(0, f"{CT}/AdaFace")
import net as _adanet                                                     # AdaFace IR-101 (WebFace12M), as in the benchmark
ada = _adanet.build_model("ir_101")
_sd = torch.load(f"{VB}/data/pretrain/adaface/adaface_ir101_webface12m.ckpt", map_location="cpu")["state_dict"]
ada.load_state_dict({k[6:]: v for k, v in _sd.items() if k.startswith("model.")}); ada.eval()
try:
    sys.path.insert(0, CT); from inception_resnet_v1 import InceptionResnetV1
except Exception:
    from vistorybench.bench.content.inception_resnet_v1 import InceptionResnetV1
fnet = InceptionResnetV1(pretrained="vggface2", pretrained_path=Path(f"{VB}/data/pretrain")).eval()   # FaceNet (VGGFace2)
MODELS = ["arcface", "adaface", "facenet"]
ds = StoryDataset(f"{VB}/data/dataset/ViStory")
_n = lambda v: v / max(float(np.linalg.norm(v)), 1e-12)

def emb(path):
    im = np.array(Image.open(path).convert("RGB"))[:, :, ::-1].copy()     # BGR
    f = app.get(im)
    if not f: return None
    f = max(f, key=lambda x: (x.bbox[2] - x.bbox[0]) * (x.bbox[3] - x.bbox[1]))
    a112 = norm_crop(im, f.kps, 112)                                       # aligned BGR 112x112
    t = torch.tensor(((a112 / 255.0) - 0.5) / 0.5).permute(2, 0, 1)[None].float()
    e_ada = ada(t)[0][0].numpy()
    a160 = cv2.resize(norm_crop(im, f.kps, 224), (160, 160), interpolation=cv2.INTER_AREA)[:, :, ::-1].copy()   # aligned RGB 160x160
    t = torch.tensor((a160 - 127.5) / 128.0).permute(2, 0, 1)[None].float()
    e_fn = fnet(t)[0].numpy()
    return {"arcface": _n(f.normed_embedding), "adaface": _n(e_ada), "facenet": _n(e_fn)}

stories, tag, dirs = sys.argv[1], sys.argv[2], sys.argv[3:]
names = [d.rstrip("/").split("/")[-4] for d in dirs]
sids = sorted(os.listdir(dirs[0])) if stories == "all" else stories.split(",")
rows = []
for sid in sids:
    chars = {k: v for k, v in ds._load_story_json(sid).get("Characters", {}).items() if v.get("tag", "") == "realistic_human"}
    if len(chars) < 2: continue
    R = {}
    for c in chars:
        es = [e for e in map(emb, sorted(glob.glob(f"{VB}/data/dataset/ViStory/{sid}/image/{c}/*"))) if e is not None]
        if es: R[c] = {m: _n(np.mean([e[m] for e in es], 0)) for m in MODELS}
    if len(R) < 2: continue
    keys = {}
    for d in dirs:
        for f in glob.glob(f"{d}/{sid}/shot*-*.png"):
            mt = re.match(r"shot(\d+)-(.+)\.png$", os.path.basename(f))
            if mt and mt.group(2) in R: keys.setdefault((mt.group(1), mt.group(2)), {})[d] = f
    nper = {}
    for (sh2, _c) in keys: nper[sh2] = nper.get(sh2, 0) + 1
    kept = 0
    for (sh, c), byrun in sorted(keys.items()):
        if len(byrun) < len(dirs): continue
        rec = {"story": sid, "shot": sh, "char": c, "nchar": nper[sh]}
        for d, n in zip(dirs, names):
            e = emb(byrun[d])
            if e is None: rec = None; break
            for m in MODELS:
                own = float(e[m] @ R[c][m]); oth = max(float(e[m] @ R[o][m]) for o in R if o != c)
                rec[f"{n}_{m}_own"], rec[f"{n}_{m}_other"], rec[f"{n}_{m}_margin"] = own, oth, own - oth
            rec[f"{n}_vote_confused"] = int(sum(rec[f"{n}_{m}_margin"] < 0 for m in MODELS) >= 2)
        if rec: rows.append(rec); kept += 1
    print(f"story {sid}: {len(R)} realistic chars with refs, {kept} faces kept", flush=True)
out = f"{_PROJECT}/checks/leak/{tag}.csv"
os.makedirs(os.path.dirname(out), exist_ok=True)
with open(out, "w", newline="") as fh:
    w = csv.DictWriter(fh, fieldnames=list(rows[0].keys())); w.writeheader(); w.writerows(rows)
print(f"\n{len(rows)} faces (same faces in every run) -> {out}")
rng = np.random.default_rng(0)
def ci(x):
    b = [rng.choice(x, len(x)).mean() for _ in range(3000)]; return f"{x.mean():+.3f} [{np.percentile(b, 2.5):+.3f},{np.percentile(b, 97.5):+.3f}]"
col = lambda G, k: np.array([r[k] for r in G], float)
for gname, G in [("ALL", rows), ("1-char shots", [r for r in rows if r["nchar"] == 1]), ("2+ char shots", [r for r in rows if r["nchar"] >= 2])]:
    if not G: continue
    print(f"\n== {gname}: {len(G)} faces")
    for m in MODELS:
        print(f" -- {m}")
        for n in names:
            mg = col(G, f"{n}_{m}_margin")
            line = f"  {n:16s} own {col(G, f'{n}_{m}_own').mean():.3f}  other {col(G, f'{n}_{m}_other').mean():.3f}  margin {mg.mean():+.3f}  confused {100 * (mg < 0).mean():5.1f}%"
            for b in names[:names.index(n)]:
                line += f" | margin vs {b} {ci(mg - col(G, f'{b}_{m}_margin'))}"
            print(line)
    print(" -- 2-of-3 vote")
    for n in names:
        v = col(G, f"{n}_vote_confused"); line = f"  {n:16s} confused {100 * v.mean():5.1f}%"
        for b in names[:names.index(n)]:
            line += f" | vs {b} {ci(v - col(G, f'{b}_vote_confused'))}"
        print(line)
