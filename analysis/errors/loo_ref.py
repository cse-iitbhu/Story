"""Who-is-who on faces with KNOWN identity: leave-one-out over the benchmark's own reference photos. CPU only.
usage: python checks/sup/loo_ref.py > checks/sup/loo_ref.txt
Same detector, alignment, recognisers and margin rule as leak3.py. For every realistic-human character with 2+ reference
photos, in every story with 2+ realistic characters that have references: hold out one photo, build the character's
reference from its OTHER photos, the other cast members' references from all their photos (as leak3 does), and compute
margin = sim(held-out, own) - max over other cast members. Confused = margin < 0 = the measure itself is wrong.
Reports the measure's error rate per recogniser and for the 2-of-3 vote, CIs resampled over characters,
split by lookalike cast (top tertile of max reference-reference ArcFace similarity), plus every confused case."""
import os as _release_os
from pathlib import Path as _ReleasePath
_RELEASE_ROOT = _ReleasePath(__file__).resolve().parents[2]
_PROJECT = _release_os.environ.get("X_P", str(_RELEASE_ROOT))

import sys, os, glob, csv, numpy as np, torch, cv2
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
import net as _adanet
ada = _adanet.build_model("ir_101")
_sd = torch.load(f"{VB}/data/pretrain/adaface/adaface_ir101_webface12m.ckpt", map_location="cpu")["state_dict"]
ada.load_state_dict({k[6:]: v for k, v in _sd.items() if k.startswith("model.")}); ada.eval()
try:
    sys.path.insert(0, CT); from inception_resnet_v1 import InceptionResnetV1
except Exception:
    from vistorybench.bench.content.inception_resnet_v1 import InceptionResnetV1
fnet = InceptionResnetV1(pretrained="vggface2", pretrained_path=Path(f"{VB}/data/pretrain")).eval()
MODELS = ["arcface", "adaface", "facenet"]
DS = f"{VB}/data/dataset/ViStory"; ds = StoryDataset(DS)
_n = lambda v: v / max(float(np.linalg.norm(v)), 1e-12)

def emb(path):                                                     # identical to leak3.py
    im = np.array(Image.open(path).convert("RGB"))[:, :, ::-1].copy()
    f = app.get(im)
    if not f: return None
    f = max(f, key=lambda x: (x.bbox[2] - x.bbox[0]) * (x.bbox[3] - x.bbox[1]))
    a112 = norm_crop(im, f.kps, 112)
    t = torch.tensor(((a112 / 255.0) - 0.5) / 0.5).permute(2, 0, 1)[None].float()
    e_ada = ada(t)[0][0].numpy()
    a160 = cv2.resize(norm_crop(im, f.kps, 224), (160, 160), interpolation=cv2.INTER_AREA)[:, :, ::-1].copy()
    t = torch.tensor((a160 - 127.5) / 128.0).permute(2, 0, 1)[None].float()
    e_fn = fnet(t)[0].numpy()
    return {"arcface": _n(f.normed_embedding), "adaface": _n(e_ada), "facenet": _n(e_fn)}

rows = []
for sid in sorted(d for d in os.listdir(DS) if os.path.isdir(f"{DS}/{d}")):
    try: chars = {k for k, v in ds._load_story_json(sid).get("Characters", {}).items() if v.get("tag", "") == "realistic_human"}
    except Exception as e: print(f"story {sid}: skipped ({e})"); continue
    if len(chars) < 2: continue
    E = {}
    for c in chars:
        es = [(os.path.basename(p), e) for p in sorted(glob.glob(f"{DS}/{sid}/image/{c}/*")) for e in [emb(p)] if e is not None]
        if es: E[c] = es
    if len(E) < 2: continue
    R = {c: {m: _n(np.mean([e[m] for _, e in es], 0)) for m in MODELS} for c, es in E.items()}
    look = {c: max(float(R[c]["arcface"] @ R[o]["arcface"]) for o in R if o != c) for c in R}
    n = 0
    for c, es in E.items():
        if len(es) < 2: continue
        for i, (fn, e) in enumerate(es):
            rest = [x for j, (_, x) in enumerate(es) if j != i]
            rec = {"story": sid, "char": c, "photo": fn, "ncast": len(R), "nphotos": len(es), "lookalike": look[c]}
            for m in MODELS:
                own = float(e[m] @ _n(np.mean([x[m] for x in rest], 0)))
                oth = max(float(e[m] @ R[o][m]) for o in R if o != c)
                rec[f"{m}_own"], rec[f"{m}_other"], rec[f"{m}_margin"] = own, oth, own - oth
            rec["vote_confused"] = int(sum(rec[f"{m}_margin"] < 0 for m in MODELS) >= 2)
            rows.append(rec); n += 1
    print(f"story {sid}: {len(R)} realistic chars with refs, {n} held-out photos", flush=True)

out = f"{_PROJECT}/checks/sup/loo_ref.csv"
os.makedirs(os.path.dirname(out), exist_ok=True)
with open(out, "w", newline="") as fh:
    w = csv.DictWriter(fh, fieldnames=list(rows[0].keys())); w.writeheader(); w.writerows(rows)
print(f"\n{len(rows)} held-out reference photos, {len({(r['story'], r['char']) for r in rows})} characters, "
      f"{len({r['story'] for r in rows})} stories -> {out}")

rng = np.random.default_rng(0)
def cci(x, g, B=5000):                                             # bootstrap over characters
    x = np.asarray(x, float); ug, inv = np.unique(g, return_inverse=True)
    S = np.bincount(inv, weights=x); C = np.bincount(inv).astype(float)
    idx = rng.integers(0, len(ug), (B, len(ug))); m = S[idx].sum(1) / C[idx].sum(1)
    return x.mean(), np.percentile(m, 2.5), np.percentile(m, 97.5)
t = np.quantile([r["lookalike"] for r in rows], 2 / 3)
for name, G in [("ALL", rows), (f"lookalike cast (top tertile, max ref-ref ArcFace >= {t:.2f})", [r for r in rows if r["lookalike"] >= t]),
                ("distinct cast (lower two tertiles)", [r for r in rows if r["lookalike"] < t])]:
    g = np.array([f"{r['story']}/{r['char']}" for r in G])
    print(f"\n== {name}: {len(G)} photos, {len(set(g))} characters")
    for m in MODELS:
        mg = np.array([r[f"{m}_margin"] for r in G])
        er, lo, hi = cci(mg < 0, g)
        print(f"  {m:8s} own {np.mean([r[f'{m}_own'] for r in G]):.3f}  other {np.mean([r[f'{m}_other'] for r in G]):.3f}  "
              f"margin {mg.mean():+.3f}  measure wrong (confused) {100*er:.1f}% [{100*lo:.1f}, {100*hi:.1f}]")
    er, lo, hi = cci([r["vote_confused"] for r in G], g)
    print(f"  2-of-3 vote: measure wrong {100*er:.1f}% [{100*lo:.1f}, {100*hi:.1f}]")
print("\nConfused held-out photos (ArcFace margin < 0), for a visual check:")
for r in sorted(rows, key=lambda r: r["arcface_margin"]):
    if r["arcface_margin"] >= 0: break
    print(f"  {r['story']}/{r['char']}/{r['photo']}: margin Arc {r['arcface_margin']:+.3f} Ada {r['adaface_margin']:+.3f} FN {r['facenet_margin']:+.3f}")
