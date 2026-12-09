"""MultiHuman-Testbench Task 1 with our OmniGen2 backend and the exact Reference Gain block of generate.py.
Writes {index}.png (+ .json stats). Usage: python mht_gen.py --out DIR [--ids mht_subset.json] [--limit N]"""
import os as _release_os
from pathlib import Path as _ReleasePath
_RELEASE_ROOT = _ReleasePath(__file__).resolve().parents[1]
_PROJECT = _release_os.environ.get("X_P", str(_RELEASE_ROOT))

import argparse, json, os, re, sys
ST = str(_RELEASE_ROOT / "shottree"); MHT = f"{_PROJECT}/MultiHuman-Testbench"
sys.path.insert(0, ST)
ap = argparse.ArgumentParser(); ap.add_argument("--out", required=True); ap.add_argument("--ids", default=os.path.join(_PROJECT, "checks", "mht", "mht_subset.json"))
ap.add_argument("--limit", type=int, default=None); ap.add_argument("--model_path", default=os.environ.get("OMNIGEN2_MODEL", "OmniGen2/OmniGen2")); a = ap.parse_args()
meta = json.load(open(f"{MHT}/data/multihuman_metadata.json"))
if not os.path.exists(a.ids):                              # fixed rule: first 40 by index with 2, 3, 4, 5 people
    ids = [i for k in (2, 3, 4, 5) for i in [j for j, x in enumerate(meta) if len(x["people"]) == k][:40]]
    os.makedirs(os.path.dirname(os.path.abspath(a.ids)), exist_ok=True)
    json.dump(sorted(ids), open(a.ids, "w"))
ids = json.load(open(a.ids))[: a.limit]
from shottree.runs import load_yaml
from shottree.backends import OmniGen2Backend
cfg = load_yaml(); proto = dict(cfg["protocol"]["omnigen2"]); proto.update(width=1024, height=1024)
backend = OmniGen2Backend(a.model_path, proto, cfg["conditioning"]); os.makedirs(a.out, exist_ok=True)
print(f"[mht] {len(ids)} samples, proto seed {proto.get('seed', 0)}, route={os.environ.get('SHOTTREE_ROUTE')}, ig_all={os.environ.get('SHOTTREE_IG_ALL')}", flush=True)
for i in ids:
    x = meta[i]; png = os.path.join(a.out, f"{i}.png")
    if os.path.exists(png): continue
    refs = [os.path.join(MHT, p) for p in x["people"]]
    assert all(os.path.isfile(r) for r in refs), ("missing face", i, refs)
    prompt = re.sub(r"<img><\|image_(\d+)\|></img>", r"the person shown in image \1", x["omnigen_prompt"])
    if os.environ.get("SHOTTREE_ROUTE"):                   # identical to generate.py lines 231-238
        from shottree import route as _rt
        _rt.install(backend.pipe)
        _g = os.environ.get("SHOTTREE_ROUTE_G", "0.1:0.3").split(":")
        backend.pipe._route = {"mode": os.environ["SHOTTREE_ROUTE"], "n_char": len(refs),
            "n_steps": int(backend.proto.get("num_inference_steps", 50)), "g0": float(_g[0]), "g1": float(_g[1]),
            "beta": float(os.environ.get("SHOTTREE_ROUTE_BETA", "3")), "thr": float(os.environ.get("SHOTTREE_ROUTE_THR", "0.5")),
            "gamma": float(os.environ.get("SHOTTREE_ROUTE_GAMMA", "1")), "norm": os.environ.get("SHOTTREE_ROUTE_NORM", "share"),
            "margin": float(os.environ.get("SHOTTREE_ROUTE_MARGIN", "1.0")), "conserve": os.environ.get("SHOTTREE_ROUTE_CONSERVE", "0") == "1"}
        backend.pipe._route["names"] = list(x["identifier"]); backend.pipe._route["sid"] = f"mht{i}"
        assert len(backend.pipe._route["names"]) == len(refs)
    import torch; torch.cuda.reset_peak_memory_stats()
    img, stats = backend(prompt, refs, [], int(proto.get("seed", 0)) + i)
    if os.environ.get("SHOTTREE_ROUTE"): backend.pipe._route = None
    img.save(png); stats.update(index=i, n_people=len(refs), prompt=prompt)
    json.dump(stats, open(os.path.join(a.out, f"{i}.json"), "w"))
    print(f"[mht] {i} n={len(refs)} {stats['seconds']:.1f}s", flush=True)
