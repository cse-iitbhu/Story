#!/usr/bin/env python3
"""Generate ViStoryBench stories with a given generation topology.

For each story: build the shot plan (parents, levels) from the benchmark's shot
metadata, then generate level by level; a shot's parents are already on disk
when it is generated. Images go to the ViStoryBench layout
    <outputs_root>/<method>/<mode>/en/<timestamp>/<story_id>/shot_XX.png
and the plan + per-shot timing to
    <logs_root>/<method>/<mode>/<timestamp>/<story_id>/{plan.json, shot_XX.json}

    CUDA_VISIBLE_DEVICES=0 python scripts/generate.py --backbone omnigen2 --mode tree --split lite --shard 0/2
    python scripts/generate.py --backbone omnigen2 --mode chain --story_ids 02 --max_shots 4 --timestamp smoke
    python scripts/generate.py --backbone omnigen2 --mode tree --split lite --plan_only   # no GPU: just plans
"""
from __future__ import annotations

import argparse
import json
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)


def parse():
    ap = argparse.ArgumentParser()
    ap.add_argument("--backbone", choices=["omnigen2", "uno", "bagel", "qwenedit"], required=True)
    ap.add_argument("--mode", required=True)
    ap.add_argument("--split", default="lite", choices=["lite", "full", "full_minus_dev", "dev"])
    ap.add_argument("--story_ids", default=None)
    ap.add_argument("--timestamp", default="seed0")
    ap.add_argument("--seed", type=int, default=None)
    ap.add_argument("--shard", default="0/1", help="i/n over stories")
    ap.add_argument("--vistorybench_root", default=os.environ.get("VISTORYBENCH_ROOT", "../vistorybench"))
    ap.add_argument("--dataset_root", default=None)
    ap.add_argument("--outputs_root", default=None)
    ap.add_argument("--logs_root", default=os.path.join(ROOT, "runs", "logs"))
    ap.add_argument("--model_path", default=os.environ.get("OMNIGEN2_MODEL", "OmniGen2/OmniGen2"))
    ap.add_argument("--language", default="en")
    ap.add_argument("--max_shots", type=int, default=None, help="debug: only the first k shots of each story")
    ap.add_argument("--plan_only", action="store_true", help="write plans and stop (no GPU needed)")
    ap.add_argument("--anchors", default=os.path.join(ROOT, "results", "elect_anchors.json"),
                    help="elect: per-story character -> draft shot (scripts/elect_anchors.py)")
    ap.add_argument("--draft_mode", default="parallel", help="elect: run whose images are the drafts")
    ap.add_argument("--draft_timestamp", default="seed0")
    return ap.parse_args()


def main():
    a = parse()
    if os.environ.get("SHOTTREE_SMOKE") == "1":
        a.timestamp = "smoke"  # low-res check images never mix with real runs
    sys.path.insert(0, os.path.abspath(a.vistorybench_root))
    from vistorybench.dataset_loader.dataset_load import StoryDataset  # type: ignore

    from shottree.graph import EdgeWeights, Shot, plan, similarity_matrix
    from shottree.runs import load_yaml, split_ids, topology

    cfg = load_yaml()
    proto = dict(cfg["protocol"].get(a.backbone, {"seed": 0}))
    seed = a.seed if a.seed is not None else proto["seed"]
    method = a.backbone
    dataset_root = a.dataset_root or os.path.join(a.vistorybench_root, "data", "dataset")
    outputs_root = a.outputs_root or os.path.join(a.vistorybench_root, "data", "outputs")
    ds = StoryDataset(os.path.join(dataset_root, "ViStory"))
    all_ids = ds.get_story_name_list(split="full")
    ids = [s.strip() for s in a.story_ids.split(",")] if a.story_ids else split_ids(a.split, all_ids)
    si, sn = (int(x) for x in a.shard.split("/"))
    ids = ids[si::sn]

    backend = None
    if not a.plan_only:
        from shottree.backends import OmniGen2Backend, UNOBackend

        backend = (__import__("shottree.qwenedit_backend", fromlist=["QwenEditBackend"]).QwenEditBackend(proto, cfg["conditioning"]) if a.backbone == "qwenedit" else OmniGen2Backend(a.model_path, proto, cfg["conditioning"]) if a.backbone == "omnigen2"
                   else (__import__("shottree.bagel_backend", fromlist=["BagelBackend"]).BagelBackend(None, proto, cfg["conditioning"]) if a.backbone == "bagel" else UNOBackend(proto, cfg["conditioning"])))
        if a.backbone == "uno":
            from shottree import uno_route
            backend = uno_route.attach(backend)

    for sid in ids:
        story = ds.load_story(sid, a.language)
        merged = ds.story_prompt_merge(story, mode="all")      # prompts + reference paths (official)
        raw = story["shots"]                                    # metadata: characters, scene, camera
        n = len(merged) if a.max_shots is None else min(a.max_shots, len(merged))
        shots = [Shot(i, list(raw[i].get("character_key") or []), str(raw[i].get("scene", "")),
                      str(raw[i].get("camera", ""))) for i in range(n)]
        # Files are named by the dataset's own shot index (1-based in ViStoryBench), because the
        # official evaluator pairs shot_K.png with the shot whose "index" is K. Plans use positions 0..n-1.
        fid = [int(raw[i].get("index", i)) for i in range(n)]
        pos_of = {f: i for i, f in enumerate(fid)}

        def fname(i):
            return f"shot_{fid[i]:02d}.png" if i < len(fid) else f"shot_{int(raw[i]['index']):02d}.png"

        tcfg = topology("omnigen2" if a.backbone in ("bagel", "qwenedit") else a.backbone, a.mode, seed=int(sid) if sid.isdigit() else 0)
        draft_dir = os.path.join(outputs_root, method, a.draft_mode, a.language, a.draft_timestamp, sid)
        if tcfg.kind == "elect":
            if not os.path.isfile(a.anchors):
                print(f"[shottree] {a.mode}: no anchors file {a.anchors}; run scripts/elect_anchors.py "
                      f"after evaluating the {a.draft_mode} run. Skipping.", flush=True)
                return
            with open(a.anchors) as f:
                el = json.load(f).get(sid, {})            # character -> dataset shot index
            full_pos = {int(raw[j].get("index", j)): j for j in range(len(raw))}
            tcfg.anchors = {c: full_pos[int(k)] for c, k in el.items() if int(k) in full_pos}
        p = plan(shots, tcfg)
        # strength of each shot's link to its parents under the *default* edge weights, so
        # that links from every topology are binned on the same scale (help-or-hurt analysis)
        S0 = similarity_matrix(shots, EdgeWeights())
        parent_w = {}
        for i in range(n):
            us = [u for u in p.parents[i] + p.external.get(i, []) if u < n and u != i]
            parent_w[i] = round(float(max(S0[u, i] for u in us)), 4) if us else None
        out_dir = os.path.join(outputs_root, method, a.mode, a.language, a.timestamp, sid)
        log_dir = os.path.join(a.logs_root, method, a.mode, a.timestamp, sid)
        os.makedirs(log_dir, exist_ok=True)
        if not a.plan_only:
            os.makedirs(out_dir, exist_ok=True)
        with open(os.path.join(log_dir, "plan.json"), "w") as f:
            js = p.to_json()
            js.update({"file_index": {str(i): fid[i] for i in range(n)}, "parent_w": {str(k): v for k, v in parent_w.items()}, "story_id": sid, "mode": a.mode, "topology": tcfg.kind, "max_depth": tcfg.max_depth,
                       "n_chars": {str(s.index): len(merged[s.index]["image_paths"]) for s in shots}})
            json.dump(js, f, indent=1)
        print(f"[shottree] {method}/{a.mode} story {sid}: {n} shots, {p.n_levels} levels", flush=True)
        if a.plan_only:
            continue
        for lvl, members in enumerate(p.levels):
            for i in members:
                out_path = os.path.join(out_dir, fname(i))
                _only = os.environ.get("SHOTTREE_ONLY")
                if _only:
                    _sel = {kv.split(":")[0]: {int(x) for x in kv.split(":")[1].split(",")} for kv in _only.split(";") if ":" in kv}
                    if fid[i] not in _sel.get(sid, set()):
                        continue
                if os.path.isfile(out_path):
                    continue
                parents = [os.path.join(out_dir, fname(u)) for u in p.parents[i]]
                parents += [os.path.join(draft_dir, f"shot_{int(raw[u].get('index', u)):02d}.png")
                            for u in p.external.get(i, [])]
                missing = [x for x in parents if not os.path.isfile(x)]
                if missing:
                    raise RuntimeError(f"parent image missing for {sid}#{i}: {missing}")
                refs = [x for x in merged[i]["image_paths"] if x and os.path.isfile(x)]
                if os.environ.get("SHOTTREE_REF_PERMUTE") == "1" and len(refs) >= 2:   # kill test: rotate reference order, text unchanged
                    assert not os.environ.get("SHOTTREE_ROUTE"), "PERMUTE only for plain runs"
                    refs = refs[1:] + refs[:1]
                if os.environ.get("SHOTTREE_REFDUP") == "1":                         # control: each reference twice
                    assert not os.environ.get("SHOTTREE_ROUTE"), "REFDUP only for plain runs"
                    refs = [r for r in refs for _ in (0, 1)]
                _g = os.environ.get("SHOTTREE_GATE")
                if _g and parents and (parent_w[i] is None or parent_w[i] < float(_g)):
                    parents = []
                if os.environ.get("SHOTTREE_CROP_SRC") == "first":
                    from shottree.ctx import character_crops
                    _keys = [k.strip() for k in (raw[i].get("character_key") or [])]
                    _cref = dict(zip(_keys, merged[i]["image_paths"]))
                    parents = []
                    for _c in _keys:
                        _j = next((j for j in range(i) if _c in [k.strip() for k in shots[j].characters]), None)
                        if _j is not None and _c in _cref:
                            parents += character_crops(os.path.join(draft_dir, f"shot_{fid[_j]:02d}.png"),
                                                       {_c: _cref[_c]}, os.path.join(log_dir, "crops"))
                    if parents and not getattr(backend, "_crop_cond", False):
                        backend.cond = dict(backend.cond,
                            omnigen2_suffix_parent=" The first pictures are reference images of the characters, and the last picture shows one of these characters as drawn in an earlier shot of the same story; keep its appearance, not its pose.",
                            omnigen2_suffix_parents=" The first pictures are reference images of the characters, and the last {k} pictures show these characters as drawn in an earlier shot of the same story; keep their appearance, not their pose.")
                        backend._crop_cond = True
                if os.environ.get("SHOTTREE_CROP") == "1" and parents:
                    from shottree.ctx import character_crops
                    _keys = [k.strip() for k in (raw[i].get("character_key") or [])]
                    _cref = dict(zip(_keys, merged[i]["image_paths"]))
                    _new = []
                    for _u in p.parents[i]:
                        _sh = {k: _cref[k] for k in shots[_u].characters if k.strip() in _cref and k in _keys}
                        _new += (list(_sh.values()) if os.environ.get("SHOTTREE_CROP_SRC") == "ref" else
                                 character_crops(os.path.join(out_dir, fname(_u)), _sh, os.path.join(log_dir, "crops")))
                    parents = _new
                    if not getattr(backend, "_crop_cond", False):
                        backend.cond = dict(backend.cond,
                            omnigen2_suffix_parent=" The first pictures are reference images of the characters, and the last picture shows one of these characters as drawn in an earlier shot of the same story; keep its appearance, not its pose.",
                            omnigen2_suffix_parents=" The first pictures are reference images of the characters, and the last {k} pictures show these characters as drawn in an earlier shot of the same story; keep their appearance, not their pose.")
                        backend._crop_cond = True
                import torch

                torch.cuda.reset_peak_memory_stats()
                sd = seed + fid[i] if os.environ.get("SHOTTREE_SEED_PER_SHOT") == "1" else seed
                if os.environ.get("SHOTTREE_BIND") == "1":
                    if not hasattr(backend, "_cond0"):
                        backend._cond0 = dict(backend.cond)
                    _nm = []
                    for _k, _n in zip(raw[i].get("character_key") or [], raw[i].get("character_name") or []):
                        _nm.append(str(_n).strip() or str(_k).strip())
                    _nm = _nm[:len(refs)]
                    _b = " ".join(f"Image {j + 1} shows {n}." for j, n in enumerate(_nm))
                    _np = min(len(parents), backend.cond["max_total_images"] - len(refs)) if "max_total_images" in backend.cond else len(parents)
                    _e = ""
                    if _np == 1:
                        _e = f" Image {len(refs) + 1} is an earlier shot of the same story; use it only for the look of the characters and the drawing style, not for the composition."
                    elif _np > 1:
                        _e = f" Images {len(refs) + 1} to {len(refs) + _np} are earlier shots of the same story; use them only for the look of the characters and the drawing style, not for the composition."
                    backend.cond = dict(backend._cond0, omnigen2_suffix_no_parent=" " + _b,
                                        omnigen2_suffix_parent=" " + _b + _e, omnigen2_suffix_parents=" " + _b + _e)
                if os.environ.get("SHOTTREE_RA_GAMMA") is not None:
                    from shottree import refattn
                    refattn.install(backend.pipe)
                    backend.pipe._ra = {"n_char": len(refs), "gamma": float(os.environ["SHOTTREE_RA_GAMMA"]),
                                         "alpha": float(os.environ.get("SHOTTREE_RA_ALPHA", "1")),
                                         "ctx": float(os.environ.get("SHOTTREE_RA_CTX", "0")),
                                         "layer_lo": int(os.environ.get("SHOTTREE_RA_LAYERS", "0:1000000").split(":")[0]),
                                         "layer_hi": int(os.environ.get("SHOTTREE_RA_LAYERS", "0:1000000").split(":")[1])}
                if os.environ.get("SHOTTREE_RA_PROBE"):
                    from shottree import refattn
                    refattn.install(backend.pipe)
                    _st = os.environ.get("SHOTTREE_RA_PROBE_STEPS", "0,5,10,15,20,25,30,40,49")
                    backend.pipe._ra_probe = {"layers": None, "steps": set(int(x) for x in _st.split(",")), "rec": []}
                    if os.environ.get("SHOTTREE_RA_PROBE_BOXES"):
                        import json as _js
                        _bx = _js.load(open(os.path.join(os.environ["SHOTTREE_RA_PROBE_BOXES"], "metrics", "cids", "story_results.json")))
                        _sv = _bx.get(sid, {}).get(f"shot-{fid[i]}", {})
                        _ks = [k.strip() for k in (raw[i].get("character_key") or [])][:len(refs)]
                        backend.pipe._ra_probe["boxes"] = {j: _sv[k]["box"] for j, k in enumerate(_ks)
                                                         if isinstance(_sv.get(k), dict) and isinstance(_sv[k].get("box"), list)}
                        backend.pipe._ra_probe["char_keys"] = _ks
                if os.environ.get("SHOTTREE_MECH"):
                    from shottree import mech
                    mech.install(backend.pipe)
                    backend.pipe._mech = {"dir": os.path.join(os.environ["SHOTTREE_MECH"], f"{sid}_{fid[i]:02d}"),
                                          "steps": set(int(x) for x in os.environ.get("SHOTTREE_MECH_STEPS", "5,10,15,20,25,30,35,40,45,49").split(","))}
                if os.environ.get("SHOTTREE_ROUTE") and a.backbone == "omnigen2":
                    from shottree import route as _rt
                    _rt.install(backend.pipe)
                    _g = os.environ.get("SHOTTREE_ROUTE_G", "0.1:0.3").split(":")
                    backend.pipe._route = {"mode": os.environ["SHOTTREE_ROUTE"], "n_char": len(refs),
                        "n_steps": int(backend.proto.get("num_inference_steps", 50)), "g0": float(_g[0]), "g1": float(_g[1]),
                        "beta": float(os.environ.get("SHOTTREE_ROUTE_BETA", "3")), "thr": float(os.environ.get("SHOTTREE_ROUTE_THR", "0.5")),
                        "gamma": float(os.environ.get("SHOTTREE_ROUTE_GAMMA", "1")), "norm": os.environ.get("SHOTTREE_ROUTE_NORM", "share"), "margin": float(os.environ.get("SHOTTREE_ROUTE_MARGIN", "1.0")), "conserve": os.environ.get("SHOTTREE_ROUTE_CONSERVE", "0") == "1"}
                    backend.pipe._route["names"] = [cp.split(" is ")[0].strip() for cp, x in zip(merged[i]["char_prompt"], merged[i]["image_paths"]) if x and os.path.isfile(x)]
                    backend.pipe._route["sid"] = sid
                    assert len(backend.pipe._route["names"]) == len(refs), ("one name per reference", backend.pipe._route["names"], refs)
                if a.backbone == "bagel":
                    backend.names = [cp.split(" is ")[0].strip() for cp, x in zip(merged[i]["char_prompt"], merged[i]["image_paths"]) if x and os.path.isfile(x)]
                if os.environ.get("SHOTTREE_CTXROLE") and a.backbone == "omnigen2" and getattr(backend.pipe, "_route", None) is not None:
                    import torch as _t
                    _accp = lambda q: os.path.join(log_dir, os.path.basename(q).replace(".png", ".acc.pt"))
                    backend.pipe._route.update(ctx=[(_t.load(_accp(q), map_location="cpu") if os.path.isfile(_accp(q)) else None) for q in parents],
                        cast=list(refs), ctxrole=os.environ["SHOTTREE_CTXROLE"], ctx_beta=float(os.environ.get("SHOTTREE_CTX_BETA", "10")))
                img, stats = backend(merged[i]["prompt"], refs, parents, sd)
                if os.environ.get("SHOTTREE_PROFILE_SAVE") and a.backbone == "omnigen2" and len(refs) == 1:
                    _acc = backend.pipe._route.get("acc"); _gk = getattr(_acc, "_gk", None)
                    assert _gk is not None, "PROFILE_SAVE needs SHOTTREE_ROUTE_KEYSEL=1 (key accumulator) and grounding"
                    _w = _acc[0].float(); _prof = (_w[:, None] * _gk).sum(0) / _w.sum().clamp_min(1e-12)
                    _d = os.path.join(os.environ["SHOTTREE_PROFILE_SAVE"], str(sid)); os.makedirs(_d, exist_ok=True)
                    __import__("torch").save({"name": backend.pipe._route['names'][0], "sid": sid, "shot": int(fid[i]), "profile": _prof.cpu(),
                                              "acc_sum": float(_acc.sum())}, os.path.join(_d, f"{backend.pipe._route['names'][0]}__{int(fid[i]):02d}.pt"))
                if os.environ.get("SHOTTREE_ROUTE") == "dial" and a.backbone == "omnigen2" and getattr(backend.pipe, "_route", None) and "acc" in backend.pipe._route:
                    import torch as _t
                    _r = backend.pipe._route
                    _t.save({"acc": _r["acc"].detach().float().cpu(), "hw": tuple(_r.get("hw", ())), "keys": list(refs)[: _r["acc"].shape[0]]},
                            os.path.join(log_dir, fname(i).replace(".png", ".acc.pt")))
                    stats["ctx_stats"] = _r.get("ctx_stats", {})
                if os.environ.get("SHOTTREE_ROUTE") and a.backbone == "omnigen2":
                    stats["route_assigned"] = {str(k): v for k, v in (backend.pipe._route or {}).get("assigned", {}).items()}
                    backend.pipe._route = None
                img.save(out_path)
                if os.environ.get("SHOTTREE_MECH"):
                    backend.pipe._mech = None
                if os.environ.get("SHOTTREE_RA_PROBE"):
                    import pickle
                    os.makedirs(os.environ["SHOTTREE_RA_PROBE"], exist_ok=True)
                    with open(os.path.join(os.environ["SHOTTREE_RA_PROBE"], f"{sid}_{fid[i]:02d}.pkl"), "wb") as _f:
                        pickle.dump({"rec": backend.pipe._ra_probe["rec"], "n_char": len(refs), "parents": len(parents),
                                     "ra": getattr(backend.pipe, "_ra", None), "sid": sid, "shot": fid[i],
                                         "char_keys": backend.pipe._ra_probe.get("char_keys"), "boxes": backend.pipe._ra_probe.get("boxes")}, _f)
                    backend.pipe._ra_probe = None
                stats.update({"story_id": sid, "shot_index": fid[i], "pos": i, "level": lvl, "depth": p.depth[i],
                              "parents": p.parents[i], "external": p.external.get(i, []),
                              "parent_w": parent_w[i], "n_chars": len(refs), "mode": a.mode, "seed": seed})
                with open(os.path.join(log_dir, f"shot_{fid[i]:02d}.json"), "w") as f:
                    json.dump(stats, f)
                print(f"[shottree] {sid}#{fid[i]:02d} L{lvl} parents={p.parents[i]} {stats['seconds']:.1f}s", flush=True)


if __name__ == "__main__":
    main()
