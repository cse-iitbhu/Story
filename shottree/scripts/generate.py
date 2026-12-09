#!/usr/bin/env python3
"""Generate independent shots using the paper's benchmark layout."""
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
    return ap.parse_args()


def main():
    a = parse()
    expected_mode = "uno_parallel" if a.backbone == "uno" else "parallel"
    if a.mode != expected_mode:
        raise SystemExit(f"{a.backbone} requires --mode {expected_mode} for this release")
    if os.environ.get("SHOTTREE_SMOKE") == "1":
        a.timestamp = "smoke"  # low-res check images never mix with real runs
    sys.path.insert(0, os.path.abspath(a.vistorybench_root))
    from vistorybench.dataset_loader.dataset_load import StoryDataset  # type: ignore

    from shottree.runs import load_yaml, split_ids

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
        fid = [int(raw[i].get("index", i)) for i in range(n)]
        out_dir = os.path.join(outputs_root, method, a.mode, a.language, a.timestamp, sid)
        log_dir = os.path.join(a.logs_root, method, a.mode, a.timestamp, sid)
        os.makedirs(log_dir, exist_ok=True)
        if not a.plan_only:
            os.makedirs(out_dir, exist_ok=True)
        with open(os.path.join(log_dir, "plan.json"), "w") as f:
            json.dump({
                "parents": {str(i): [] for i in range(n)},
                "depth": {str(i): 0 for i in range(n)},
                "levels": [list(range(n))] if n else [],
                "external": {}, "pre_levels": 0,
                "file_index": {str(i): fid[i] for i in range(n)},
                "parent_w": {str(i): None for i in range(n)},
                "story_id": sid, "mode": a.mode, "topology": "parallel", "max_depth": 2,
                "n_chars": {str(i): len(merged[i]["image_paths"]) for i in range(n)},
            }, f, indent=1)
        print(f"[shottree] {method}/{a.mode} story {sid}: {n} shots", flush=True)
        if a.plan_only:
            continue
        for i in range(n):
            out_path = os.path.join(out_dir, f"shot_{fid[i]:02d}.png")
            only = os.environ.get("SHOTTREE_ONLY")
            if only:
                selected = {
                    story: {int(shot) for shot in indices.split(",")}
                    for story, indices in (item.split(":", 1) for item in only.split(";") if ":" in item)
                }
                if fid[i] not in selected.get(sid, set()):
                    continue
            if os.path.isfile(out_path):
                continue
            refs = [x for x in merged[i]["image_paths"] if x and os.path.isfile(x)]
            import torch

            torch.cuda.reset_peak_memory_stats()
            sd = seed + fid[i] if os.environ.get("SHOTTREE_SEED_PER_SHOT") == "1" else seed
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
            img, stats = backend(merged[i]["prompt"], refs, [], sd)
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
            stats.update({"story_id": sid, "shot_index": fid[i], "pos": i, "level": 0, "depth": 0,
                          "parents": [], "external": [], "parent_w": None,
                          "n_chars": len(refs), "mode": a.mode, "seed": seed})
            with open(os.path.join(log_dir, f"shot_{fid[i]:02d}.json"), "w") as f:
                json.dump(stats, f)
            print(f"[shottree] {sid}#{fid[i]:02d} {stats['seconds']:.1f}s", flush=True)


if __name__ == "__main__":
    main()
