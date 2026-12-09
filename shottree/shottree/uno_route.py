"""Amplify (the DIAL operator) for UNO (FLUX.1-dev + UNO LoRA), same rule as OmniGen2 (route.py "dial") and BAGEL.

UNO's sequence in every block (19 double-stream, 38 single-stream) is
    [ text (T) | output latent (n) | ref_0 (r_0) | ref_1 | ... ]
and every attention goes through uno.flux.math.attention(q, k, v, pe), called from uno.flux.modules.layers.
UNO is guidance-distilled: one forward per step, so the grounding branch is that forward.

  grounding  steps [g0, g1): per output token, attention mass on each character reference (heads averaged),
             blocks in the middle band range(nb//4, 3nb//4, 2) of the 57 blocks (same rule as the other models)
  amplify    steps >= r0: logits of output tokens on character k's reference tokens += log(gamma) * S_k(q)
             in all blocks, S_k = acc_k / max(acc_k)
Character references are the first n_char reference images (earlier shots follow them, as in UNOBackend).
UNO has no image guidance, so Guide does not apply; Select is the run's topology.

    backend = attach(backend)   # once; then SHOTTREE_ROUTE=dial [SHOTTREE_ROUTE_GAMMA, _G, _R0] switches it on per run
"""
from __future__ import annotations

import os

import torch
import torch.nn.functional as F

from .bagel_backend import dial_maps, group_mass


class _St:
    cfg = None          # per-shot dict while a routed shot is generated
    block = 0           # attention call index inside the current forward


ST = _St()


def layout_ranges(T: int, n_out: int, rl, nchar: int):
    """key ranges [(a, b)] of the character references in [text | output | refs]."""
    out, a = [], T + n_out
    for j, r in enumerate(rl):
        if j < nchar:
            out.append([(a, a + r)])
        a += r
    return out


def biased_attention(q, k, v, ground=None, bias=None):
    """q, k, v: (B=1, H, L, D) after rope. ground = (acc, ind, q0, n) accumulates in place; bias = (1,1,L,L)."""
    if ground is not None:
        acc, ind, q0, n = ground
        acc += group_mass(q[0, :, q0:q0 + n].transpose(0, 1), k[0].transpose(0, 1), ind, q.shape[-1] ** -0.5)
    return F.scaled_dot_product_attention(q, k, v, attn_mask=bias)


def build_bias(maps, ranges, q0, n, L, dtype, device):
    Lp = (L + 7) // 8 * 8
    full = torch.zeros(1, 1, L, Lp, device=device, dtype=dtype)
    b = full[..., :L]
    for kk, segs in enumerate(ranges):
        col = maps[kk].to(device=device, dtype=dtype)[:, None]
        for a, e in segs:
            b[0, 0, q0:q0 + n, a:e] += col
    return b


def _route_from_env():
    mode = os.environ.get("SHOTTREE_ROUTE")
    if not mode:
        return None
    if mode not in ("dial", "dial_step"):
        raise ValueError(f"UNO port implements SHOTTREE_ROUTE=dial|dial_step only (got {mode})")
    g = os.environ.get("SHOTTREE_ROUTE_G", "0.1:0.3").split(":")
    ev = lambda k: {int(v) for v in os.environ.get(k, "").split(",") if v.strip()}
    return {"mode": mode, "g0": float(g[0]), "g1": float(g[1]), "r0": float(os.environ.get("SHOTTREE_ROUTE_R0", g[1]) or g[1]),
            "gamma": float(os.environ.get("SHOTTREE_ROUTE_GAMMA", "3")),
            "gblocks": ev("SHOTTREE_ROUTE_GBLOCKS"), "blocks": ev("SHOTTREE_ROUTE_BLOCKS"),
            "start": float(os.environ.get("SHOTTREE_ROUTE_START", "0.2"))}


def install(model, layers_module, apply_rope, rearrange):
    """Patch UNO: layers_module.attention -> ours; wrap model.forward to set the layout and count steps."""
    if getattr(model.forward, "_shottree_uno", False):
        return
    nb = len(model.double_blocks) + len(model.single_blocks)
    band = set(range(nb // 4, 3 * nb // 4, 2))

    def attention(q, k, v, pe):
        q, k = apply_rope(q, k, pe)
        c = ST.cfg
        ground = bias = None
        if c is not None and c.get("on") and c.get("mode") == "dial_step":
            i = ST.block                                   # faithful DIAL: previous step's map, refreshed every step
            if c.get("cur_step") != c["step"]:
                c["prev"], c["cur_step"], c["bias"] = c.get("cur"), c["step"], None
                c["cur"] = torch.zeros_like(c["acc"])
            if i in (c.get("gblocks") or band):
                if c.get("ind") is None:
                    ind = torch.zeros(k.shape[2], len(c["ranges"]), device=k.device, dtype=torch.float32)
                    for kk, segs in enumerate(c["ranges"]):
                        for a, e in segs:
                            ind[a:e, kk] = 1.0
                    c["ind"] = ind
                ground = (c["cur"], c["ind"], c["q0"], c["n"])
            if c["step"] >= c["s0"] and c.get("prev") is not None and (not c.get("blocks") or i in c["blocks"]):
                if c.get("bias") is None:
                    c["bias"] = build_bias(dial_maps(c["prev"], c["gamma"]), c["ranges"], c["q0"], c["n"], k.shape[2], q.dtype, q.device)
                    c["bias_steps"] = c.get("bias_steps", 0) + 1
                bias = c["bias"]
        elif c is not None and c.get("on"):
            i = ST.block
            if c["g0"] <= c["step"] < c["g1"] and i in (c.get("gblocks") or band) and os.environ.get("SHOTTREE_ROUTE_UNIFORM") != "1":
                if c.get("ind") is None:
                    ind = torch.zeros(k.shape[2], len(c["ranges"]), device=k.device, dtype=torch.float32)
                    for kk, segs in enumerate(c["ranges"]):
                        for a, e in segs:
                            ind[a:e, kk] = 1.0
                    c["ind"] = ind
                ground = (c["acc"], c["ind"], c["q0"], c["n"])
            elif c["step"] >= c["r0"] and (not c.get("blocks") or i in c["blocks"]):
                if c.get("bias") is None:
                    c["maps"] = dial_maps(torch.ones_like(c["acc"]) if os.environ.get("SHOTTREE_ROUTE_UNIFORM") == "1" else c["acc"], c["gamma"])
                    c["bias"] = build_bias(c["maps"], c["ranges"], c["q0"], c["n"], k.shape[2], q.dtype, q.device)
                bias = c["bias"]
        if c is not None and c.get("on") and c.get("probe_steps") and c["step"] in c["probe_steps"]:
            if c.get("pind") is None or c["pind"].shape[0] != k.shape[2]:
                ind = torch.zeros(k.shape[2], len(c["ranges"]), device=k.device, dtype=torch.float32)
                for kk, segs in enumerate(c["ranges"]):
                    for a, e in segs:
                        ind[a:e, kk] = 1.0
                c["pind"] = ind
            mm = group_mass(q[0, :, c["q0"]:c["q0"] + c["n"]].transpose(0, 1), k[0].transpose(0, 1), c["pind"], q.shape[-1] ** -0.5)
            c["rec"].append({"call": c["step"], "layer": ST.block, "names": [f"ref{j}" for j in range(mm.shape[0])],
                             "maps": mm.view(mm.shape[0], *c["hw"]).cpu().numpy()})
        if bias is None and c is not None and c.get("on") and os.environ.get("SHOTTREE_ROUTE_UNIFORM") == "1":
            _L = k.shape[2]; _zk = (_L, q.dtype, str(q.device))          # same masked kernel at every step and every gamma
            if c.get("zkey") != _zk:
                c["zero"] = torch.zeros(1, 1, _L, (_L + 7) // 8 * 8, device=q.device, dtype=q.dtype)[..., :_L]; c["zkey"] = _zk
            bias = c["zero"]
        ST.block += 1
        x = biased_attention(q, k, v, ground, bias)
        return rearrange(x, "B H L D -> B L (H D)")

    layers_module.attention = attention
    orig = model.forward

    def forward(img, img_ids, txt, txt_ids, timesteps, y, guidance=None, ref_img=None, ref_img_ids=None):
        c = ST.cfg
        ST.block = 0
        if isinstance(ref_img, (list, tuple)) and len(ref_img) == 0:   # shot without any reference: plain FLUX
            ref_img, ref_img_ids = None, None                        # (UNO itself crashes on torch.cat([]))
        if c is not None:
            refs = list(ref_img) if isinstance(ref_img, (list, tuple)) else ([ref_img] if ref_img is not None else [])
            rl = [int(r.shape[1]) for r in refs]
            T, n = int(txt.shape[1]), int(img.shape[1])
            nchar = min(c["n_char"], len(rl))
            c["on"] = nchar > 0 and img.shape[0] == 1
            if c["on"] and "ranges" not in c:
                c.update(ranges=layout_ranges(T, n, rl, nchar), q0=T, n=n,
                         acc=torch.zeros(nchar, n, device=img.device, dtype=torch.float32))
            c["step"] = c.get("step", -1) + 1
            c["hw"] = (int(img_ids[0, :, 1].max()) + 1, int(img_ids[0, :, 2].max()) + 1) if img_ids is not None else (1, n)
        return orig(img=img, img_ids=img_ids, txt=txt, txt_ids=txt_ids, timesteps=timesteps, y=y,
                    guidance=guidance, ref_img=ref_img, ref_img_ids=ref_img_ids)

    forward._shottree_uno = True
    model.forward = forward
    model._shottree_band = sorted(band)


def attach(backend):
    """Wrap UNOBackend.__call__: per shot, SHOTTREE_ROUTE=dial sets the routing state (n_char = character refs)."""
    if getattr(backend, "_uno_route", False):
        return backend
    from einops import rearrange
    import uno.flux.modules.layers as L  # type: ignore
    from uno.flux.math import apply_rope  # type: ignore

    install(backend.pipe.model, L, apply_rope, rearrange)
    call = backend.__call__

    def wrapped(prompt, ref_paths, parent_paths, seed):
        r = _route_from_env()
        pdir = os.environ.get("SHOTTREE_UNO_PROBE")
        if pdir and r is None:                 # probe only: no grounding / bias, record attention maps
            import pickle
            steps = {int(v) for v in os.environ.get("SHOTTREE_UNO_PROBE_STEPS", "2,6,12,18,24").split(",")}
            ST.cfg = {"n_char": len(ref_paths), "g0": 10 ** 9, "g1": 10 ** 9, "r0": 10 ** 9, "gamma": 1.0,
                      "probe_steps": steps, "rec": []}
            try:
                img, stats = call(prompt, ref_paths, parent_paths, seed)
                c = ST.cfg
                if c.get("rec"):
                    os.makedirs(pdir, exist_ok=True)
                    keys = [os.path.basename(os.path.dirname(x)) for x in ref_paths]
                    sid = os.path.basename(os.path.dirname(os.path.dirname(os.path.dirname(ref_paths[0])))) if ref_paths else "x"
                    n = len([f for f in os.listdir(pdir) if f.startswith(sid + "_")])
                    pickle.dump({"rec": c["rec"], "n_char": len(ref_paths), "char_keys": keys, "sid": sid, "prompt": prompt},
                                open(os.path.join(pdir, f"{sid}_{n:02d}.pkl"), "wb"))
                return img, stats
            finally:
                ST.cfg = None
        if r is None:
            return call(prompt, ref_paths, parent_paths, seed)
        N = int(backend.proto["num_steps"])
        ST.cfg = {"n_char": len(ref_paths), "g0": int(round(r["g0"] * N)), "g1": int(round(r["g1"] * N)),
                  "gamma": r["gamma"], "mode": r["mode"], "gblocks": r["gblocks"], "blocks": r["blocks"],
                  "s0": int(round(r["start"] * N))}
        ST.cfg["r0"] = max(ST.cfg["g1"], int(round(r["r0"] * N)))
        try:
            img, stats = call(prompt, ref_paths, parent_paths, seed)
            c = ST.cfg
            if c.get("on") and "acc" in c:
                who = c["acc"].argmax(0)
                stats["route_assigned"] = {"share_tokens": [round(float((who == k).float().mean()), 4)
                                                            for k in range(c["acc"].shape[0])],
                                           "steps": [c["g0"], c["g1"], c["r0"]], "gamma": c["gamma"],
                                           "n_forwards": c["step"] + 1, "mode": c.get("mode"),
                                           "bias_steps": c.get("bias_steps")}
            return img, stats
        finally:
            ST.cfg = None

    backend._uno_route = True
    return _Wrapped(backend, wrapped)


class _Wrapped:
    """backend(...) looks __call__ up on the type, so wrap in an object; other attributes pass through."""

    def __init__(self, inner, call):
        self._inner, self._call = inner, call

    def __call__(self, *a, **kw):
        return self._call(*a, **kw)

    def __getattr__(self, name):
        return getattr(self._inner, name)
