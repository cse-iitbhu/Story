"""Role-aware grounded routing (training-free) for OmniGen2's joint attention.

Two phases inside the denoising of ONE shot (no layout, no detector, no text tokens):

1. Grounding (steps in [g0, g1)): for every output token, accumulate how much attention it pays to each
   character reference (text-conditioned branch, a band of middle joint layers). This gives, per shot,
   a map of where the model itself places each character.
2. Routing (steps >= g1): each output token is assigned to the character whose reference it attends to
   most, if that character's share is >= thr. In all branches that contain the character references:
     mode "route" (ours)   : assigned tokens get a logit offset of -beta on the OTHER characters' references
                              (they read identity only from their own character); unassigned tokens and
                              context references (earlier shots) are untouched.
     mode "isgm" (baseline, naive port of intrinsic subject-grounding from video, arXiv 2609.11507):
                              every output token gets +gamma*log(eps + map_k) on reference k, with map_k
                              the normalised grounding map of character k (boost by own map, no roles).

     mode "project" (ours, closed loop): for every assigned token, in every layer / step / head, the attention row p
                              is replaced by its minimum-KL (I-)projection onto {mass on other characters' references
                              = 0, mass on everything outside the character references unchanged}. Closed form:
                              zero the other characters' references and rescale the own reference by (o + x) / o
                              (o, x = current own / other-character mass); within-group distributions are unchanged.
                              Exact at every step (no offsets calibrated at grounding time, no beta).
                              With SHOTTREE_ROUTE_KAPPA = kappa > 1 the own-reference mass target becomes
                              m* = min(kappa (o + x), cap) and the rest is scaled by (1 - m*) / r (targeted, budgeted
                              amplification); SHOTTREE_ROUTE_R0 = first step (fraction) at which it is applied.

    install(pipe)
    pipe._route = {"mode": "route", "n_char": 2, "n_steps": 50, "g0": 0.1, "g1": 0.3, "beta": 3.0, "thr": 0.5}
    pipe._route = None   # off

With n_char < 2 ("route") the shot is generated unchanged.
"""
from __future__ import annotations

import math
import os

import torch
import torch.nn.functional as F


def install(pipe) -> None:
    tr0 = pipe.transformer
    if getattr(pipe, "_route_installed", False) and getattr(tr0.forward, "_shottree_wrap", None) == "_route_installed":
        return
    pipe._route_installed = True
    pipe._route = None
    tr = pipe.transformer
    orig_forward = tr.forward
    st = _St()
    nl = len(tr.layers)
    procs = [_Proc(st, i) for i in range(nl)]

    def _forward(hidden_states, timestep, text_hidden_states, freqs_cis, text_attention_mask,
                 ref_image_hidden_states=None, *args, **kw):
        cfg = getattr(pipe, "_route", None)
        has_refs = ref_image_hidden_states is not None and len(ref_image_hidden_states) == 1 \
            and ref_image_hidden_states[0] is not None and len(ref_image_hidden_states[0]) > 0
        if not cfg or not has_refs or len(text_attention_mask) != 1:
            return orig_forward(hidden_states, timestep, text_hidden_states, freqs_cis, text_attention_mask,
                                ref_image_hidden_states, *args, **kw)
        p = tr.config.patch_size
        refs = ref_image_hidden_states[0]
        rl = [(r.shape[-2] // p) * (r.shape[-1] // p) for r in refs]
        x = hidden_states[0]
        hw = (x.shape[-2] // p, x.shape[-1] // p)
        n_out = hw[0] * hw[1]
        T = int(text_attention_mask[0].sum())
        L = T + sum(rl) + n_out
        nchar = min(int(cfg.get("n_char", len(rl))), len(rl))
        mode = cfg.get("mode", "route")
        if nchar < (2 if mode in ("route", "project") else 1):
            return orig_forward(hidden_states, timestep, text_hidden_states, freqs_cis, text_attention_mask,
                                ref_image_hidden_states, *args, **kw)
        if "bias_layers" not in cfg:            # per-shot options (atlas-chosen blocks; faithful DIAL start)
            ev = lambda k: [int(v) for v in os.environ.get(k, "").split(",") if v.strip()]
            cfg["bias_layers"] = set(ev("SHOTTREE_ROUTE_BLOCKS"))            # empty = all blocks
            if ev("SHOTTREE_ROUTE_GBLOCKS"):
                cfg["ground_layers"] = ev("SHOTTREE_ROUTE_GBLOCKS")
            cfg["start"] = float(os.environ.get("SHOTTREE_ROUTE_START", "0.2"))
        cfg["T_max"] = max(cfg.get("T_max", 0), T)
        pos = T == cfg["T_max"]
        if pos:
            cfg["step"] = cfg.get("step", -1) + 1
        step, N = cfg.get("step", 0), int(cfg.get("n_steps", 50))
        g0, g1 = int(round(cfg.get("g0", 0.1) * N)), int(round(cfg.get("g1", 0.3) * N))
        if os.environ.get("SHOTTREE_PROFILE_SAVE"):   # rehearsal: ground every step, never amplify
            g0, g1 = 0, N + 1
        st.layout = (T, rl, n_out, nchar)
        st.ground = None
        st.bias = None
        st.proj = None
        st.pos, st.step, st.cfg = pos, step, cfg
        st.bias_layers = cfg["bias_layers"]
        if mode == "dial_step":
            gl = set(cfg.get("ground_layers") or range(nl // 4, 3 * nl // 4, 2))
            if pos:
                if cfg.get("cur_step") != step:             # new step: last step's map becomes the guide
                    st_ = cfg.setdefault("assigned", {})
                    if cfg.get("cur") is not None and float(cfg["cur"].sum()) > 0:
                        cfg["prev"] = cfg["cur"]; st_["maps_valid"] = st_.get("maps_valid", 0) + 1
                    else:                                    # cached step (no attention computed): keep the last valid map
                        st_["maps_empty"] = st_.get("maps_empty", 0) + 1
                    cfg["cur_step"] = step
                    cfg["cur"] = torch.zeros(nchar, n_out, device=x.device, dtype=torch.float32)
                    cfg["bias"] = {}
                st.ground, st.ground_layers = cfg["cur"], gl
            if step >= int(round(cfg["start"] * N)) and cfg.get("prev") is not None:
                cache = cfg.setdefault("bias", {})
                if (T, L) not in cache:
                    cfg["acc"] = cfg["prev"]
                    cache[(T, L)] = _build_bias(cfg, T, rl, n_out, nchar, x.device, text_hidden_states.dtype, "dial")
                    st_ = cfg.setdefault("assigned", {}); st_["bias_steps"] = st_.get("bias_steps", 0) + 1
                st.bias = cache[(T, L)]
        elif g0 <= step < g1 and pos:
            if "acc" not in cfg:
                cfg["acc"] = torch.zeros(nchar, n_out, device=x.device, dtype=torch.float32)
            if os.environ.get("SHOTTREE_ROUTE_UNIFORM") != "1":     # uniform mode never uses the maps: skip grounding
                st.ground = cfg["acc"]
                st.ground_layers = set(cfg.get("ground_layers") or range(nl // 4, 3 * nl // 4, 2))
        elif mode == "project":
            if "kappa" not in cfg:                              # strength / cap / start, fixed for the shot
                cfg["kappa"] = float(os.environ.get("SHOTTREE_ROUTE_KAPPA", "1"))
                cfg["cap"] = float(os.environ.get("SHOTTREE_ROUTE_CAP", "0.9"))
                cfg["r0"] = float(os.environ.get("SHOTTREE_ROUTE_R0", str(cfg.get("g1", 0.3))))
            if step >= max(g1, int(round(cfg["r0"] * N))) and "acc" in cfg:
                if "proj" not in cfg:
                    cfg["proj"] = _assign(cfg, nchar)
                    cfg["assigned"].update({"kappa": cfg["kappa"], "cap": cfg["cap"], "r0": cfg["r0"]})
                st.proj = cfg["proj"]
                st.trace_layer = nl // 2
        if st.proj is None and mode != "dial_step":   # dial / route / isgm bias, and context roles at every step
            amp_on = step >= g1 and "acc" in cfg and (
                mode != "dial" or step >= int(round(float(os.environ.get("SHOTTREE_ROUTE_R0", "0") or 0) * N)))
            ctx_on = bool(cfg.get("ctx")) and len(rl) > nchar and cfg.get("ctxrole")
            if amp_on or ctx_on:
                key = (T, L, amp_on)
                cache = cfg.setdefault("bias", {})
                if key not in cache:
                    if amp_on:
                        b = _build_bias(cfg, T, rl, n_out, nchar, x.device, text_hidden_states.dtype, mode)
                    else:
                        Lp = (L + 7) // 8 * 8
                        b = torch.zeros(1, 1, L, Lp, device=x.device, dtype=text_hidden_states.dtype)[..., :L]
                    if ctx_on:
                        rhw = [(r.shape[-2] // p, r.shape[-1] // p) for r in refs]
                        ctx_bias(b, cfg, T, rl, rhw, n_out, nchar, amp_on)
                    cache[key] = b
                st.bias = cache[key]
        cfg["hw"] = hw
        if st.ground is None and st.bias is None and st.proj is None:
            if os.environ.get("SHOTTREE_ATTN_DUMP"):            # dump-only step: keep the model's own processors, wrap them to read
                saved = [layer.attn.processor for layer in tr.layers]
                for i_, layer in enumerate(tr.layers):
                    layer.attn.processor = _DumpWrap(saved[i_], st, i_)
                try:
                    return orig_forward(hidden_states, timestep, text_hidden_states, freqs_cis, text_attention_mask,
                                        ref_image_hidden_states, *args, **kw)
                finally:
                    for layer, pr in zip(tr.layers, saved):
                        layer.attn.processor = pr
            return orig_forward(hidden_states, timestep, text_hidden_states, freqs_cis, text_attention_mask,
                                ref_image_hidden_states, *args, **kw)
        saved = [layer.attn.processor for layer in tr.layers]
        for layer, pr in zip(tr.layers, procs):
            layer.attn.processor = pr
        try:
            return orig_forward(hidden_states, timestep, text_hidden_states, freqs_cis, text_attention_mask,
                                ref_image_hidden_states, *args, **kw)
        finally:
            for layer, pr in zip(tr.layers, saved):
                layer.attn.processor = pr
            st.ground = None
            st.bias = None
            st.proj = None

    _forward._shottree_wrap = "_route_installed"
    tr.forward = _forward


@torch.no_grad()
def _build_bias(cfg, T, rl, n_out, nchar, dev, dtype, mode):
    acc = cfg["acc"]                                           # nchar x n_out
    share = acc / acc.sum(0, keepdim=True).clamp_min(1e-12)
    L = T + sum(rl) + n_out
    Lp = (L + 7) // 8 * 8
    full = torch.zeros(1, 1, L, Lp, device=dev, dtype=dtype)
    bias = full[..., :L]
    q0 = T + sum(rl)
    starts = [T + sum(rl[:j]) for j in range(len(rl))]
    stats = {}
    if mode == "route":
        beta, thr = float(cfg.get("beta", 3.0)), float(cfg.get("thr", 0.5))
        if cfg.get("norm", "share") == "z":
            # per-character z-score of its own map; assign only above the map's mean and with a margin
            z = (acc - acc.mean(1, keepdim=True)) / acc.std(1, keepdim=True).clamp_min(1e-12)
            top2 = z.topk(2, dim=0).values if nchar >= 2 else torch.cat([z, z], 0)
            who = z.argmax(0)
            sel = (top2[0] > 0) & ((top2[0] - top2[1]) >= float(cfg.get("margin", 1.0)))
        else:
            conf, who = share.max(0)
            sel = conf >= thr
        for k in range(nchar):
            rows = torch.nonzero((who == k) & sel).flatten() + q0
            stats[k] = int(rows.numel())
            if rows.numel() == 0:
                continue
            for j in range(nchar):
                if j != k:
                    bias[0, 0, rows, starts[j]:starts[j] + rl[j]] = -beta
            if cfg.get("conserve", False):
                # mass-conserving transfer: the mass removed from the other characters' references goes to
                # the own reference (softmax closed form). o, x = own / other reference mass of each token,
                # measured during grounding; ratio clamped for tokens with almost no own-reference mass.
                tok = rows - q0
                o = acc[k, tok]
                x = acc[:, tok].sum(0) - o
                ratio = (x / o.clamp_min(1e-12)).clamp(max=float(cfg.get("max_ratio", 20.0)))
                boost = torch.log1p(ratio * (1.0 - math.exp(-beta))).to(dtype)
                bias[0, 0, rows, starts[k]:starts[k] + rl[k]] = boost[:, None]
                stats[f"boost{k}"] = round(float(boost.float().mean()), 3)
    elif mode == "dial":
        # faithful port of DIAL phase I (arXiv 2609.11507, Eq. 6-7): every output token q gets
        # + log(gamma) * S_k(q) on subject k's reference keys, S_k = grounding map of k normalised by its max;
        # boost only, no exclusion of other subjects, no mass target. Same grounding maps / window as "project".
        lg = math.log(float(cfg.get("gamma", 3.0)))
        _hv = __import__("os").environ.get("SHOTTREE_ROUTE_HARD", "")
        _hard = _hv in ("1", "otsu")
        if _hv == "1":   # hard per-character mask: each token owned by at most one character (z-score + margin)
            _lab = token_labels(acc, margin=float(__import__("os").environ.get("SHOTTREE_ROUTE_MARGIN", 1.0)))
        elif _hv == "otsu":   # token -> character with the highest normalised map, if above that character's Otsu threshold
            _nm = acc.float() / acc.float().amax(1, keepdim=True).clamp_min(1e-12)
            _thr = []
            for _x in _nm:
                _h = torch.histc(_x, bins=64, min=0.0, max=1.0); _p = _h / _h.sum().clamp_min(1e-12)
                _w = torch.cumsum(_p, 0); _mu = torch.cumsum(_p * torch.arange(64, device=_x.device, dtype=_p.dtype), 0)
                _sb = (_mu[-1] * _w - _mu) ** 2 / (_w * (1 - _w)).clamp_min(1e-12)
                _thr.append((_sb.argmax().float() + 1) / 64)
            _thr = torch.stack(_thr)
            _own = _nm.argmax(0)
            _lab = torch.where(_nm.gather(0, _own[None])[0] > _thr[_own], _own, torch.full_like(_own, -1))
        for k in range(nchar):
            mk = acc[k] / acc[k].max().clamp_min(1e-12)
            if _hard:
                mk = (_lab == k).to(acc.dtype); stats[f"hard{k}"] = round(float(mk.mean()), 3)
            if __import__("os").environ.get("SHOTTREE_ROUTE_UNIFORM") == "1":   # control: no per-character map
                mk = torch.ones_like(mk)
            bias[0, 0, q0:L, starts[k]:starts[k] + rl[k]] = (lg * mk).to(dtype)[:, None]
            if __import__("os").environ.get("SHOTTREE_ROUTE_KEYSEL") == "1":
                _gk = getattr(acc, "_gk", None)
                assert _hard and _gk is not None and tuple(_gk.shape) == (n_out, sum(rl)), \
                    ("KEYSEL needs SHOTTREE_ROUTE_HARD and the grounding key accumulator", _hard, None if _gk is None else tuple(_gk.shape))
                _o = starts[k] - T
                _G = _gk[:, _o:_o + rl[k]]                                   # output tokens x reference tokens of k
                _own = (_lab == k)
                if bool(_own.any()):
                    _so, _sa = _G[_own].mean(0), _G.mean(0)                  # attention from own region / from whole image
                    _rho = float(__import__("os").environ.get("SHOTTREE_ROUTE_KEEP", 0.3))
                    _keep = (_so > _sa) & (_so >= torch.quantile(_so, 1.0 - _rho))
                else:                                                         # character not located: leave its reference untouched
                    _keep = torch.ones(rl[k], dtype=torch.bool, device=_G.device)
                _blk = torch.where(_own[:, None] & _keep[None, :], torch.tensor(lg, device=_G.device),
                                   torch.where(_keep[None, :], torch.tensor(0.0, device=_G.device), torch.tensor(-1e4, device=_G.device)))
                bias[0, 0, q0:L, starts[k]:starts[k] + rl[k]] = _blk.to(dtype)
                stats[f"keep{k}"] = round(float(_keep.float().mean()), 3)
                _d = __import__("os").environ.get("SHOTTREE_KEYSEL_DUMP")
                if _d:
                    __import__("os").makedirs(_d, exist_ok=True)
                    torch.save({"k": k, "rl": list(rl), "keep": _keep.cpu(), "own_att": _so.cpu() if bool(_own.any()) else None,
                                "all_att": _G.mean(0).cpu(), "own_frac": float(_own.float().mean())},
                               f"{_d}/char{k}_{int(__import__('time').time() * 1000)}.pt")
    else:                                                      # naive ISGM-style boost
        gamma, eps = float(cfg.get("gamma", 1.0)), float(cfg.get("eps", 1e-2))
        for k in range(nchar):
            mk = acc[k] / acc[k].max().clamp_min(1e-12)
            col = (gamma * torch.log(eps + mk)).to(dtype)      # <= 0, 0 where grounded
            bias[0, 0, q0:L, starts[k]:starts[k] + rl[k]] = col[:, None]
    _pu = __import__("os").environ.get("SHOTTREE_PROFILE_USE")
    if mode == "dial" and _pu:   # cast rehearsal
        _os = __import__("os"); _names = cfg.get("names"); _sid = str(cfg.get("sid"))
        assert _names is not None and len(_names) >= nchar, ("PROFILE_USE needs character names in the route cfg", _names, nchar)
        _lg = math.log(float(cfg.get("gamma", 3.0))); _cap = float(_os.environ.get("SHOTTREE_PROFILE_CAP", 3.0))
        _d = _os.path.join(_pu, _sid)
        for k in range(nchar):
            _fs = sorted(f for f in _os.listdir(_d) if f.startswith(_names[k] + "__")) if _os.path.isdir(_d) else []
            _ps = [torch.load(_os.path.join(_d, f), map_location="cpu")["profile"].float() for f in _fs]
            _ps = [p for p in _ps if p.numel() == rl[k] and bool(torch.isfinite(p).all()) and float(p.sum()) > 0]
            if _ps:   # water-filling: scale s with mean(min(s * profile, cap)) == 1 -> same average strength as uniform
                _p = torch.stack(_ps).mean(0).double(); _lo, _hi = 0.0, 1.0
                while float(torch.clamp(_hi * _p, max=_cap).mean()) < 1.0: _hi *= 2.0
                for _ in range(60):
                    _mid = 0.5 * (_lo + _hi)
                    if float(torch.clamp(_mid * _p, max=_cap).mean()) < 1.0: _lo = _mid
                    else: _hi = _mid
                _w = torch.clamp(_hi * _p, max=_cap).float()
            else:
                _w = torch.ones(rl[k])
            bias[0, 0, q0:L, starts[k]:starts[k] + rl[k]] = (_lg * _w).to(device=bias.device, dtype=dtype)[None, :]
            stats[f"prof{k}"] = len(_ps); stats[f"pw{k}"] = round(float(_w.mean()), 3)
    cfg.setdefault("assigned", stats)
    return bias


def token_labels(acc, margin=1.0):
    """Per-token character label from grounding maps (z-score per character, winner > 0 and a margin over the
    runner-up; one character: z >= margin). acc: K x n. Returns n labels in {-1, 0..K-1}."""
    z = (acc - acc.mean(1, keepdim=True)) / acc.std(1, keepdim=True).clamp_min(1e-12)
    if acc.shape[0] == 1:
        return torch.where(z[0] >= margin, torch.zeros_like(z[0], dtype=torch.long), torch.full_like(z[0], -1, dtype=torch.long))
    top2 = z.topk(2, dim=0).values
    who = z.argmax(0)
    sel = (top2[0] > 0) & ((top2[0] - top2[1]) >= margin)
    return torch.where(sel, who, torch.full_like(who, -1))


def resize_labels(lab, hw_from, hw_to):
    """nearest-neighbour resampling of a flat label grid."""
    g = lab.view(1, 1, *hw_from).float()
    return F.interpolate(g, size=hw_to, mode="nearest").view(-1).long()


@torch.no_grad()
def ctx_bias(b, cfg, T, rl, rhw, n_out, nchar, amp_on):
    """Role-aware attention to earlier shots (in place on bias b, 1 x 1 x L x L).
    Each token of an earlier shot gets a role from that shot's own grounding when it was generated
    (cfg["ctx"][j] = {"acc": K_j x n_j, "hw": (h, w), "keys": [ref path per row]}):
      a character absent from the current cast -> -beta for every output token (all steps): cast leakage source;
      a character of the current cast        -> + log(gamma) * S_k(q) for output tokens q, S_k = the current shot's
                                                 grounding map of that character (from r0, as for its reference);
      unassigned (background)               -> unchanged (setting / style continuity).
    cfg["ctxrole"] in {"both", "block", "amp"} selects the parts (ablation)."""
    role = cfg.get("ctxrole", "both")
    beta = float(cfg.get("ctx_beta", 10.0))
    lg = math.log(float(cfg.get("gamma", 3.0)))
    q0 = T + sum(rl)
    cast = list(cfg.get("cast") or [])
    stats = cfg.setdefault("ctx_stats", {})
    for j, c in enumerate(cfg["ctx"]):
        ri = nchar + j
        if c is None or ri >= len(rl):
            continue
        lab = token_labels(c["acc"].float().to(b.device), float(cfg.get("margin", 1.0)))
        lab = resize_labels(lab, tuple(c["hw"]), rhw[ri])
        s0 = T + sum(rl[:ri])
        for kp, key in enumerate(c["keys"]):
            cols = torch.nonzero(lab == kp).flatten() + s0
            if cols.numel() == 0:
                continue
            if key in cast[:nchar]:
                k = cast.index(key)
                stats[f"p{j}_same_{k}"] = int(cols.numel())
                if amp_on and role in ("both", "amp") and "acc" in cfg:
                    mk = cfg["acc"][k] / cfg["acc"][k].max().clamp_min(1e-12)
                    b[0, 0, q0:q0 + n_out, cols] += (lg * mk).to(b.dtype)[:, None]
            else:
                stats[f"p{j}_absent"] = stats.get(f"p{j}_absent", 0) + int(cols.numel())
                if role in ("both", "block"):
                    b[0, 0, q0:q0 + n_out, cols] -= beta


@torch.no_grad()
def _assign(cfg, nchar):
    """token -> character assignment from the grounding maps; identical rule to _build_bias (route mode)."""
    acc = cfg["acc"]
    if cfg.get("norm", "share") == "z":
        z = (acc - acc.mean(1, keepdim=True)) / acc.std(1, keepdim=True).clamp_min(1e-12)
        top2 = z.topk(2, dim=0).values
        who = z.argmax(0)
        sel = (top2[0] > 0) & ((top2[0] - top2[1]) >= float(cfg.get("margin", 1.0)))
    else:
        share = acc / acc.sum(0, keepdim=True).clamp_min(1e-12)
        conf, who = share.max(0)
        sel = conf >= float(cfg.get("thr", 0.5))
    rows = {k: torch.nonzero((who == k) & sel).flatten() for k in range(nchar)}
    stats = cfg.setdefault("assigned", {})
    for k, r in rows.items():
        stats[k] = int(r.numel())
    stats["trace"] = []                                         # (step, mean other-character mass removed, mean own mass)
    return {k: r for k, r in rows.items() if r.numel()}


@torch.no_grad()
def project_rows(q, k, v, out, scale, layout, proj, keymask=None, chunk=256, kappa=1.0, cap=0.9):
    """Minimum-KL projection of the attention rows of assigned output tokens (in place on out).

    q, k, v: H x L x d (one batch element, heads expanded); out: H x L x d (SDPA output, overwritten for assigned rows).
    For row distribution p with masses o (own reference), x (other characters' references), r (rest), the I-projection
    onto {other = 0, own = m*} with m* = max(o + x, min(kappa (o + x), cap)) is
        p' = p * m* / o on the own reference, 0 on other references, p * (1 - m*) / r on the rest,
    every within-group distribution unchanged. kappa = 1: m* = o + x, rest unchanged (pure re-routing).
    Returns (sum of x, sum of o, sum of m*, number of rows*heads) for tracing."""
    T, rl, n_out, nchar = layout
    q0 = T + sum(rl)
    starts = [T + sum(rl[:j]) for j in range(nchar)]
    kf, vf = k.float(), v.float()
    sx = so = sm = 0.0
    n = 0
    for kk, rows in proj.items():
        s0, s1 = starts[kk], starts[kk] + rl[kk]
        oth = [(starts[j], starts[j] + rl[j]) for j in range(nchar) if j != kk]
        for c0 in range(0, rows.numel(), chunk):
            r = rows[c0:c0 + chunk] + q0
            lg = (q[:, r].float() @ kf.transpose(-1, -2)) * scale            # H x n x L
            if keymask is not None:
                lg.masked_fill_(keymask, float("-inf"))
            p = lg.softmax(-1)
            o = p[..., s0:s1].sum(-1, keepdim=True)
            x = sum(p[..., a:b].sum(-1, keepdim=True) for a, b in oth)
            rest = (1 - o - x).clamp_min(0)
            m = torch.maximum(o + x, (kappa * (o + x)).clamp(max=cap))         # target own-reference mass
            own = p[..., s0:s1] * (m / o.clamp_min(1e-30))
            p *= torch.where(rest > 1e-30, (1 - m) / rest.clamp_min(1e-30), torch.ones_like(rest))
            p[..., s0:s1] = own
            for a, b in oth:
                p[..., a:b] = 0
            p /= p.sum(-1, keepdim=True)                                      # no-op unless o == 0 or rest == 0
            out[:, r] = (p @ vf).to(out.dtype)
            sx += float(x.sum()); so += float(o.sum()); sm += float(m.sum()); n += x.numel()
    return sx, so, sm, n



def mult_attention(q, k, v, m, scale, layout, w):
    """Ablation (FreeCustom-style): for generated-image queries, logits on the character-reference keys are multiplied
    by w (keys scaled by w; the logit is linear in the key). Other queries and keys are unchanged. q,k,v: (1,H,L,D)."""
    T, rl, n_out, nchar = layout
    q0 = T + sum(rl)
    if q.shape[-2] != q0 + n_out:
        return F.scaled_dot_product_attention(q, k, v, attn_mask=m, scale=scale)
    out = F.scaled_dot_product_attention(q, k, v, attn_mask=m, scale=scale)
    k2 = k.clone()
    k2[..., T:T + sum(rl[:nchar]), :] = k2[..., T:T + sum(rl[:nchar]), :] * w
    mi = m[..., q0:, :] if m is not None else None
    out[..., q0:, :] = F.scaled_dot_product_attention(q[..., q0:, :], k2, v, attn_mask=mi, scale=scale)
    return out

class _St:
    bias_layers = set()
    layout = None
    ground = None
    ground_layers = set()
    bias = None
    proj = None
    pos = False
    step = 0
    cfg = None
    trace_layer = -1


@torch.no_grad()
def _attn_dump(st, idx, q, k, m, scale, d, v=None):
    """Read-only diagnostic: per block, attention mass of every generated token on each reference, the text and the image,
    computed with the same bias/mask SDPA receives. One file per forward pass. Off unless SHOTTREE_ATTN_DUMP is set."""
    T, rl, n_out, nchar = st.layout
    q0 = T + sum(rl); L = q.shape[-2]
    if L != q0 + n_out or k.shape[-2] != L:
        return
    if idx == 0 and getattr(st, "_adump", None):
        _attn_flush(st, d)
    if getattr(st, "_adump", None) is None:
        c = st.cfg or {}
        st._adump = {"blocks": {}, "meta": dict(layout=(T, list(rl), n_out, nchar), step=int(st.step), pos=bool(st.pos),
                                                sid=str(c.get("sid")), names=c.get("names"))}
        if not getattr(st, "_adump_atexit", False):
            __import__("atexit").register(_attn_flush, st, d); st._adump_atexit = True
    starts = [T + sum(rl[:j]) for j in range(nchar)]
    _fb = os.environ.get("SHOTTREE_ATTN_FULL")          # "b1,b2:s1,s2": pooled full maps at these blocks/steps, text+refs pass
    _full = None
    if _fb and st.pos:
        _b, _s = _fb.split(":")
        if idx in {int(x) for x in _b.split(",")} and int(st.step) in {int(x) for x in _s.split(",")}:
            _full = []
    _cb = os.environ.get("SHOTTREE_CONTRIB"); _con = None    # "b1,..:s1,..": norms of per-source output contributions, text+refs pass
    if _cb and st.pos and v is not None:
        _b2, _s2 = _cb.split(":")
        if idx in {int(x) for x in _b2.split(",")} and int(st.step) in {int(x) for x in _s2.split(",")}:
            _con = torch.zeros(nchar + 3, n_out, device=q.device, dtype=torch.float32)
    out = torch.zeros(nchar + 2, n_out, device=q.device, dtype=torch.float32)
    for r0 in range(q0, L, 256):
        r1 = min(L, r0 + 256)
        lg = (q[0, :, r0:r1].float() @ k[0].float().transpose(-1, -2)) * scale
        if m is not None:
            mm = m[0, 0] if m.shape[-2] == 1 else m[0, 0, r0:r1]
            lg = lg.masked_fill(~mm, float("-inf")) if mm.dtype == torch.bool else lg + mm.float()
        ph = lg.softmax(-1); pa = ph.mean(0)
        if _con is not None:                                  # rows: each character, text, image tokens, total
            vv = v[0].float(); sl2 = slice(r0 - q0, r1 - q0)
            _nrm = lambda a, b: torch.einsum("hrl,hld->rhd", ph[:, :, a:b], vv[:, a:b]).reshape(r1 - r0, -1).norm(dim=-1)
            for j in range(nchar):
                _con[j, sl2] = _nrm(starts[j], starts[j] + rl[j])
            _con[nchar, sl2] = _nrm(0, T); _con[nchar + 1, sl2] = _nrm(q0, L); _con[nchar + 2, sl2] = _nrm(0, L)
        sl = slice(r0 - q0, r1 - q0)
        for j in range(nchar):
            out[j, sl] = pa[:, starts[j]:starts[j] + rl[j]].sum(-1)
        out[nchar, sl] = pa[:, :T].sum(-1)
        out[nchar + 1, sl] = pa[:, q0:].sum(-1)
        if _full is not None:
            _r = (r1 - r0) // 4 * 4
            _full.append(pa[:_r, T:q0].reshape(-1, 4, q0 - T).mean(1).half().cpu())
    st._adump["blocks"][int(idx)] = out.half().cpu()
    if _con is not None:
        st._adump.setdefault("contrib", {})[int(idx)] = _con.half().cpu()
    if _full:
        st._adump.setdefault("full", {})[int(idx)] = torch.cat(_full, 0)


def _attn_flush(st, d):
    b = getattr(st, "_adump", None)
    if not b:
        return
    os.makedirs(d, exist_ok=True)
    mt = b["meta"]
    torch.save(b, f"{d}/{mt['sid']}_{int(__import__('time').time() * 1000)}_s{mt['step']:02d}_{'c' if mt['pos'] else 'r'}.pt")
    st._adump = None


def _qk(attn, hidden_states, encoder_hidden_states, image_rotary_emb, base_sequence_length):
    """q, k and scale exactly as _Proc computes them (read-only use)."""
    from omnigen2.models.embeddings import apply_rotary_emb  # type: ignore
    B, S, _ = hidden_states.shape
    q = attn.to_q(hidden_states); k = attn.to_k(encoder_hidden_states)
    hd = q.shape[-1] // attn.heads; kvh = k.shape[-1] // hd; dtype = q.dtype
    q = q.view(B, -1, attn.heads, hd); k = k.view(B, -1, kvh, hd)
    if attn.norm_q is not None:
        q = attn.norm_q(q)
    if attn.norm_k is not None:
        k = attn.norm_k(k)
    if image_rotary_emb is not None:
        q = apply_rotary_emb(q, image_rotary_emb, use_real=False)
        k = apply_rotary_emb(k, image_rotary_emb, use_real=False)
    q, k = q.to(dtype), k.to(dtype)
    scale = math.sqrt(math.log(S, base_sequence_length)) * attn.scale if base_sequence_length is not None else attn.scale
    q, k = q.transpose(1, 2), k.transpose(1, 2)
    k = k.repeat_interleave(q.size(-3) // k.size(-3), -3)
    v = attn.to_v(encoder_hidden_states).view(B, -1, kvh, hd).to(dtype).transpose(1, 2)
    v = v.repeat_interleave(q.size(-3) // v.size(-3), -3)
    return q, k, scale, v


class _DumpWrap:
    """Wraps the model's own attention processor on steps without a bias: dumps, then calls it unchanged."""

    def __init__(self, inner, st, idx):
        self.inner, self.st, self.idx = inner, st, idx

    def __call__(self, attn, hidden_states, encoder_hidden_states, attention_mask=None, image_rotary_emb=None,
                 base_sequence_length=None):
        _ad = os.environ.get("SHOTTREE_ATTN_DUMP")
        B = hidden_states.shape[0]
        if _ad and B == 1 and self.st.layout is not None:
            with torch.no_grad():
                q, k, scale, v = _qk(attn, hidden_states, encoder_hidden_states, image_rotary_emb, base_sequence_length)
                m = attention_mask.bool().view(B, 1, 1, -1) if attention_mask is not None else None
                _attn_dump(self.st, self.idx, q, k, m, scale, _ad, v)
        return self.inner(attn, hidden_states, encoder_hidden_states, attention_mask, image_rotary_emb, base_sequence_length)


class _Proc:
    """OmniGen2AttnProcessor (SDPA) + optional additive bias + optional grounding accumulation."""

    def __init__(self, st, idx):
        self.st, self.idx = st, idx

    def __call__(self, attn, hidden_states, encoder_hidden_states, attention_mask=None, image_rotary_emb=None,
                 base_sequence_length=None):
        from omnigen2.models.embeddings import apply_rotary_emb  # type: ignore

        B, S, _ = hidden_states.shape
        q = attn.to_q(hidden_states)
        k = attn.to_k(encoder_hidden_states)
        v = attn.to_v(encoder_hidden_states)
        hd = q.shape[-1] // attn.heads
        kvh = k.shape[-1] // hd
        dtype = q.dtype
        q = q.view(B, -1, attn.heads, hd)
        k = k.view(B, -1, kvh, hd)
        v = v.view(B, -1, kvh, hd)
        if attn.norm_q is not None:
            q = attn.norm_q(q)
        if attn.norm_k is not None:
            k = attn.norm_k(k)
        if image_rotary_emb is not None:
            q = apply_rotary_emb(q, image_rotary_emb, use_real=False)
            k = apply_rotary_emb(k, image_rotary_emb, use_real=False)
        q, k = q.to(dtype), k.to(dtype)
        scale = math.sqrt(math.log(S, base_sequence_length)) * attn.scale if base_sequence_length is not None else attn.scale
        q, k, v = q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2)
        k = k.repeat_interleave(q.size(-3) // k.size(-3), -3)
        v = v.repeat_interleave(q.size(-3) // v.size(-3), -3)
        m = self.st.bias
        if m is not None and self.st.bias_layers and self.idx not in self.st.bias_layers:
            m = None                                                   # block-selective amplification
        if m is not None and (B != 1 or m.shape[-1] != S):
            m = None
        if m is None:
            m = attention_mask.bool().view(B, 1, 1, -1) if attention_mask is not None else None
        else:
            m = m.to(dtype)
        _ad = os.environ.get("SHOTTREE_ATTN_DUMP")
        if _ad and B == 1 and self.st.layout is not None:
            _attn_dump(self.st, self.idx, q, k, m, scale, _ad, v)
        if self.st.ground is not None and self.idx in self.st.ground_layers and B == 1:
            self._ground(q, k, scale)
        _mw = __import__('os').environ.get('SHOTTREE_REF_MULT')
        if _mw and self.st.bias is not None and m is not None and m.dtype != torch.bool and B == 1 and self.st.layout is not None:
            out = mult_attention(q, k, v, m, scale, self.st.layout, float(_mw))   # ablation: logits x w on cast keys
        else:
            out = F.scaled_dot_product_attention(q, k, v, attn_mask=m, scale=scale)
        pj = self.st.proj
        if pj is not None and B == 1:
            T, rl, n_out, _ = self.st.layout
            if q.shape[-2] == T + sum(rl) + n_out:
                km = (~attention_mask.bool().view(-1)) if attention_mask is not None else None
                c = self.st.cfg
                sx, so, sm, n = project_rows(q[0], k[0], v[0], out[0], scale, self.st.layout, pj, km,
                                             kappa=c.get("kappa", 1.0), cap=c.get("cap", 0.9))
                if self.st.pos and self.idx == self.st.trace_layer and n:
                    c["assigned"]["trace"].append((self.st.step, round(sx / n, 4), round(so / n, 4), round(sm / n, 4)))
        out = out.transpose(1, 2).reshape(B, -1, attn.heads * hd).type_as(q)
        out = attn.to_out[0](out)
        return attn.to_out[1](out)

    @torch.no_grad()
    def _ground(self, q, k, scale):
        T, rl, n_out, nchar = self.st.layout
        q0 = T + sum(rl)
        L = q.shape[-2]
        if L != q0 + n_out:
            return
        starts = [T + sum(rl[:j]) for j in range(nchar)]
        acc = self.st.ground
        _ks = __import__("os").environ.get("SHOTTREE_ROUTE_KEYSEL") == "1"
        if _ks and (getattr(acc, "_gk", None) is None or float(acc.sum()) == 0.0):   # new shot -> fresh key accumulator
            acc._gk = torch.zeros(n_out, q0 - T, device=acc.device, dtype=torch.float32)
        for r0 in range(q0, L, 256):
            r1 = min(L, r0 + 256)
            pa = ((q[0, :, r0:r1].float() @ k[0].float().transpose(-1, -2)) * scale).softmax(-1).mean(0)
            for j in range(nchar):
                acc[j, r0 - q0:r1 - q0] += pa[:, starts[j]:starts[j] + rl[j]].sum(-1)
            if _ks:
                acc._gk[r0 - q0:r1 - q0] += pa[:, T:q0]
