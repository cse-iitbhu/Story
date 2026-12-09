"""Source-calibrated reference attention (training-free) for OmniGen2.

OmniGen2's joint transformer attends over one sequence

    [ text (T) | ref_1 (n_1) | ... | ref_m (n_m) | output (n_out) ]

and every reference competes for the output tokens' attention in a single softmax. With
equal per-token affinity, source k receives attention mass proportional to its token count
n_k, so large images (and full-size earlier shots) win attention because they are large.

We add a constant logit offset to all keys of source k, for output-token queries only
(text and reference queries are unchanged):

    b_k = gamma - alpha * (log n_k - mean_{j in chars} log n_j)   for character references
          (alpha = 0: no count correction, 1: full count invariance, 0.5: square-root correction)
    b_k = ctx                                              for context references (earlier shots)

A constant offset per source keeps the attention *within* a source unchanged (relative weights
of its tokens), and multiplies that source's total mass by exp(b_k) before renormalisation.
alpha = 1 makes the character sources' prior mass independent of their token counts; gamma > 0
moves mass from the output's own tokens and the text towards the character references.

Usage:
    install(pipe)                         # once
    pipe._ra = {"n_char": 2, "gamma": 0.5, "alpha": 1.0, "ctx": 0.0}   # before each call
    pipe._ra = None                       # off (original behaviour)
"""
from __future__ import annotations

import math

import torch
import torch.nn.functional as F

_warned = set()


def _warn(msg):
    if msg not in _warned:
        _warned.add(msg)
        print("[refattn]", msg, flush=True)


def offsets(ref_lens, n_char, gamma, alpha=1.0, ctx=0.0):
    """Per-source logit offsets (pure function; unit-tested)."""
    n_char = min(n_char, len(ref_lens))
    out = []
    if n_char > 0:
        mlog = sum(math.log(max(1, n)) for n in ref_lens[:n_char]) / n_char
    for k, n in enumerate(ref_lens):
        if k < n_char:
            out.append(gamma - alpha * (math.log(max(1, n)) - mlog))
        else:
            out.append(float(ctx))
    return out


def install(pipe) -> None:
    tr0 = pipe.transformer
    if getattr(pipe, "_ra_installed", False) and getattr(tr0.forward, "_shottree_wrap", None) == "_ra_installed":
        return
    pipe._ra = None
    pipe._ra_probe = None          # dict(layers=set, rec=list) to measure attention mass (diagnostic)
    pipe._ra_installed = True
    tr = pipe.transformer
    orig_forward = tr.forward
    state = _State()
    procs = [_BiasProcessor(state, i) for i in range(len(tr.layers))]

    def _forward(hidden_states, timestep, text_hidden_states, freqs_cis, text_attention_mask,
                 ref_image_hidden_states=None, *args, **kw):
        cfg = getattr(pipe, "_ra", None)
        probe = getattr(pipe, "_ra_probe", None)
        bias = None
        has_refs = ref_image_hidden_states is not None and len(ref_image_hidden_states) == 1 \
            and ref_image_hidden_states[0] is not None and len(ref_image_hidden_states[0]) > 0
        if (cfg or probe is not None) and has_refs:
            p = tr.config.patch_size
            refs = ref_image_hidden_states[0]
            rhw = [(r.shape[-2] // p, r.shape[-1] // p) for r in refs]
            rl = [a * b for a, b in rhw]
            x = hidden_states[0]
            hw = (x.shape[-2] // p, x.shape[-1] // p)
            n_out = hw[0] * hw[1]
            T = int(text_attention_mask[0].sum())
            L = T + sum(rl) + n_out
            off = offsets(rl, int(cfg.get("n_char", len(rl))), float(cfg.get("gamma", 0.0)),
                          float(cfg.get("alpha", 1.0)), float(cfg.get("ctx", 0.0))) if cfg else [0.0] * len(rl)
            if any(abs(o) > 1e-6 for o in off) or probe is not None:
                Lp = (L + 7) // 8 * 8                      # aligned row stride for the SDPA kernels
                dev = x.device
                full = torch.zeros(1, 1, L, Lp, device=dev, dtype=text_hidden_states.dtype)
                bias = full[..., :L]
                q0 = T + sum(rl)                           # output-token query rows
                s = T
                for n, o in zip(rl, off):
                    if abs(o) > 1e-6:
                        bias[0, 0, q0:L, s:s + n] = o
                    s += n
                state.layout = (T, rl, hw, rhw)
                state.probe = probe
                state.band = (int(cfg.get("layer_lo", 0)), int(cfg.get("layer_hi", 10 ** 6))) if cfg else (0, 10 ** 6)
                if probe is not None:
                    probe["T_max"] = max(probe.get("T_max", 0), T)
                    pos = T == probe["T_max"]              # text-conditioned branch only
                    if pos:
                        probe["step"] = probe.get("step", -1) + 1
                    steps = probe.get("steps")
                    state.record = pos and (steps is None or probe["step"] in steps)
                    state.call = probe.get("step", 0)
        if bias is None:
            return orig_forward(hidden_states, timestep, text_hidden_states, freqs_cis, text_attention_mask,
                                ref_image_hidden_states, *args, **kw)
        saved = [layer.attn.processor for layer in tr.layers]
        state.bias = bias
        for layer, pr in zip(tr.layers, procs):
            layer.attn.processor = pr
        try:
            return orig_forward(hidden_states, timestep, text_hidden_states, freqs_cis, text_attention_mask,
                                ref_image_hidden_states, *args, **kw)
        finally:
            for layer, pr in zip(tr.layers, saved):
                layer.attn.processor = pr
            state.bias = None
            state.probe = None

    _forward._shottree_wrap = "_ra_installed"
    tr.forward = _forward


class _State:
    bias = None
    band = (0, 10 ** 6)
    layout = None
    probe = None
    record = False
    call = 0


class _BiasProcessor:
    """Same computation as OmniGen2AttnProcessor (SDPA path), plus an additive float bias.
    With a probe, also measures (for output-token queries) the attention mass per source."""

    def __init__(self, state, idx):
        self.state, self.idx = state, idx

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
        if base_sequence_length is not None:
            scale = math.sqrt(math.log(S, base_sequence_length)) * attn.scale
        else:
            scale = attn.scale
        q, k, v = q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2)
        k = k.repeat_interleave(q.size(-3) // k.size(-3), -3)
        v = v.repeat_interleave(q.size(-3) // v.size(-3), -3)
        m = self.state.bias
        lo, hi = self.state.band
        if m is not None and not (lo <= self.idx < hi):
            m = torch.zeros_like(m)                       # outside the intervention band: no offsets
        if m is None or B != 1 or m.shape[-1] != S:
            if m is not None:
                _warn(f"bias length {m.shape[-1]} != sequence {S} (B={B}); running without bias")
            m = attention_mask.bool().view(B, 1, 1, -1) if attention_mask is not None else None
        else:
            if attention_mask is not None and not bool(attention_mask.bool().all()):
                _warn("padding present with batch 1; running without bias")
                m = attention_mask.bool().view(B, 1, 1, -1)
            else:
                m = m.to(dtype)
                pr = self.state.probe
                if pr is not None and self.state.record and (pr.get("layers") is None or self.idx in pr["layers"]):
                    self._measure(q, k, m, scale, pr)
        out = F.scaled_dot_product_attention(q, k, v, attn_mask=m, scale=scale)
        out = out.transpose(1, 2).reshape(B, -1, attn.heads * hd).type_as(q)
        out = attn.to_out[0](out)
        return attn.to_out[1](out)

    @torch.no_grad()
    def _measure(self, q, k, m, scale, pr):
        T, rl, hw, rhw = self.state.layout
        q0 = T + sum(rl)
        L = q.shape[-2]
        bounds = [("text", 0, T)]
        s = T
        for j, n in enumerate(rl):
            bounds.append((f"ref{j}", s, s + n)); s += n
        bounds.append(("self", q0, L))
        mass = torch.zeros(L - q0, len(bounds), device=q.device, dtype=torch.float32)
        # aligned key index for every output token and reference: same (row, col) grid position
        # (OmniGen2's RoPE restarts spatial ids at 0 for every image), -1 if outside that reference
        H, W = hw
        rr = torch.arange(H, device=q.device).repeat_interleave(W)
        cc = torch.arange(W, device=q.device).repeat(H)
        al_idx = []
        s = T
        for (h2, w2) in rhw:
            ok = (rr < h2) & (cc < w2)
            al_idx.append(torch.where(ok, s + rr * w2 + cc, torch.full_like(rr, -1)))
            s += h2 * w2
        aligned = torch.zeros(L - q0, len(rhw), device=q.device, dtype=torch.float32)
        for r0 in range(q0, L, 256):
            r1 = min(L, r0 + 256)
            lg = (q[0, :, r0:r1].float() @ k[0].float().transpose(-1, -2)) * scale + m[0, :, r0:r1].float()
            pa = lg.softmax(-1).mean(0)                                    # rows x keys, mean over heads
            for g, (_, a, e) in enumerate(bounds):
                mass[r0 - q0:r1 - q0, g] = pa[:, a:e].sum(-1)
            for j, ix in enumerate(al_idx):
                sel = ix[r0 - q0:r1 - q0]
                okr = sel >= 0
                if okr.any():
                    rows = torch.arange(r1 - r0, device=q.device)[okr]
                    aligned[r0 - q0:r1 - q0][okr, j] = pa[rows, sel[okr]]
        # per-head routing inside each character's box (identity heads / cross-routing analysis):
        # for output tokens inside character k's box, mass per head to every reference j
        box_mass = {}
        for kc, box in (pr.get("boxes") or {}).items():
            cx, cy, bw, bh = box
            r0b, r1b = int(max(0, (cy - bh / 2) * H)), int(min(H, math.ceil((cy + bh / 2) * H)))
            c0b, c1b = int(max(0, (cx - bw / 2) * W)), int(min(W, math.ceil((cx + bw / 2) * W)))
            if r1b <= r0b or c1b <= c0b:
                continue
            rows = (torch.arange(r0b, r1b, device=q.device)[:, None] * W + torch.arange(c0b, c1b, device=q.device)[None, :]).flatten() + q0
            acc = torch.zeros(q.shape[1], len(rl), device=q.device, dtype=torch.float32)
            for j0 in range(0, len(rows), 256):
                rr = rows[j0:j0 + 256]
                lg = (q[0][:, rr].float() @ k[0].float().transpose(-1, -2)) * scale + m[0, :, rr].float()
                pa = lg.softmax(-1)                                            # heads x rows x keys
                s2 = T
                for j, n in enumerate(rl):
                    acc[:, j] += pa[:, :, s2:s2 + n].sum(-1).sum(-1)
                    s2 += n
            box_mass[kc] = (acc / len(rows)).cpu().numpy()                     # heads x refs
        pr["rec"].append({"call": self.state.call, "layer": self.idx, "names": [b[0] for b in bounds], "box_mass": box_mass,
                          "n": [b[2] - b[1] for b in bounds], "hw": hw, "mass": mass.mean(0).cpu().numpy(),
                          "aligned": aligned.mean(0).cpu().numpy(), "ref_hw": list(rhw),
                          "maps": mass.T.reshape(len(bounds), hw[0], hw[1]).half().cpu().numpy()})
