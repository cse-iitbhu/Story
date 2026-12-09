"""Uniform reference boost for Qwen-Image-Edit(-Plus), same operator as OmniGen2 (route.py dial + SHOTTREE_ROUTE_UNIFORM=1):
for queries of the generated image, logits on every reference-image key get + log(gamma), from step r0*N to the end,
in every transformer block and every forward that carries references (cond and negative passes alike).

Image stream layout (asserted at run time from img_shapes): [ generated latent (n_out) | ref_1 | ref_2 | ... ];
joint attention order is [ text | image stream ].  Off unless SHOTTREE_ROUTE=dial and SHOTTREE_ROUTE_UNIFORM=1.
"""
from __future__ import annotations
import math, os
import torch


class _St:
    on = False          # set per shot by the backend
    gamma = 3.0
    r0 = 0.3
    N = 40
    n_out = None        # tokens of the generated latent (from img_shapes)
    n_img = None        # tokens of the whole image stream
    seen_t = None       # distinct timesteps seen this shot (step index)
    step = -1
    cache = None        # (L, seq_txt, has_bool) -> mask
    calls_biased = 0


ST = _St()


def enabled_from_env() -> bool:
    return os.environ.get("SHOTTREE_ROUTE") == "dial" and os.environ.get("SHOTTREE_ROUTE_UNIFORM") == "1"


def start_shot(n_steps: int, has_refs: bool):
    ST.on = bool(has_refs)
    ST.gamma = float(os.environ.get("SHOTTREE_ROUTE_GAMMA", "3"))
    ST.r0 = float(os.environ.get("SHOTTREE_ROUTE_R0", "0.3"))
    ST.N = int(n_steps)
    ST.n_out = ST.n_img = None
    ST.seen_t, ST.step, ST.cache, ST.calls_biased = [], -1, {}, 0


def end_shot():
    ST.on = False
    ST.cache = None


def _pre_hook(module, args, kwargs):
    """transformer.forward pre-hook: read layout and step index."""
    if not ST.on:
        return
    hs = kwargs.get("hidden_states", args[0] if args else None)
    shapes = kwargs.get("img_shapes")
    t = kwargs.get("timestep")
    assert hs is not None and shapes is not None and t is not None, "qie_route: transformer called without hidden_states/img_shapes/timestep kwargs"
    s0 = shapes[0]
    toks = [int(f) * int(h) * int(w) for (f, h, w) in s0]
    assert sum(toks) == hs.shape[1], ("qie_route: img_shapes do not add up to the image stream", toks, hs.shape)
    assert len(toks) >= 2, ("qie_route: no reference latents in the image stream", toks)
    ST.n_out, ST.n_img = toks[0], hs.shape[1]
    tv = round(float(t.flatten()[0]), 6)
    if tv not in ST.seen_t:
        ST.seen_t.append(tv)
    ST.step = ST.seen_t.index(tv)


def _bias(seq_txt: int, L: int, bool_mask, device, dtype):
    key = (L, seq_txt, None if bool_mask is None else tuple(bool_mask.shape))
    m = ST.cache.get(key)
    if m is None:
        m = torch.zeros(1, 1, L, L, device=device, dtype=dtype)
        q0, q1 = seq_txt, seq_txt + ST.n_out                 # queries: generated latent
        k0 = seq_txt + ST.n_out                              # keys: all reference latents
        m[0, 0, q0:q1, k0:L] = math.log(ST.gamma)
        if bool_mask is not None:                            # keep the pipeline's padding mask
            m = m.masked_fill(~bool_mask.to(device), float("-inf"))
        ST.cache[key] = m
    return m


def make_processor(t):
    """t = diffusers.models.transformers.transformer_qwenimage; returns a processor class mirroring
    QwenDoubleStreamAttnProcessor2_0 (diffusers 0.39) with the reference bias added to the attention logits."""
    base = t.QwenDoubleStreamAttnProcessor2_0
    apply_rotary_emb_qwen, dispatch_attention_fn = t.apply_rotary_emb_qwen, t.dispatch_attention_fn

    class BiasedProc(base):
        def __call__(self, attn, hidden_states, encoder_hidden_states=None, encoder_hidden_states_mask=None,
                     attention_mask=None, image_rotary_emb=None):
            if not (ST.on and ST.n_out is not None and ST.step >= int(round(ST.r0 * ST.N))):
                return super().__call__(attn, hidden_states, encoder_hidden_states, encoder_hidden_states_mask,
                                        attention_mask, image_rotary_emb)
            assert attention_mask is None
            assert hidden_states.shape[0] == 1 and hidden_states.shape[1] == ST.n_img, (hidden_states.shape, ST.n_img)
            bool_mask = None
            if encoder_hidden_states_mask is not None:
                seq_img = hidden_states.shape[1]
                image_mask = torch.ones((hidden_states.shape[0], seq_img), dtype=torch.bool, device=hidden_states.device)
                bool_mask = torch.cat([encoder_hidden_states_mask.bool(), image_mask], dim=1)[:, None, None, :]
            seq_txt = encoder_hidden_states.shape[1]
            img_query, img_key, img_value = attn.to_q(hidden_states), attn.to_k(hidden_states), attn.to_v(hidden_states)
            txt_query = attn.add_q_proj(encoder_hidden_states)
            txt_key = attn.add_k_proj(encoder_hidden_states)
            txt_value = attn.add_v_proj(encoder_hidden_states)
            img_query, img_key, img_value = (x.unflatten(-1, (attn.heads, -1)) for x in (img_query, img_key, img_value))
            txt_query, txt_key, txt_value = (x.unflatten(-1, (attn.heads, -1)) for x in (txt_query, txt_key, txt_value))
            if attn.norm_q is not None: img_query = attn.norm_q(img_query)
            if attn.norm_k is not None: img_key = attn.norm_k(img_key)
            if attn.norm_added_q is not None: txt_query = attn.norm_added_q(txt_query)
            if attn.norm_added_k is not None: txt_key = attn.norm_added_k(txt_key)
            if image_rotary_emb is not None:
                img_freqs, txt_freqs = image_rotary_emb
                img_query = apply_rotary_emb_qwen(img_query, img_freqs, use_real=False)
                img_key = apply_rotary_emb_qwen(img_key, img_freqs, use_real=False)
                txt_query = apply_rotary_emb_qwen(txt_query, txt_freqs, use_real=False)
                txt_key = apply_rotary_emb_qwen(txt_key, txt_freqs, use_real=False)
            jq = torch.cat([txt_query, img_query], dim=1)
            jk = torch.cat([txt_key, img_key], dim=1)
            jv = torch.cat([txt_value, img_value], dim=1)
            mask = _bias(seq_txt, jq.shape[1], bool_mask, jq.device, jq.dtype)
            out = dispatch_attention_fn(jq, jk, jv, attn_mask=mask, dropout_p=0.0, is_causal=False,
                                        backend=self._attention_backend, parallel_config=self._parallel_config)
            ST.calls_biased += 1
            out = out.flatten(2, 3).to(jq.dtype)
            txt_out, img_out = out[:, :seq_txt, :], out[:, seq_txt:, :]
            img_out = attn.to_out[0](img_out.contiguous())
            if len(attn.to_out) > 1:
                img_out = attn.to_out[1](img_out)
            return img_out, attn.to_add_out(txt_out.contiguous())
    return BiasedProc


def install(transformer):
    if getattr(transformer, "_qie_route", False):
        return
    import diffusers.models.transformers.transformer_qwenimage as t
    Proc = make_processor(t)
    n = 0
    for m in transformer.modules():
        if isinstance(getattr(m, "processor", None), t.QwenDoubleStreamAttnProcessor2_0):
            m.set_processor(Proc()); n += 1
    assert n > 0, "qie_route: no Qwen attention processors found"
    transformer.register_forward_pre_hook(_pre_hook, with_kwargs=True)
    transformer._qie_route = n
