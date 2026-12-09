"""BAGEL (ByteDance-Seed/BAGEL-7B-MoT) as a story-shot generator, with RoleRef's Guide and Amplify.

What BAGEL does (read from its code, inferencer.py / modeling/bagel/bagel.py / qwen2_navit.py):
  * Every input (text or image) is prefilled into a KV cache ("context"); an image enters as its VAE tokens
    followed by its ViT tokens. The output latent tokens attend to the whole context (flash_attn_varlen_func,
    non-causal, batch 1).
  * Three contexts:  full = all inputs;  noText = all inputs but the last text;  noImg = the texts only.
    Guidance ("text_channel" renorm, the editing setting):
        vt  = v_noText + s_T (v_full - v_noText),   rescaled per token to |v_full|   (clamp [renorm_min, 1])
        v   = v_noImg  + s_I (vt - v_noImg)

What we add (both reduce exactly to BAGEL when switched off; tests in scripts/test_bagel.py):
  Guide (role-split guidance). Two extra contexts with the character references only (C = characters + text,
  noTextC = characters), and
        vt_C   = v_noTextC + s_T (v_C - v_noTextC),     rescaled to |v_C|
        v      = v_noImg + s_C (vt_C - v_noImg) + s_E (vt - vt_C)
  s_C = s_E gives BAGEL's rule; a shot without earlier shots has vt_C = vt and gives BAGEL's rule.
  Amplify (grounded amplification, the DIAL operator, same as OmniGen2's route.py mode "dial"): during the
  grounding steps [g0, g1) of the positive branch, middle layers, accumulate per output token the attention
  mass on each character's reference tokens (VAE + ViT tokens of that image); from step r0 on, in every
  layer and every branch that contains the references, add log(gamma) * S_k(q) to the logits of output
  token q on character k's reference tokens, S_k = acc_k / max(acc_k).

Attention: BAGEL imports flash_attn at module level. We install an SDPA implementation of
flash_attn_varlen_func (used by every BAGEL run here, baseline included, so comparisons are paired) and hook
it for grounding / bias during our own flow steps only.

Environment: BAGEL_REPO = path of the cloned BAGEL repo, BAGEL_MODEL = path of BAGEL-7B-MoT weights.
Knobs (same names as the OmniGen2 runs): SHOTTREE_DRG_CTX = s_E (Guide on when set and the shot has earlier
shots), SHOTTREE_ROUTE=dial, SHOTTREE_ROUTE_GAMMA, SHOTTREE_ROUTE_G=g0:g1, SHOTTREE_ROUTE_R0.
"""
from __future__ import annotations

import copy
import importlib.util
import math
import os
import sys
import time
import types
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn.functional as F

# --------------------------------------------------------------------------------------------- attention


class _State:
    def __init__(self):
        self.active = False      # True only inside our flow-step forwards
        self.layer = -1
        self.ground = None       # {"acc": (K, n) fp32, "ind": (Lk, K) or None, "ranges": [...], "layers": set, "n": n}
        self.bias = None         # {"maps": (K, n) logit offsets, "ranges": [[(a, b), ...] per char], "n": n, "cache": {}}
        self.q0 = 1              # first latent row inside the query block (start_of_image token is row 0)


ST = _State()


def _expand(x: torch.Tensor, h: int) -> torch.Tensor:
    """(L, Hkv, D) -> (L, h, D); query head j uses kv head j // (h / Hkv), as in flash-attn / Qwen2."""
    r = h // x.shape[1]
    return x if r == 1 else x.repeat_interleave(r, dim=1)


def _causal_mask(lq: int, lk: int, device) -> torch.Tensor:
    """flash-attn >= 2.1 causal convention: bottom-right aligned (query i sees keys <= i + lk - lq)."""
    i = torch.arange(lq, device=device)[:, None]
    j = torch.arange(lk, device=device)[None, :]
    return j <= i + (lk - lq)


def _indicator(ranges: List[List[Tuple[int, int]]], lk: int, device) -> torch.Tensor:
    ind = torch.zeros(lk, len(ranges), device=device, dtype=torch.float32)
    for k, segs in enumerate(ranges):
        for a, b in segs:
            ind[a:b, k] = 1.0
    return ind


@torch.no_grad()
def group_mass(q: torch.Tensor, k: torch.Tensor, ind: torch.Tensor, scale: float, chunk: int = 128) -> torch.Tensor:
    """q: (n, H, D) query rows; k: (Lk, H, D); ind: (Lk, K). Returns (K, n): softmax attention mass of each row
    on each key group, averaged over heads."""
    kf = k.float().transpose(0, 1)                                   # H, Lk, D
    out = []
    for c0 in range(0, q.shape[0], chunk):
        qc = q[c0:c0 + chunk].float().transpose(0, 1)                # H, c, D
        p = torch.softmax(torch.matmul(qc, kf.transpose(1, 2)) * scale, dim=-1)   # H, c, Lk
        out.append(torch.matmul(p, ind).mean(0))                     # c, K
    return torch.cat(out, 0).t().contiguous()


def dial_maps(acc: torch.Tensor, gamma: float) -> torch.Tensor:
    """DIAL phase I logit offsets: log(gamma) * S_k(q), S_k = acc_k / max_q acc_k (route.py mode "dial")."""
    return math.log(gamma) * acc / acc.max(1, keepdim=True).values.clamp_min(1e-12)


def _bias_tensor(lq: int, lk: int, dtype, device) -> torch.Tensor:
    b = ST.bias
    key = (lq, lk, str(dtype))
    if key not in b["cache"]:
        lkp = (lk + 7) // 8 * 8                                      # aligned last dim for the SDPA kernels
        full = torch.zeros(1, 1, lq, lkp, device=device, dtype=dtype)
        t = full[..., :lk]
        q0, n = ST.q0, b["n"]
        for kk, segs in enumerate(b["ranges"]):
            col = b["maps"][kk].to(device=device, dtype=dtype)[:, None]
            for a, bb in segs:
                t[0, 0, q0:q0 + n, a:bb] += col
        b["cache"][key] = t
    return b["cache"][key]


def flash_attn_varlen_func(q, k, v, cu_seqlens_q, cu_seqlens_k, max_seqlen_q=None, max_seqlen_k=None,
                           dropout_p=0.0, softmax_scale=None, causal=False, **unused):
    """Drop-in for flash_attn.flash_attn_varlen_func (q: (Nq, H, D), k/v: (Nk, Hkv, D)) via torch SDPA."""
    h, d = q.shape[1], q.shape[2]
    scale = softmax_scale if softmax_scale is not None else 1.0 / math.sqrt(d)
    cq, ck = cu_seqlens_q.tolist(), cu_seqlens_k.tolist()
    nseg = len(cq) - 1
    out = torch.empty(q.shape[0], h, v.shape[2], device=q.device, dtype=q.dtype)
    for s in range(nseg):
        qs = q[cq[s]:cq[s + 1]]
        ks = _expand(k[ck[s]:ck[s + 1]], h)
        vs = _expand(v[ck[s]:ck[s + 1]], h).to(q.dtype)
        lq, lk = qs.shape[0], ks.shape[0]
        mask = _causal_mask(lq, lk, q.device) if causal else None
        if ST.active and nseg == 1 and not causal:
            g = ST.ground
            if g is not None and ST.layer in g["layers"]:
                if g.get("ind") is None or g["ind"].shape[0] != lk:
                    g["ind"] = _indicator(g["ranges"], lk, q.device)
                n = g["n"]
                g["acc"] += group_mass(qs[ST.q0:ST.q0 + n], ks, g["ind"], scale)
            if ST.bias is not None:
                mask = _bias_tensor(lq, lk, q.dtype, q.device)
            elif getattr(ST, "zero", False):
                mask = torch.zeros(1, 1, lq, (lk + 7) // 8 * 8, device=q.device, dtype=q.dtype)[..., :lk]
        o = F.scaled_dot_product_attention(qs.transpose(0, 1)[None], ks.transpose(0, 1)[None].to(q.dtype),
                                           vs.transpose(0, 1)[None], attn_mask=mask, scale=scale)
        out[cq[s]:cq[s + 1]] = o[0].transpose(0, 1)
    return out


def import_bagel(repo: str):
    """Import BAGEL's modules with our attention installed. Returns the qwen2_navit module."""
    repo = os.path.abspath(repo)
    if repo not in sys.path:
        sys.path.insert(0, repo)
    if importlib.util.find_spec("flash_attn") is None and "flash_attn" not in sys.modules:
        fa = types.ModuleType("flash_attn")
        fa.flash_attn_varlen_func = flash_attn_varlen_func
        from importlib.machinery import ModuleSpec
        fa.__spec__ = ModuleSpec("flash_attn", None)   # transformers: find_spec ok, no dist -> "not installed"
        sys.modules["flash_attn"] = fa
    import modeling.bagel.qwen2_navit as qn  # noqa: E402
    import modeling.bagel.siglip_navit as sn  # noqa: E402
    qn.flash_attn_varlen_func = flash_attn_varlen_func              # always ours inside the LLM (hook point);
    del sn                                                           # the ViT keeps whatever flash_attn it imported
    if not getattr(qn.PackedAttentionMoT.forward_inference, "_shottree", False):
        orig = qn.PackedAttentionMoT.forward_inference

        def forward_inference(self, *a, **kw):
            ST.layer = self.layer_idx
            return orig(self, *a, **kw)

        forward_inference._shottree = True
        qn.PackedAttentionMoT.forward_inference = forward_inference
    return qn


# --------------------------------------------------------------------------------------------- guidance


def _text_term(v_not, v_with, s_t, renorm_type, renorm_min):
    """BAGEL's text-guidance term (bagel.py _forward_flow). For "text_channel" it is renormalised here; for
    "global"/"channel" BAGEL renormalises after the image term (done in combine())."""
    vt = v_not + s_t * (v_with - v_not)
    if renorm_type == "text_channel":
        sc = (torch.norm(v_with, dim=-1, keepdim=True) / (torch.norm(vt, dim=-1, keepdim=True) + 1e-8))
        vt = vt * sc.clamp(min=renorm_min, max=1.0)
    return vt


def combine(v: Dict[str, torch.Tensor], s_t: float, s_c: float, s_e: Optional[float],
            renorm_type: str = "text_channel", renorm_min: float = 0.0) -> torch.Tensor:
    """v: predictions by branch ("full", "noText", "noImg", optional "C", "noTextC").
    s_e None (or no "C" branch): BAGEL's own rule with s_I = s_c."""
    if s_t <= 1.0:
        return v["full"]
    vt = _text_term(v["noText"], v["full"], s_t, renorm_type, renorm_min)
    if s_c > 1.0:
        if s_e is not None and "C" in v:
            vt_c = _text_term(v["noTextC"], v["C"], s_t, renorm_type, renorm_min)
            out = v["noImg"] + s_c * (vt_c - v["noImg"]) + s_e * (vt - vt_c)
        else:
            out = v["noImg"] + s_c * (vt - v["noImg"])
    else:
        out = vt
    if renorm_type == "text_channel":
        return out
    if renorm_type == "global":
        n0, n1 = torch.norm(v["full"]), torch.norm(out)
    elif renorm_type == "channel":
        n0, n1 = torch.norm(v["full"], dim=-1, keepdim=True), torch.norm(out, dim=-1, keepdim=True)
    else:
        raise NotImplementedError(renorm_type)
    return out * (n0 / (n1 + 1e-8)).clamp(min=renorm_min, max=1.0)


def bagel_reference_combine(v_t, cfg_text_v_t, cfg_img_v_t, cfg_text_scale, cfg_img_scale, cfg_renorm_type,
                            cfg_renorm_min):
    """Verbatim copy of the combination in BAGEL's _forward_flow (for tests)."""
    if cfg_text_scale > 1.0:
        if cfg_renorm_type == "text_channel":
            v_t_text_ = cfg_text_v_t + cfg_text_scale * (v_t - cfg_text_v_t)
            norm_v_t = torch.norm(v_t, dim=-1, keepdim=True)
            norm_v_t_text_ = torch.norm(v_t_text_, dim=-1, keepdim=True)
            scale = (norm_v_t / (norm_v_t_text_ + 1e-8)).clamp(min=cfg_renorm_min, max=1.0)
            v_t_text = v_t_text_ * scale
            if cfg_img_scale > 1.0:
                v_t = cfg_img_v_t + cfg_img_scale * (v_t_text - cfg_img_v_t)
            else:
                v_t = v_t_text
        else:
            v_t_text_ = cfg_text_v_t + cfg_text_scale * (v_t - cfg_text_v_t)
            if cfg_img_scale > 1.0:
                v_t_ = cfg_img_v_t + cfg_img_scale * (v_t_text_ - cfg_img_v_t)
            else:
                v_t_ = v_t_text_
            if cfg_renorm_type == "global":
                norm_v_t = torch.norm(v_t)
                norm_v_t_ = torch.norm(v_t_)
            elif cfg_renorm_type == "channel":
                norm_v_t = torch.norm(v_t, dim=-1, keepdim=True)
                norm_v_t_ = torch.norm(v_t_, dim=-1, keepdim=True)
            scale = (norm_v_t / (norm_v_t_ + 1e-8)).clamp(min=cfg_renorm_min, max=1.0)
            v_t = v_t_ * scale
    return v_t


# --------------------------------------------------------------------------------------------- backend

DEFAULT_PROTO = {
    "height": 576, "width": 1024,            # BAGEL's max latent side is 64 x 16 = 1024 px; 16:9 like the benchmark
    "num_timesteps": 50, "timestep_shift": 3.0,
    "cfg_text_scale": 4.0, "cfg_img_scale": 2.0,            # BAGEL's editing setting (README / app.py)
    "cfg_interval": [0.0, 1.0], "cfg_renorm_min": 0.0, "cfg_renorm_type": "text_channel",
    "ref_max": 512,                           # input images: long edge <= 512 (as BAGEL's GEdit eval script)
    "seed": 0,
}
TEMPLATE = {
    "char": "Reference image of {name}.",
    "char_anon": "Reference image of character {j}.",
    "ctx": "An earlier shot of the same story.",
    "tail": " Generate this shot of the story. Each character must look exactly like their reference image.",
    "tail_ctx": " Keep the setting and the visual style consistent with the earlier shot.",
}


def _dev(d: dict, device) -> dict:
    return {k: (x.to(device) if torch.is_tensor(x) else x) for k, x in d.items()}


class BagelBackend:
    def __init__(self, model_path: Optional[str] = None, proto: Optional[dict] = None, cond: Optional[dict] = None,
                 repo: Optional[str] = None, load: bool = True):
        self.repo = repo or os.environ["BAGEL_REPO"]
        self.qn = import_bagel(self.repo)
        self.proto = dict(DEFAULT_PROTO, **{k: v for k, v in (proto or {}).items() if k in DEFAULT_PROTO})
        self.cond = cond or {}
        self.names: Optional[List[str]] = None       # set by generate.py before each call (character names)
        self.device = torch.device("cuda")
        if load:
            self._load(model_path or os.environ["BAGEL_MODEL"])

    # ---- loading (BAGEL's inference.ipynb, single GPU, bf16)
    def _load(self, model_path):
        from accelerate import init_empty_weights, load_checkpoint_and_dispatch
        from data.data_utils import add_special_tokens
        from data.transforms import ImageTransform
        from modeling.autoencoder import load_ae
        from modeling.bagel import Bagel, BagelConfig, Qwen2Config, Qwen2ForCausalLM, SiglipVisionConfig, \
            SiglipVisionModel
        from modeling.qwen2 import Qwen2Tokenizer

        llm_config = Qwen2Config.from_json_file(os.path.join(model_path, "llm_config.json"))
        llm_config.qk_norm = True
        llm_config.tie_word_embeddings = False
        llm_config.layer_module = "Qwen2MoTDecoderLayer"
        vit_config = SiglipVisionConfig.from_json_file(os.path.join(model_path, "vit_config.json"))
        vit_config.rope = False
        vit_config.num_hidden_layers = vit_config.num_hidden_layers - 1
        vae_model, vae_config = load_ae(local_path=os.path.join(model_path, "ae.safetensors"))
        config = BagelConfig(visual_gen=True, visual_und=True, llm_config=llm_config, vit_config=vit_config,
                             vae_config=vae_config, vit_max_num_patch_per_side=70,
                             connector_act="gelu_pytorch_tanh", latent_patch_size=2, max_latent_size=64)
        with init_empty_weights():
            language_model = Qwen2ForCausalLM(llm_config)
            vit_model = SiglipVisionModel(vit_config)
            model = Bagel(language_model, vit_model, config)
            model.vit_model.vision_model.embeddings.convert_conv2d_to_linear(vit_config, meta=True)
        tokenizer = Qwen2Tokenizer.from_pretrained(model_path)
        tokenizer, new_token_ids, _ = add_special_tokens(tokenizer)
        model = load_checkpoint_and_dispatch(model, checkpoint=os.path.join(model_path, "ema.safetensors"),
                                             device_map={"": 0}, dtype=torch.bfloat16)
        self.model = model.eval()
        self.vae = vae_model.to(self.device).eval()                  # fp32 under autocast, as BAGEL's scripts
        self.tok, self.ids = tokenizer, new_token_ids
        rm = int(self.proto["ref_max"])
        self.vae_tf = ImageTransform(rm, min(256, rm), 16)
        self.vit_tf = ImageTransform(min(980, rm // 14 * 14 + 14), 224, 14)
        self.nl = self.model.config.llm_config.num_hidden_layers

    # ---- contexts (inferencer.py update_context_*, with inputs moved to the GPU)
    def _new(self):
        return {"kv_lens": [0], "ropes": [0], "past_key_values": self.qn.NaiveCache(self.nl)}

    @torch.no_grad()
    def _text(self, text, ctx):
        gi, kl, rp = self.model.prepare_prompts(curr_kvlens=ctx["kv_lens"], curr_rope=ctx["ropes"], prompts=[text],
                                                tokenizer=self.tok, new_token_ids=self.ids)
        ctx["past_key_values"] = self.model.forward_cache_update_text(ctx["past_key_values"], **_dev(gi, self.device))
        ctx["kv_lens"], ctx["ropes"] = kl, rp
        return ctx

    @torch.no_grad()
    def _image(self, img, ctx):
        gi, kl, rp = self.model.prepare_vae_images(curr_kvlens=ctx["kv_lens"], curr_rope=ctx["ropes"], images=[img],
                                                   transforms=self.vae_tf, new_token_ids=self.ids)
        ctx["past_key_values"] = self.model.forward_cache_update_vae(self.vae, ctx["past_key_values"],
                                                                     **_dev(gi, self.device))
        gi, kl, rp = self.model.prepare_vit_images(curr_kvlens=kl, curr_rope=rp, images=[img],
                                                   transforms=self.vit_tf, new_token_ids=self.ids)
        ctx["past_key_values"] = self.model.forward_cache_update_vit(ctx["past_key_values"], **_dev(gi, self.device))
        ctx["kv_lens"], ctx["ropes"] = kl, rp
        return ctx

    def build_contexts(self, prompt, chars, ctx_imgs, names, split):
        """Returns (contexts by branch, character key ranges, final text). Characters come first, so their key
        positions are the same in full / noText / C / noTextC; noImg has no images."""
        from data.data_utils import pil_img2rgb

        T = TEMPLATE
        tail = T["tail"] + (T["tail_ctx"] if ctx_imgs else "")
        final = prompt.strip() + tail
        pre = lambda im: self.vae_tf.resize_transform(pil_img2rgb(im))
        ctx, noimg, ranges = self._new(), self._new(), []
        for j, im in enumerate(chars):
            nm = names[j] if names and j < len(names) and names[j] else None
            lab = T["char"].format(name=nm) if nm else T["char_anon"].format(j=j + 1)
            ctx = self._text(lab, ctx)
            noimg = self._text(lab, noimg)
            a = ctx["kv_lens"][0]
            ctx = self._image(pre(im), ctx)
            ranges.append([(a, ctx["kv_lens"][0])])
        out = {}
        if split and ctx_imgs:
            out["noTextC"] = copy.deepcopy(ctx)
            out["C"] = self._text(final, copy.deepcopy(ctx))
        for im in ctx_imgs:
            ctx = self._text(T["ctx"], ctx)
            noimg = self._text(T["ctx"], noimg)
            ctx = self._image(pre(im), ctx)
        out["noText"] = copy.deepcopy(ctx)
        out["full"] = self._text(final, ctx)
        out["noImg"] = self._text(final, noimg)
        return out, ranges, final

    # ---- flow (bagel.py generate_image / _forward_flow, own loop so that branches and steps are ours)
    @torch.no_grad()
    def _branch(self, seq, gi, br, ctx, key):
        lm, m = self.model.language_model, self.model
        extra = {"mode": "gen", "packed_vae_token_indexes": gi["packed_vae_token_indexes"],
                 "packed_text_indexes": gi["packed_text_indexes"]} if m.use_moe else {}
        out = lm.forward_inference(packed_query_sequence=seq, query_lens=gi["packed_seqlens"],
                                   packed_query_position_ids=br["pos"], packed_query_indexes=br["qidx"],
                                   past_key_values=ctx["past_key_values"], key_values_lens=br["kvl"],
                                   packed_key_value_indexes=br["kvidx"], update_past_key_values=False,
                                   is_causal=False, **extra)
        return m.llm2vae(out.packed_query_sequence)[gi["packed_vae_token_indexes"]]

    @torch.no_grad()
    def flow(self, ctxs, ranges, shape, seed, s_e=None, route=None, official=False):
        """Denoise one shot. official=True runs BAGEL's own generate_image on (full, noText, noImg) instead
        (equivalence test). Returns (latent, info)."""
        p, m, dev = self.proto, self.model, self.device
        torch.manual_seed(int(seed))
        gi = _dev(m.prepare_vae_latent(curr_kvlens=ctxs["full"]["kv_lens"], curr_rope=ctxs["full"]["ropes"],
                                       image_sizes=[shape], new_token_ids=self.ids), dev)
        brs = {"full": {"pos": gi["packed_position_ids"], "qidx": gi["packed_indexes"],
                        "kvl": gi["key_values_lens"], "kvidx": gi["packed_key_value_indexes"]}}
        for name, c in ctxs.items():
            if name == "full":
                continue
            g = _dev(m.prepare_vae_latent_cfg(curr_kvlens=c["kv_lens"], curr_rope=c["ropes"], image_sizes=[shape]), dev)
            brs[name] = {"pos": g["cfg_packed_position_ids"], "qidx": g["cfg_packed_query_indexes"],
                         "kvl": g["cfg_key_values_lens"], "kvidx": g["cfg_packed_key_value_indexes"]}
        if official:
            ST.active = False
            lat = m.generate_image(past_key_values=ctxs["full"]["past_key_values"],
                                   cfg_text_past_key_values=ctxs["noText"]["past_key_values"],
                                   cfg_img_past_key_values=ctxs["noImg"]["past_key_values"],
                                   num_timesteps=p["num_timesteps"], cfg_text_scale=p["cfg_text_scale"],
                                   cfg_img_scale=p["cfg_img_scale"], cfg_interval=p["cfg_interval"],
                                   cfg_renorm_min=p["cfg_renorm_min"], cfg_renorm_type=p["cfg_renorm_type"],
                                   timestep_shift=p["timestep_shift"], **gi,
                                   cfg_text_packed_position_ids=brs["noText"]["pos"],
                                   cfg_text_packed_query_indexes=brs["noText"]["qidx"],
                                   cfg_text_key_values_lens=brs["noText"]["kvl"],
                                   cfg_text_packed_key_value_indexes=brs["noText"]["kvidx"],
                                   cfg_img_packed_position_ids=brs["noImg"]["pos"],
                                   cfg_img_packed_query_indexes=brs["noImg"]["qidx"],
                                   cfg_img_key_values_lens=brs["noImg"]["kvl"],
                                   cfg_img_packed_key_value_indexes=brs["noImg"]["kvidx"], enable_taylorseer=False)
            return lat[0], {}

        x_t = gi["packed_init_noises"]
        ts = torch.linspace(1, 0, int(p["num_timesteps"]), device=x_t.device)
        sh = float(p["timestep_shift"])
        ts = sh * ts / (1 + (sh - 1) * ts)
        dts = ts[:-1] - ts[1:]
        ts = ts[:-1]
        N = len(ts)
        n_out = int(gi["packed_vae_token_indexes"].numel())
        nchar = len(ranges)
        info = {"n_steps": N, "n_out": n_out}
        if route:
            g0, g1 = int(round(route["g0"] * N)), int(round(route["g1"] * N))
            r0 = max(g1, int(round(route.get("r0", route["g1"]) * N)))
            layers = set(range(self.nl // 4, 3 * self.nl // 4, 2))
            acc = torch.zeros(nchar, n_out, device=dev, dtype=torch.float32)
        split = s_e is not None and "C" in ctxs
        _uni = os.environ.get("SHOTTREE_ROUTE_UNIFORM") == "1"
        with_refs = {"full", "noText", "C", "noTextC"}
        ST.q0 = 1
        try:
            for i, t in enumerate(ts):
                on = float(p["cfg_interval"][0]) < float(t) <= float(p["cfg_interval"][1])
                s_t = float(p["cfg_text_scale"]) if on else 1.0
                s_i = float(os.environ.get("SHOTTREE_IG_ALL") or p["cfg_img_scale"]) if on else 1.0
                timestep = torch.tensor([t] * x_t.shape[0], device=x_t.device)
                emb = m.language_model.model.embed_tokens(gi["packed_text_ids"])
                seq = emb.new_zeros((int(sum(gi["packed_seqlens"])), m.hidden_size))
                seq[gi["packed_text_indexes"]] = emb
                xt = m.vae2llm(x_t) + m.time_embedder(timestep) + m.latent_pos_embed(gi["packed_vae_position_ids"])
                seq[gi["packed_vae_token_indexes"]] = xt.to(seq.dtype)
                need = ["full"]
                if s_t > 1.0:
                    need.append("noText")
                if s_i > 1.0:
                    need.append("noImg")
                    if split and s_t > 1.0:
                        need += ["C", "noTextC"]
                v = {}
                for b in need:
                    ST.active, ST.ground, ST.bias = True, None, None
                    ST.zero = bool(route) and nchar > 0 and _uni
                    if route and nchar > 0:
                        if b == "full" and g0 <= i < g1 and not _uni:
                            ST.ground = {"acc": acc, "ranges": ranges, "layers": layers, "n": n_out, "ind": None}
                        elif i >= r0 and b in with_refs:
                            if "maps" not in route:
                                route["maps"] = dial_maps(torch.ones_like(acc) if _uni else acc, float(route.get("gamma", 3.0)))
                                route["cache"] = {}
                            ST.bias = {"maps": route["maps"], "ranges": ranges, "n": n_out,
                                       "cache": route["cache"].setdefault(b, {})}
                    v[b] = self._branch(seq, gi, brs[b], ctxs[b], b)
                    ST.active, ST.ground, ST.bias = False, None, None
                vt = combine(v, s_t, s_i, s_e if split else None, p["cfg_renorm_type"], float(p["cfg_renorm_min"]))
                x_t = x_t - vt.to(x_t.device) * dts[i]
        finally:
            ST.active, ST.ground, ST.bias = False, None, None
            ST.zero = False
        if route and nchar > 0:
            who = acc.argmax(0)
            info["ground"] = {"share_tokens": [round(float((who == k).float().mean()), 4) for k in range(nchar)],
                              "acc_max": [round(float(acc[k].max()), 5) for k in range(nchar)],
                              "steps": [g0, g1, r0], "gamma": float(route.get("gamma", 3.0))}
            route["acc"] = acc.cpu()
        return x_t, info

    def decode(self, latent, shape):
        m = self.model
        H, W = shape
        h, w = H // m.latent_downsample, W // m.latent_downsample
        lat = latent.reshape(1, h, w, m.latent_patch_size, m.latent_patch_size, m.latent_channel)
        lat = torch.einsum("nhwpqc->nchpwq", lat)
        lat = lat.reshape(1, m.latent_channel, h * m.latent_patch_size, w * m.latent_patch_size)
        from PIL import Image

        img = self.vae.decode(lat.to(self.device))
        img = (img.float() * 0.5 + 0.5).clamp(0, 1)[0].permute(1, 2, 0) * 255
        return Image.fromarray(img.to(torch.uint8).cpu().numpy())

    @staticmethod
    def route_from_env():
        mode = os.environ.get("SHOTTREE_ROUTE")
        if not mode:
            return None
        if mode != "dial":
            raise ValueError(f"BAGEL backend implements SHOTTREE_ROUTE=dial only (got {mode})")
        g = os.environ.get("SHOTTREE_ROUTE_G", "0.1:0.3").split(":")
        return {"mode": "dial", "g0": float(g[0]), "g1": float(g[1]),
                "r0": float(os.environ.get("SHOTTREE_ROUTE_R0", g[1]) or g[1]),
                "gamma": float(os.environ.get("SHOTTREE_ROUTE_GAMMA", "3"))}

    def __call__(self, prompt: str, ref_paths: List[str], parent_paths: List[str], seed: int):
        from PIL import Image, ImageOps

        p, c = self.proto, self.cond
        budget = int(c.get("max_total_images", 5)) - len(ref_paths)
        parent_paths = parent_paths[: max(0, budget)]
        names, self.names = self.names, None
        chars = [ImageOps.exif_transpose(Image.open(x)) for x in ref_paths]
        ctx_imgs = [ImageOps.exif_transpose(Image.open(x)) for x in parent_paths]
        s_e = os.environ.get("SHOTTREE_DRG_CTX") or c.get("drg_ctx")
        s_e = float(s_e) if s_e not in (None, "") else None
        route = self.route_from_env()
        shape = (int(p["height"]), int(p["width"]))
        torch.manual_seed(int(seed))                                 # VAE encoding samples (BAGEL's DiagonalGaussian)
        torch.cuda.synchronize()
        t0 = time.time()
        with torch.autocast(device_type="cuda", enabled=True, dtype=torch.bfloat16):
            ctxs, ranges, final = self.build_contexts(prompt, chars, ctx_imgs, names, split=s_e is not None)
            lat, info = self.flow(ctxs, ranges, shape, seed, s_e=s_e, route=route)
            img = self.decode(lat, shape)
        del ctxs
        torch.cuda.synchronize()
        stats = {"seconds": time.time() - t0, "n_images_in": len(chars) + len(ctx_imgs),
                 "n_parents_used": len(parent_paths), "image_guidance": float(p["cfg_img_scale"]),
                 "drg_ctx": (s_e if s_e is not None and ctx_imgs else None), "final_text": final,
                 "names": names, "peak_mem_gb": torch.cuda.max_memory_allocated() / 1024 ** 3}
        if route:
            stats["route_assigned"] = info.get("ground", {})
        return img, stats
