"""Decoupled reference guidance (DRG) for OmniGen2.

OmniGen2 combines its three predictions with one image-guidance scale that acts on
*all* input images at once:

    v = v_unc + s_I (v_ref - v_unc) + s_T (v_full - v_ref)

    v_unc  : negative prompt, no images
    v_ref  : negative prompt, all input images
    v_full : prompt, all input images

In story generation the input images are of two kinds: character references and
earlier generated shots (context). A high s_I keeps identity but makes the model copy
the context shot; a low s_I avoids copying but loses identity. DRG adds one prediction
with the character references only and gives each kind its own scale:

    v = v_unc + s_char (v_char - v_unc) + s_ctx (v_ref - v_char) + s_T (v_full - v_ref)

    v_char : negative prompt, character references only

With s_ctx = s_char this is exactly OmniGen2's original rule, and without context
images (v_ref = v_char) it reduces to it as well, so shots without parents are
unchanged. The extra forward pass is only made inside cfg_range and only for shots
that have context images.

Usage: install(pipe); then set pipe._drg = (n_char, s_ctx) before each call
(n_char = number of leading input images that are character references), or
pipe._drg = None for the original behaviour.
"""
from __future__ import annotations

import types


def install(pipe) -> None:
    pipe._drg = None
    pipe._orig_processing = pipe.processing
    pipe.processing = types.MethodType(_processing, pipe)


def _processing(self, latents, ref_latents, prompt_embeds, freqs_cis, negative_prompt_embeds,
                prompt_attention_mask, negative_prompt_attention_mask, num_inference_steps,
                timesteps, device, dtype, verbose, step_func=None):
    drg = getattr(self, "_drg", None)
    n_ctx = 0
    if drg is not None and ref_latents is not None:
        n_char, s_ctx = int(drg[0]), float(drg[1])
        n_ctx = min(len(r) for r in ref_latents) - n_char
    if drg is None or n_ctx <= 0:
        return self._orig_processing(latents, ref_latents, prompt_embeds, freqs_cis, negative_prompt_embeds,
                                     prompt_attention_mask, negative_prompt_attention_mask, num_inference_steps,
                                     timesteps, device, dtype, verbose, step_func)

    from omnigen2.cache_functions import cache_init  # type: ignore
    from omnigen2.pipelines.omnigen2.pipeline_omnigen2 import retrieve_timesteps  # type: ignore

    char_latents = [r[:n_char] for r in ref_latents] if n_char > 0 else None
    timesteps, num_inference_steps = retrieve_timesteps(self.scheduler, num_inference_steps, device, timesteps,
                                                        num_tokens=latents.shape[-2] * latents.shape[-1])
    num_warmup_steps = max(len(timesteps) - num_inference_steps * self.scheduler.order, 0)
    self._num_timesteps = len(timesteps)

    taylor = getattr(self, "enable_taylorseer", False)
    caches = {}
    if taylor:
        # Only the three original branches keep a TaylorSeer cache; the extra character-only
        # branch is computed exactly at every guided step. This keeps peak memory at the level
        # of the original pipeline (a 4th cache does not fit on a 48 GB card with 5 input images).
        for k in ("full", "ref", "unc"):
            caches[k] = cache_init(self, num_inference_steps)
        self.transformer.enable_taylorseer = True

    def pred(kind, t, emb, mask, refs):
        if taylor and kind in caches:
            self.transformer.cache_dic, self.transformer.current = caches[kind]
        elif taylor:
            # the blocks keep their own flag (set by the transformer loop), switch both off
            layers = list(getattr(self.transformer, "layers", []))
            self.transformer.enable_taylorseer = False
            for layer in layers:
                layer.enable_taylorseer = False
            try:
                return self.predict(t=t, latents=latents, prompt_embeds=emb, freqs_cis=freqs_cis,
                                    prompt_attention_mask=mask, ref_image_hidden_states=refs)
            finally:
                self.transformer.enable_taylorseer = True
                for layer in layers:
                    layer.enable_taylorseer = True
        return self.predict(t=t, latents=latents, prompt_embeds=emb, freqs_cis=freqs_cis,
                            prompt_attention_mask=mask, ref_image_hidden_states=refs)

    with self.progress_bar(total=num_inference_steps) as progress_bar:
        for i, t in enumerate(timesteps):
            in_cfg = self.cfg_range[0] <= i / len(timesteps) <= self.cfg_range[1]
            s_t = self.text_guidance_scale if in_cfg else 1.0
            s_c = self.image_guidance_scale if in_cfg else 1.0
            tau = float(getattr(self, "_ctx_tau", 0.0) or 0.0)
            early = (i / len(timesteps)) < tau
            refs_now = char_latents if early else ref_latents
            v_full = pred("full" if not early else "char", t, prompt_embeds, prompt_attention_mask, refs_now)
            if in_cfg and (s_t > 1.0 or s_c > 1.0):
                v_ref = pred("ref" if not early else "char", t, negative_prompt_embeds, negative_prompt_attention_mask, refs_now)
                v_char = pred("char", t, negative_prompt_embeds, negative_prompt_attention_mask, char_latents)
                v_unc = pred("unc", t, negative_prompt_embeds, negative_prompt_attention_mask, None)
                v = v_unc + s_c * (v_char - v_unc) + s_ctx * (v_ref - v_char) + s_t * (v_full - v_ref)
            else:
                v = v_full
            latents = self.scheduler.step(v, t, latents, return_dict=False)[0].to(dtype=dtype)
            if i == len(timesteps) - 1 or ((i + 1) > num_warmup_steps and (i + 1) % self.scheduler.order == 0):
                progress_bar.update()
            if step_func is not None:
                step_func(i, self._num_timesteps)

    caches.clear()
    latents = latents.to(dtype=dtype)
    if self.vae.config.scaling_factor is not None:
        latents = latents / self.vae.config.scaling_factor
    if self.vae.config.shift_factor is not None:
        latents = latents + self.vae.config.shift_factor
    return self.vae.decode(latents, return_dict=False)[0]
