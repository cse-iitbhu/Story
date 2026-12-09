"""Denoising-trajectory recorder (analysis only).

Wraps the pipeline's scheduler.step, which receives the *final guided* velocity v of every step,
and stores the predicted clean image at selected steps:

    x1_hat = x_t + (1 - t) * v        (OmniGen2 flow matching: t runs 0 -> 1 = data)

decoded with the pipeline's VAE (same un-scaling as the pipeline) and saved as full-size PNGs:
    <dir>/<story>_<shot>/step_XX.png
Used to see *when* layout and character identity appear during denoising.

    install(pipe); pipe._mech = {"dir": ..., "steps": {10, 20, ...}}; ...; pipe._mech = None
"""
from __future__ import annotations

import os

import torch


def install(pipe) -> None:
    if getattr(pipe, "_mech_installed", False):
        return
    pipe._mech_installed = True
    pipe._mech = None
    sch = pipe.scheduler
    orig = sch.step

    def step(model_output, timestep, sample, *args, **kw):
        cfg = getattr(pipe, "_mech", None)
        if cfg is not None:
            i = cfg.setdefault("i", 0)
            if i in cfg["steps"]:
                with torch.no_grad():
                    t = float(sch.timesteps[i])
                    x1 = sample.float() + (1.0 - t) * model_output.float()
                    _save(pipe, x1, os.path.join(cfg["dir"], f"step_{i:02d}.png"))
            cfg["i"] = i + 1
        return orig(model_output, timestep, sample, *args, **kw)

    sch.step = step


@torch.no_grad()
def _save(pipe, lat, path):
    vae = pipe.vae
    x = lat.to(dtype=vae.dtype, device=next(vae.parameters()).device)
    if vae.config.scaling_factor is not None:
        x = x / vae.config.scaling_factor
    if vae.config.shift_factor is not None:
        x = x + vae.config.shift_factor
    img = vae.decode(x, return_dict=False)[0]
    img = (img[0].float().clamp(-1, 1) + 1) / 2
    from PIL import Image
    arr = (img.permute(1, 2, 0).cpu().numpy() * 255).round().astype("uint8")
    im = Image.fromarray(arr)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    im.save(path)
