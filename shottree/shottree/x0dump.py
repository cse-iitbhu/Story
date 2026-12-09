"""Read-only diagnostic: decode the predicted clean image of each guidance branch at selected steps.
x_end = x + (t_end - t) * v integrates the Euler update of FlowMatchEulerDiscreteScheduler to the end of the schedule.
Off unless SHOTTREE_X0_DUMP is set."""
import os, time
import torch


@torch.no_grad()
def dump(pipe, d, i, t, latents, guided, br):
    if i == 0:
        pipe._x0_shot = getattr(pipe, "_x0_shot", -1) + 1
    steps = {int(s) for s in os.environ.get("SHOTTREE_X0_STEPS", "5,10,15,20,30,40,49").split(",")}
    if i not in steps:
        return
    sch = pipe.scheduler
    _ix = sch.step_index if sch.step_index is not None else 0
    t_end, tc = float(sch._timesteps[-1]), float(sch._timesteps[_ix])
    preds = {"guided": guided}
    if br is not None and br[0] == i:
        preds.update(cond=br[1], ref=br[2], uncond=br[3])
    os.makedirs(d, exist_ok=True)
    cfg = getattr(pipe, "_route", None) or {}
    tag = f"{cfg.get('sid')}_{pipe._x0_shot:03d}"
    vc = pipe.vae.config
    for k, v in preds.items():
        z = (latents.float() + (t_end - tc) * v.float()).to(pipe.vae.dtype)
        if vc.scaling_factor is not None:
            z = z / vc.scaling_factor
        if vc.shift_factor is not None:
            z = z + vc.shift_factor
        img = pipe.image_processor.postprocess(pipe.vae.decode(z, return_dict=False)[0], output_type="pil")[0]
        img.save(f"{d}/{tag}_{int(time.time() * 1000)}_s{i:02d}_{k}.png")
