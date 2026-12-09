"""Qwen-Image-Edit-2509 as a black-box multi-reference generator: shot prompt + up to 3 reference images in, one image out.
Output size 1344x768 (as the released ViStoryBench images); 40 steps, true CFG 4.0 (model card defaults)."""
from __future__ import annotations
import os, time
from typing import List, Tuple
from PIL import Image, ImageOps

class QwenEditBackend:
    MAX_REFS = 3

    def __init__(self, proto: dict, cond: dict):
        import torch
        from diffusers import QwenImageEditPlusPipeline
        mp = os.environ.get("QIE_MODEL", "Qwen/Qwen-Image-Edit-2509")
        self.pipe = QwenImageEditPlusPipeline.from_pretrained(mp, torch_dtype=torch.bfloat16)
        if os.environ.get("SHOTTREE_OFFLOAD") == "1":
            self.pipe.enable_model_cpu_offload()
        else:
            self.pipe.to("cuda")
        from . import qie_route as _R
        self._route = _R.enabled_from_env()
        if self._route:
            _R.install(self.pipe.transformer)
        self.steps = int(os.environ.get("QIE_STEPS", 40)); self.cfg = float(os.environ.get("QIE_CFG", 4.0))
        self.W, self.H = 1344, 768

    def __call__(self, prompt: str, ref_paths: List[str], parent_paths: List[str], seed: int) -> Tuple[Image.Image, dict]:
        import torch
        t0 = time.time(); torch.cuda.reset_peak_memory_stats()
        paths = (list(ref_paths) + list(parent_paths))
        used = paths[: self.MAX_REFS]
        imgs = [ImageOps.exif_transpose(Image.open(p)).convert("RGB") for p in used]
        if not imgs:                                   # shot without characters: neutral canvas (model needs an input image)
            imgs = [Image.new("RGB", (self.W, self.H), (128, 128, 128))]
        if self._route:
            from . import qie_route as _R
            _R.start_shot(self.steps, has_refs=bool(used))
        try:
            out = self.pipe(image=imgs, prompt=prompt, negative_prompt=" ", true_cfg_scale=self.cfg,
                        num_inference_steps=self.steps, width=self.W, height=self.H,
                        generator=torch.Generator("cuda").manual_seed(int(seed))).images[0]
        finally:
            if self._route:
                from . import qie_route as _R
                _nb = _R.ST.calls_biased
                _R.end_shot()
        stats = {"seconds": time.time() - t0, "n_images_in": len(used), "n_refs_dropped": max(0, len(paths) - self.MAX_REFS),
                 "peak_mem_gb": torch.cuda.max_memory_allocated() / 1e9, "steps": self.steps, "true_cfg": self.cfg}
        if self._route:
            stats["route_uniform"] = {"gamma": float(os.environ.get("SHOTTREE_ROUTE_GAMMA", "3")), "r0": float(os.environ.get("SHOTTREE_ROUTE_R0", "0.3")), "biased_attn_calls": _nb}
        return out, stats
