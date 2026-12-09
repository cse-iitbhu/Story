"""Generators used as black boxes: shot prompt + a list of images in, one image out.

Both wrappers reproduce ViStoryBench's own adapters for these models
(data_process/inference_custom/omnigen2/{run_custom,api_server}.py and
data_process/inference_custom/uno/inference_custom.py). The only change a
topology makes is *which extra images* (generated parent shots) are appended
after the character references.
"""
from __future__ import annotations

import os
import time
from typing import List, Tuple

from PIL import Image, ImageOps


class OmniGen2Backend:
    def __init__(self, model_path: str, proto: dict, cond: dict):
        import torch
        from omnigen2.models.transformers.transformer_omnigen2 import OmniGen2Transformer2DModel  # type: ignore
        from omnigen2.pipelines.omnigen2.pipeline_omnigen2 import OmniGen2Pipeline  # type: ignore

        dtype = torch.bfloat16
        pipe = OmniGen2Pipeline.from_pretrained(model_path, torch_dtype=dtype, trust_remote_code=True)
        pipe.transformer = OmniGen2Transformer2DModel.from_pretrained(model_path, subfolder="transformer", torch_dtype=dtype)
        if proto.get("taylorseer") and os.environ.get("SHOTTREE_EXACT") != "1":
            pipe.enable_taylorseer = True
        # SHOTTREE_SMOKE=1: low-VRAM pipeline check for a 16 GB GPU (e.g. Colab T4).
        # Smaller images, fewer steps, weights offloaded to CPU. Never use these images in the paper.
        self.smoke = os.environ.get("SHOTTREE_SMOKE") == "1"
        if self.smoke:
            pipe.enable_model_cpu_offload()
            proto = dict(proto, width=768, height=448, num_inference_steps=20)
            self.pipe = pipe
        else:
            if os.environ.get("SHOTTREE_OFFLOAD") == "1":
                pipe.enable_model_cpu_offload(); self.pipe = pipe
            else:
                self.pipe = pipe.to("cuda")
        self.proto, self.cond = proto, cond
        from shottree import drg as _drg
        _drg.install(self.pipe)
        from shottree import pdc as _pdc
        _pdc.install(self.pipe)

    def __call__(self, prompt: str, ref_paths: List[str], parent_paths: List[str], seed: int) -> Tuple[Image.Image, dict]:
        import torch

        p, c = self.proto, self.cond
        budget = c["max_total_images"] - len(ref_paths)
        parent_paths = parent_paths[: max(0, budget)]
        imgs = [ImageOps.exif_transpose(Image.open(x).convert("RGB")) for x in ref_paths + parent_paths]
        side = int(os.environ.get("SHOTTREE_PARENT_SIDE", c.get("parent_max_side", 0)) or 0)
        if side:
            for k in range(len(ref_paths), len(imgs)):
                imgs[k].thumbnail((side, side))
        if not parent_paths:
            suffix = c["omnigen2_suffix_no_parent"]
        elif len(parent_paths) == 1:
            suffix = c["omnigen2_suffix_parent"]
        else:
            suffix = c["omnigen2_suffix_parents"].format(k=len(parent_paths))
        ig = p["image_guidance_scale"]
        if parent_paths and c.get("parent_image_guidance"):
            ig = float(c["parent_image_guidance"])
        import os as _os
        if _os.environ.get("SHOTTREE_IG_ALL"):          # control: same guidance for every shot
            ig = float(_os.environ["SHOTTREE_IG_ALL"])
        elif parent_paths and _os.environ.get("SHOTTREE_IG_PARENT"):
            ig = float(_os.environ["SHOTTREE_IG_PARENT"])
        drg_ctx = os.environ.get("SHOTTREE_DRG_CTX") or c.get("drg_ctx")
        if drg_ctx and parent_paths:
            ig = p["image_guidance_scale"]                  # character references keep full guidance
            self.pipe._drg = (len(ref_paths), float(drg_ctx))
            self.pipe._ctx_tau = float(os.environ.get("SHOTTREE_CTX_TAU", "0"))
        else:
            self.pipe._drg = None
        pdc_on = os.environ.get("SHOTTREE_PDC") == "1" and bool(parent_paths)
        self.pipe.transformer.rope_embedder._ctx_start = len(ref_paths) if pdc_on else None
        gen = torch.Generator(device="cuda").manual_seed(int(seed))
        torch.cuda.synchronize()
        t0 = time.time()
        out = self.pipe(prompt=prompt + suffix, align_res=False, input_images=imgs if imgs else None,
                        width=p["width"], height=p["height"], num_inference_steps=p["num_inference_steps"],
                        max_sequence_length=p["max_sequence_length"], text_guidance_scale=p["text_guidance_scale"],
                        image_guidance_scale=ig, cfg_range=((0.0, 1.0) if os.environ.get("SHOTTREE_EXACT") == "1" else ((0.0, float(os.environ["SHOTTREE_CFG_HI"])) if os.environ.get("SHOTTREE_CFG_HI") else tuple(p["cfg_range"]))),
                        negative_prompt=p["negative_prompt"], num_images_per_prompt=1, generator=gen,
                        output_type="pil")
        torch.cuda.synchronize()
        stats = {"seconds": time.time() - t0, "n_images_in": len(imgs), "n_parents_used": len(parent_paths), "pdc": pdc_on, "image_guidance": ig, "drg_ctx": (float(drg_ctx) if drg_ctx and parent_paths else None),
                 "peak_mem_gb": torch.cuda.max_memory_allocated() / 1024 ** 3}
        return out.images[0], stats


class UNOBackend:
    def __init__(self, proto: dict, cond: dict):
        from accelerate import Accelerator
        from uno.flux.pipeline import UNOPipeline  # type: ignore

        acc = Accelerator()
        self.pipe = UNOPipeline(proto["model_type"], acc.device, False, only_lora=proto["only_lora"],
                                lora_rank=proto["lora_rank"])
        self.proto, self.cond = proto, cond

    def __call__(self, prompt: str, ref_paths: List[str], parent_paths: List[str], seed: int) -> Tuple[Image.Image, dict]:
        import torch
        from uno.flux.pipeline import preprocess_ref  # type: ignore

        p, c = self.proto, self.cond
        budget = c["max_total_images"] - len(ref_paths)
        parent_paths = parent_paths[: max(0, budget)]
        refs = [Image.open(x) for x in ref_paths + parent_paths]
        size = 512 if len(refs) == 1 else 320  # ViStoryBench UNO adapter
        refs = [preprocess_ref(r, size) for r in refs]
        torch.cuda.synchronize()
        t0 = time.time()
        img = self.pipe(prompt=prompt, width=p["width"], height=p["height"], guidance=p["guidance"],
                        num_steps=p["num_steps"], seed=int(seed), ref_imgs=refs, pe=p["pe"])
        torch.cuda.synchronize()
        stats = {"seconds": time.time() - t0, "n_images_in": len(refs), "n_parents_used": len(parent_paths),
                 "peak_mem_gb": torch.cuda.max_memory_allocated() / 1024 ** 3}
        return img, stats
