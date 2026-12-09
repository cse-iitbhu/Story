"""Character-level context: pass the shared characters of an earlier shot, not the whole shot.

For a child shot v with parent u, the characters in C_u ∩ C_v are located in the parent
image and cropped; the crops replace the parent image as context. Detection uses OWLv2
with generic queries (independent of the evaluator's GroundingDINO); each shared
character is assigned the detected box whose crop is most similar (DINOv2 CLS cosine)
to that character's reference image. One box per character, boxes are not reused.
If no box passes the score threshold for a character, that character gets no crop.
"""
from __future__ import annotations

import hashlib
import os
from typing import Dict, List

from PIL import Image

_M = {}
QUERIES = ["a person", "a character", "an animal", "a cartoon character", "a creature"]


def _models(device):
    if not _M:
        import torch
        from transformers import AutoImageProcessor, AutoModel, Owlv2ForObjectDetection, Owlv2Processor

        _M["op"] = Owlv2Processor.from_pretrained("google/owlv2-base-patch16-ensemble")
        _M["om"] = Owlv2ForObjectDetection.from_pretrained("google/owlv2-base-patch16-ensemble").to(device).eval()
        _M["dp"] = AutoImageProcessor.from_pretrained("facebook/dinov2-base")
        _M["dm"] = AutoModel.from_pretrained("facebook/dinov2-base", torch_dtype=torch.float16).to(device).eval()
    return _M


def _boxes(img: Image.Image, device, thr: float):
    import torch

    m = _models(device)
    inp = m["op"](text=[QUERIES], images=img, return_tensors="pt").to(device)
    with torch.no_grad():
        out = m["om"](**inp)
    side = max(img.size)  # OWLv2 pads to a square
    res = m["op"].post_process_object_detection(out, threshold=thr, target_sizes=torch.tensor([[side, side]]))[0]
    keep = torch.ops.torchvision.nms(res["boxes"], res["scores"], 0.5) if len(res["boxes"]) else []
    W, H = img.size
    bx = []
    for k in keep:
        x0, y0, x1, y1 = res["boxes"][k].tolist()
        x0, y0, x1, y1 = max(0, x0), max(0, y0), min(W, x1), min(H, y1)
        if (x1 - x0) * (y1 - y0) >= 0.01 * W * H:
            bx.append((x0, y0, x1, y1))
    return bx


def _emb(imgs, device):
    import torch

    m = _models(device)
    inp = m["dp"](images=imgs, return_tensors="pt").to(device)
    with torch.no_grad():
        e = m["dm"](pixel_values=inp["pixel_values"].half()).last_hidden_state[:, 0].float()
    return torch.nn.functional.normalize(e, dim=-1)


def character_crops(parent_path: str, shared: Dict[str, str], out_dir: str, device="cuda",
                    thr: float = 0.15, pad: float = 0.08) -> List[str]:
    """shared: character key -> reference image path. Returns crop paths (cached on disk)."""
    if not shared:
        return []
    os.makedirs(out_dir, exist_ok=True)
    tag = hashlib.md5((parent_path + "|" + ",".join(sorted(shared))).encode()).hexdigest()[:10]
    stem = os.path.splitext(os.path.basename(parent_path))[0]
    img = Image.open(parent_path).convert("RGB")
    W, H = img.size
    bx = _boxes(img, device, thr)
    if not bx:
        return []
    crops = []
    for (x0, y0, x1, y1) in bx:
        dx, dy = pad * (x1 - x0), pad * (y1 - y0)
        crops.append(img.crop((int(max(0, x0 - dx)), int(max(0, y0 - dy)), int(min(W, x1 + dx)), int(min(H, y1 + dy)))))
    keys = sorted(shared)
    refs = [Image.open(shared[k]).convert("RGB") for k in keys]
    sim = _emb(refs, device) @ _emb(crops, device).T          # chars x boxes
    paths, used = [], set()
    for _ in keys:                                              # greedy one-to-one assignment
        s = sim.clone()
        for j in used:
            s[:, j] = -1
        if s.max() < 0:
            break
        ci, bj = divmod(int(s.argmax()), s.shape[1])
        used.add(bj)
        sim[ci, :] = -2
        p = os.path.join(out_dir, f"{stem}_{tag}_{keys[ci]}.png".replace(" ", "_"))
        crops[bj].save(p)
        paths.append(p)
    return paths
