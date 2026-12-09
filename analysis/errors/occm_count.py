import os as _release_os
from pathlib import Path as _ReleasePath
_RELEASE_ROOT = _ReleasePath(__file__).resolve().parents[2]
_PROJECT = _release_os.environ.get("X_P", str(_RELEASE_ROOT))

import json, csv, os, numpy as np, torch
from torchvision.ops import box_convert
from PIL import Image
from groundingdino.util.inference import load_model, load_image, predict
VB = f'{_PROJECT}/vistorybench'
m = load_model(f'{VB}/vistorybench/bench/content/GroundingDINO_SwinT_OGC.py', f'{VB}/data/pretrain/groundingdino/weights/groundingdino_swint_ogc.pth', device='cpu')
RUNS = ['lite_plain', 'lite_ig4', 'lite_uni']; rows = []
for run in RUNS:
    J = json.load(open(f'{VB}/data/bench_results/omnigen2/parallel/en/lite_{run}/metrics/cids/story_results.json'))
    for sid, v in sorted(J.items()):
        for k, s in v.items():
            if not k.startswith('shot-') or not isinstance(s, dict) or not s: continue
            sh = int(k.split('-')[1]); E = len(s)
            p = f'{VB}/data/outputs/omnigen2/parallel/en/{run}/{sid}/shot_{sh:02d}.png'
            if not os.path.exists(p): continue
            src, img = load_image(p)
            with torch.no_grad(): b, lg, _ = predict(model=m, image=img, caption='character', box_threshold=0.25, text_threshold=0.25, device='cpu')
            w, h = Image.open(p).size
            xy = box_convert((b * torch.Tensor([w, h, w, h])).int(), in_fmt='cxcywh', out_fmt='xyxy').numpy()
            D = sum(1 for x0, y0, x1, y1 in xy.tolist() if min(max(x1, 0), w) > min(max(x0, 0), w) and min(max(y1, 0), h) > min(max(y0, 0), h))
            rows.append({'run': run, 'story': sid, 'shot': sh, 'E': E, 'D': D, 'occm': 100 * np.exp(-abs(D - E) / (1e-6 + E))})
        print(run, sid, flush=True)
with open(f'{_PROJECT}/checks/leak/occm_counts.csv', 'w', newline='') as f:
    w_ = csv.DictWriter(f, fieldnames=list(rows[0])); w_.writeheader(); w_.writerows(rows)
print('\nrun          shots  extra  fewer  exact | OCCM recomputed (mean of story means) | by cast size: extra%')
for run in RUNS:
    R = [r for r in rows if r['run'] == run]
    st = {}; [st.setdefault(r['story'], []).append(r['occm']) for r in R]
    by = {}; [by.setdefault(min(r['E'], 4), []).append(r['D'] > r['E']) for r in R]
    print(f"{run:12s} {len(R):5d}  {sum(r['D'] > r['E'] for r in R):5d}  {sum(r['D'] < r['E'] for r in R):5d}  {sum(r['D'] == r['E'] for r in R):5d} | {np.mean([np.mean(x) for x in st.values()]):6.2f} (dataset mean {np.mean([r['occm'] for r in R]):6.2f})"
          + ' | ' + '  '.join(f"{k}:{100 * np.mean(x):.0f}%" for k, x in sorted(by.items())))
key = lambda r: (r['story'], r['shot']); A = {key(r): r for r in rows if r['run'] == 'lite_ig4'}; B = {key(r): r for r in rows if r['run'] == 'lite_uni'}
ks = [k for k in A if k in B]
print(f"\npaired shots {len(ks)}: extra under ours only {sum(B[k]['D'] > B[k]['E'] and not A[k]['D'] > A[k]['E'] for k in ks)}, under image guidance only {sum(A[k]['D'] > A[k]['E'] and not B[k]['D'] > B[k]['E'] for k in ks)}")
