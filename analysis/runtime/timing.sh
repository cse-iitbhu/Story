#!/bin/bash
X_RELEASE="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)"
export X_RELEASE X_P="${X_P:-$X_RELEASE}"
export X_PYST="${X_PYST:-python3}" X_PYVB="${X_PYVB:-python3}"
export X_PYB="${X_PYB:-python3}" X_PYQ="${X_PYQ:-python3}"
mkdir -p "$X_P/checks/night" "$X_P/checks/pa" "$X_P/checks/mht" || exit 1
# Timing on 3 Lite shots: plain vs Reference Gain, exact protocol, patched code. Also checks the uniform images still match lite_uni.
X_P=${X_P:-$X_RELEASE}; X_VB=$X_P/vistorybench; X_GPU=${X_GPU:-1}; X_OUT=$X_VB/data/outputs/omnigen2/parallel/en
for X_V in $(compgen -e | grep '^SHOTTREE_'); do unset $X_V; done
source "$X_RELEASE/scripts/experiment_env.sh"
for X_V in $(compgen -e | grep '^SHOTTREE_' | grep -v -x -e SHOTTREE_SEED_PER_SHOT -e SHOTTREE_ROUTE_NORM -e SHOTTREE_ROUTE_MARGIN); do unset $X_V; done
X_EXACT="SHOTTREE_EXACT=1 SHOTTREE_DRG_CTX=1.0 SHOTTREE_OFFLOAD=0"
X_T=tm$(date +%H%M)
for X_R in plain uni; do
  X_CFG=$([ $X_R = uni ] && echo "SHOTTREE_ROUTE=dial SHOTTREE_ROUTE_UNIFORM=1 SHOTTREE_ROUTE_GAMMA=3 SHOTTREE_ROUTE_GBLOCKS=18 SHOTTREE_ROUTE_R0=0.3" || echo "SHOTTREE_PLAIN=1")
  ( cd "$X_RELEASE/shottree" && env CUDA_VISIBLE_DEVICES=$X_GPU SHOTTREE_ONLY="01:1,2,3" $X_EXACT $X_CFG "$X_PYST" scripts/generate.py \
      --vistorybench_root $X_VB --backbone omnigen2 --mode parallel --story_ids 01 --split lite --timestamp ${X_T}_$X_R > $X_P/checks/${X_T}_$X_R.gen.log 2>&1 )
done
"$X_PYST" - "$X_T" <<'PY'
import json, glob, sys, numpy as np; from PIL import Image
import os
t = sys.argv[1]
L = os.path.join(os.environ["X_RELEASE"], "shottree/runs/logs/omnigen2/parallel")
O = os.path.join(os.environ["X_P"], "vistorybench/data/outputs/omnigen2/parallel/en")
sec = {r: [json.load(open(f))["seconds"] for f in sorted(glob.glob(f"{L}/{t}_{r}/01/shot_*.json"))] for r in ("plain", "uni")}
for r, s in sec.items(): print(r, [round(x, 1) for x in s])
p, u = np.mean(sec["plain"][1:]), np.mean(sec["uni"][1:])           # first shot includes warm-up
print(f"seconds per shot (shots 2-3): plain {p:.1f}  Reference Gain {u:.1f}  overhead {100*(u/p-1):+.1f}%")
for k in (1, 2, 3):
    a = np.asarray(Image.open(f"{O}/{t}_uni/01/shot_{k:02d}.png"), float); b = np.asarray(Image.open(f"{O}/lite_uni/01/shot_{k:02d}.png"), float)
    print(f"shot {k}: patched uniform vs lite_uni pixel diff {np.abs(a-b).mean():.2f} (should be ~0)")
PY
