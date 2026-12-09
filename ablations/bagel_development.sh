#!/bin/bash
X_RELEASE="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
export X_RELEASE X_P="${X_P:-$X_RELEASE}"
export X_PYST="${X_PYST:-python3}" X_PYVB="${X_PYVB:-python3}"
export X_PYB="${X_PYB:-python3}" X_PYQ="${X_PYQ:-python3}"
mkdir -p "$X_P/checks/night" "$X_P/checks/pa" "$X_P/checks/mht" || exit 1
X_P=${X_P:-$X_RELEASE}; X_VB=$X_P/vistorybench; X_LOG=$X_P/checks/bagel_dev.log
say(){ echo "$(date +%H:%M) $*" | tee -a $X_LOG; }
while tmux has-session -t abl3 2>/dev/null; do sleep 300; done
for X_V in $(compgen -e | grep '^SHOTTREE_'); do unset $X_V; done
source "$X_RELEASE/scripts/experiment_env.sh"
for X_V in $(compgen -e | grep '^SHOTTREE_' | grep -v -x -e SHOTTREE_SEED_PER_SHOT); do unset $X_V; done
X_U="SHOTTREE_ROUTE=dial SHOTTREE_ROUTE_UNIFORM=1 SHOTTREE_ROUTE_R0=0.3"
one(){ X_TS=$1; X_CFG=$2
  say "gen $X_TS cfg=[$X_CFG]"
  ( cd "$X_RELEASE/shottree" && env CUDA_VISIBLE_DEVICES=${X_GPU:-3} BAGEL_REPO=$X_P/Bagel BAGEL_MODEL=$X_P/models/BAGEL-7B-MoT VISTORYBENCH_ROOT=$X_VB PYTHONPATH=.:$X_VB SHOTTREE_SEED_PER_SHOT=1 SHOTTREE_ONLY="$ALL" $X_CFG "$X_PYB" scripts/generate.py \
      --vistorybench_root $X_VB --backbone bagel --mode parallel --story_ids 02,03,04,05,06 --timestamp $X_TS > $X_P/checks/$X_TS.gen.log 2>&1 ) || { say "FAIL gen $X_TS"; return 1; }
  say "generated $X_TS: $(find $X_VB/data/outputs/bagel/parallel/en/$X_TS -name 'shot_*.png' | wc -l) png (dev has 36)"
  ( cd $X_VB && CUDA_VISIBLE_DEVICES=${X_GPU:-3} flock $X_P/checks/night/.score.lock "$X_PYVB" bench_run.py --method bagel --mode parallel \
      --language en --timestamp $X_TS --split full --metrics cids csd aesthetic diversity > $X_P/checks/$X_TS.score.log 2>&1 ) && say "scored $X_TS" || say "FAIL score $X_TS"; }
one bg_plain "$X_U SHOTTREE_ROUTE_GAMMA=1" && one bg_ig4 "$X_U SHOTTREE_ROUTE_GAMMA=1 SHOTTREE_IG_ALL=4.0" && one bg_uni "$X_U SHOTTREE_ROUTE_GAMMA=3"
X_O=$X_VB/data/outputs/bagel/parallel/en
for r in bg_ig4 bg_uni; do say "$r vs bg_plain on 04/shot_03: $("$X_PYVB" -c "
import numpy as np; from PIL import Image
a,b=[np.asarray(Image.open('$X_O/'+x+'/04/shot_03.png'),float) for x in ('$r','bg_plain')]; print(round(float(np.abs(a-b).mean()),1))") (must be > 5)"; done
say "BAGEL DEV DONE"
