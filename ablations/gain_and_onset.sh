#!/bin/bash
X_RELEASE="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
export X_RELEASE X_P="${X_P:-$X_RELEASE}"
export X_PYST="${X_PYST:-python3}" X_PYVB="${X_PYVB:-python3}"
export X_PYB="${X_PYB:-python3}" X_PYQ="${X_PYQ:-python3}"
mkdir -p "$X_P/checks/night" "$X_P/checks/pa" "$X_P/checks/mht" || exit 1
# Dev ablations on one GPU, exact protocol (same env as the Lite rows). Usage: X_GPU=3 bash ablate.sh
X_P=${X_P:-$X_RELEASE}; X_VB=$X_P/vistorybench; X_LOG=$X_P/checks/ablate.log; X_GPU=${X_GPU:-3}
X_OUT=$X_VB/data/outputs/omnigen2/parallel/en
say(){ echo "$(date +%H:%M) $*" | tee -a $X_LOG; }
for X_V in $(compgen -e | grep '^SHOTTREE_'); do unset $X_V; done
source "$X_RELEASE/scripts/experiment_env.sh"
for X_V in $(compgen -e | grep '^SHOTTREE_' | grep -v -x -e SHOTTREE_SEED_PER_SHOT -e SHOTTREE_ROUTE_NORM -e SHOTTREE_ROUTE_MARGIN); do unset $X_V; done
X_EXACT="SHOTTREE_EXACT=1 SHOTTREE_DRG_CTX=1.0 SHOTTREE_OFFLOAD=0"
X_DEV=02,03,04,05,06
abl(){ X_TS=$1; X_CFG=$2
  [ -e $X_OUT/$X_TS ] && { say "REFUSE: $X_TS exists"; return 1; }
  say "gen $X_TS on GPU$X_GPU cfg=[$X_CFG]"
  ( cd "$X_RELEASE/shottree" && env CUDA_VISIBLE_DEVICES=$X_GPU SHOTTREE_ONLY="$ALL" $X_EXACT $X_CFG "$X_PYST" scripts/generate.py \
      --vistorybench_root $X_VB --backbone omnigen2 --mode parallel --story_ids $X_DEV --timestamp $X_TS > $X_P/checks/$X_TS.gen.log 2>&1 ) || { say "FAIL gen $X_TS"; return 1; }
  say "generated $X_TS: $(find $X_OUT/$X_TS -name 'shot_*.png' | wc -l) png (dev has 36)"
  ( cd $X_VB && CUDA_VISIBLE_DEVICES=$X_GPU flock $X_P/checks/night/.score.lock "$X_PYVB" bench_run.py --method omnigen2 --mode parallel \
      --language en --timestamp $X_TS --split full --metrics cids csd aesthetic diversity > $X_P/checks/$X_TS.score.log 2>&1 ) && say "scored $X_TS" || say "FAIL score $X_TS"
  flock $X_P/checks/night/.fix.lock bash "$X_RELEASE/scripts/fix_benchmark_names.sh" >> $X_P/checks/night/fix.log 2>&1; }
abl rt_igfrom "SHOTTREE_IG_ALL=4.0 SHOTTREE_IG_FROM=0.3 SHOTTREE_IG_BASE=2.0"
abl rt_g2 "SHOTTREE_ROUTE=dial SHOTTREE_ROUTE_UNIFORM=1 SHOTTREE_ROUTE_GAMMA=2 SHOTTREE_ROUTE_R0=0.3"
abl rt_g5 "SHOTTREE_ROUTE=dial SHOTTREE_ROUTE_UNIFORM=1 SHOTTREE_ROUTE_GAMMA=5 SHOTTREE_ROUTE_R0=0.3"
abl rt_r0early "SHOTTREE_ROUTE=dial SHOTTREE_ROUTE_UNIFORM=1 SHOTTREE_ROUTE_GAMMA=3 SHOTTREE_ROUTE_G=0:0.02 SHOTTREE_ROUTE_R0=0"
abl rt_r0late "SHOTTREE_ROUTE=dial SHOTTREE_ROUTE_UNIFORM=1 SHOTTREE_ROUTE_GAMMA=3 SHOTTREE_ROUTE_R0=0.6"
say "ABLATIONS DONE"
