#!/bin/bash
X_RELEASE="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
export X_RELEASE X_P="${X_P:-$X_RELEASE}"
export X_PYST="${X_PYST:-python3}" X_PYVB="${X_PYVB:-python3}"
export X_PYB="${X_PYB:-python3}" X_PYQ="${X_PYQ:-python3}"
mkdir -p "$X_P/checks/night" "$X_P/checks/pa" "$X_P/checks/mht" || exit 1
# BAGEL Lite, same protocol as bagel_dev.sh. Usage: X_GPU=3 bash bagel_lite.sh "bgl_plain:1:" "bgl_uni:3:"   (name:gamma:IG_ALL)
X_P=${X_P:-$X_RELEASE}; X_VB=$X_P/vistorybench; X_LOG=$X_P/checks/bagel_lite.log; X_GPU=${X_GPU:-3}
say(){ echo "$(date +%H:%M) [GPU$X_GPU] $*" | tee -a $X_LOG; }
for X_V in $(compgen -e | grep '^SHOTTREE_'); do unset $X_V; done
source "$X_RELEASE/scripts/experiment_env.sh"
for X_V in $(compgen -e | grep '^SHOTTREE_' | grep -v -x -e SHOTTREE_SEED_PER_SHOT); do unset $X_V; done
X_U="SHOTTREE_ROUTE=dial SHOTTREE_ROUTE_UNIFORM=1 SHOTTREE_ROUTE_R0=0.3"
X_BR=$X_VB/data/bench_results/bagel/parallel/en
one(){ X_TS=$1; X_CFG=$2
  [ -e $X_VB/data/outputs/bagel/parallel/en/$X_TS ] && { say "REFUSE: $X_TS exists"; return 1; }
  say "gen $X_TS cfg=[$X_CFG]"
  ( cd "$X_RELEASE/shottree" && env CUDA_VISIBLE_DEVICES=$X_GPU BAGEL_REPO=$X_P/Bagel BAGEL_MODEL=$X_P/models/BAGEL-7B-MoT VISTORYBENCH_ROOT=$X_VB PYTHONPATH=.:$X_VB SHOTTREE_SEED_PER_SHOT=1 $X_CFG \
      "$X_PYB" scripts/generate.py --vistorybench_root $X_VB --backbone bagel --mode parallel --split lite --timestamp $X_TS > $X_P/checks/$X_TS.gen.log 2>&1 ) || { say "FAIL gen $X_TS"; return 1; }
  X_N=$(find $X_VB/data/outputs/bagel/parallel/en/$X_TS -name "shot_*.png" | wc -l); [ "$X_N" -eq 306 ] || { say "FAIL gen $X_TS: $X_N png, expected 306"; return 1; }
  say "generated $X_TS: $(find $X_VB/data/outputs/bagel/parallel/en/$X_TS -name 'shot_*.png' | wc -l) png (lite has 306)"
  ( cd $X_VB && CUDA_VISIBLE_DEVICES=$X_GPU flock $X_P/checks/night/.score.lock "$X_PYVB" bench_run.py --method bagel --mode parallel \
      --language en --timestamp $X_TS --split lite --metrics cids csd aesthetic diversity > $X_P/checks/$X_TS.score.log 2>&1 ) || { say "FAIL score $X_TS"; return 1; }
  for d in "$X_BR"/[0-9][0-9][0-9][0-9][0-9][0-9][0-9][0-9]_[0-9][0-9][0-9][0-9][0-9][0-9]; do
    [ -f "$d/metadata.json" ] || continue
    n=$("$X_PYVB" -c "import json;print(json.load(open('$d/metadata.json'))['run']['outputs_timestamp'])")
    [ "$n" = "$X_TS" ] && [ ! -e $X_BR/$X_TS ] && mv "$d" $X_BR/$X_TS; done
  [ -e $X_BR/$X_TS/summary.json ] && say "scored $X_TS -> bench_results/bagel/parallel/en/$X_TS" || say "scored $X_TS but RENAME FAILED, check $X_BR"; }
for X_A in "$@"; do IFS=: read X_N X_G X_I <<< "$X_A"
  one $X_N "$X_U SHOTTREE_ROUTE_GAMMA=$X_G ${X_I:+SHOTTREE_IG_ALL=$X_I}" || break; done
say "DONE: $*"
