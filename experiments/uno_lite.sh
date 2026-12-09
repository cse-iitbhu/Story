#!/bin/bash
X_RELEASE="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
export X_RELEASE X_P="${X_P:-$X_RELEASE}"
export X_PYST="${X_PYST:-python3}" X_PYVB="${X_PYVB:-python3}"
export X_PYB="${X_PYB:-python3}" X_PYQ="${X_PYQ:-python3}"
mkdir -p "$X_P/checks/night" "$X_P/checks/pa" "$X_P/checks/mht" || exit 1
X_P=${X_P:-$X_RELEASE}; X_LOG=$X_P/checks/uno_pair.log
say(){ echo "$(date +%H:%M) $*" | tee -a $X_LOG; }
for X_V in $(compgen -e | grep '^SHOTTREE_'); do unset $X_V; done
one(){ X_TS=$1; X_G=$2
  say "gen $X_TS gamma=$X_G"
  ( cd "$X_RELEASE/shottree" && env CUDA_VISIBLE_DEVICES=${X_GPU:-3} SHOTTREE_SEED_PER_SHOT=1 SHOTTREE_OFFLOAD=1 PYTHONPATH=$X_P/UNO \
      SHOTTREE_ROUTE=dial SHOTTREE_ROUTE_UNIFORM=1 SHOTTREE_ROUTE_GAMMA=$X_G SHOTTREE_ROUTE_R0=0.3 \
      "$X_PYB" scripts/generate.py --vistorybench_root $X_P/vistorybench --backbone uno --mode uno_parallel \
      --split lite --timestamp $X_TS > $X_P/checks/$X_TS.gen.log 2>&1 ) || { say "FAIL gen $X_TS"; return 1; }
  say "generated $X_TS: $(find $X_P/vistorybench/data/outputs/uno/uno_parallel/en/$X_TS -name 'shot_*.png' | wc -l) png"
  ( cd $X_P/vistorybench && CUDA_VISIBLE_DEVICES=${X_GPU:-3} flock $X_P/checks/night/.score.lock "$X_PYVB" bench_run.py \
      --method uno --mode uno_parallel --language en --timestamp $X_TS --split lite --metrics cids csd aesthetic diversity \
      > $X_P/checks/$X_TS.score.log 2>&1 ) && say "scored $X_TS" || say "FAIL score $X_TS"; }
one uno_g1 1 && one uno_uni 3
say "UNO PAIR DONE"
