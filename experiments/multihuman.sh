#!/bin/bash
X_RELEASE="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
export X_RELEASE X_P="${X_P:-$X_RELEASE}"
export X_PYST="${X_PYST:-python3}" X_PYVB="${X_PYVB:-python3}"
export X_PYB="${X_PYB:-python3}" X_PYQ="${X_PYQ:-python3}"
mkdir -p "$X_P/checks/night" "$X_P/checks/pa" "$X_P/checks/mht" || exit 1
# MultiHuman Task 1, 160 samples, same env as full_run.sh. Usage: X_GPU=2 X_WAIT=full2 bash mht_run.sh mht_uni mht_plain [X_LIMIT=2 for a smoke test]
X_P=${X_P:-$X_RELEASE}; X_GPU=${X_GPU:-2}; X_WAIT=${X_WAIT:-none}; X_LOG=$X_P/checks/mht/mht_run.log; X_PYST=${X_PYST:-python3}
say(){ echo "$(date +%H:%M) [GPU$X_GPU] $*" | tee -a $X_LOG; }
while tmux has-session -t $X_WAIT 2>/dev/null; do sleep 120; done
for X_V in $(compgen -e | grep '^SHOTTREE_'); do unset $X_V; done
source "$X_RELEASE/scripts/experiment_env.sh"
for X_V in $(compgen -e | grep '^SHOTTREE_' | grep -v -x -e SHOTTREE_SEED_PER_SHOT -e SHOTTREE_ROUTE_NORM -e SHOTTREE_ROUTE_MARGIN); do unset $X_V; done
say "base env: $(for v in $(compgen -e | grep '^SHOTTREE_'); do printf '%s=%s ' $v "${!v}"; done)"
X_EXACT="SHOTTREE_EXACT=1 SHOTTREE_DRG_CTX=1.0 SHOTTREE_OFFLOAD=0"
for X_R in "$@"; do
  case $X_R in
    *_uni)   X_CFG="SHOTTREE_ROUTE=dial SHOTTREE_ROUTE_UNIFORM=1 SHOTTREE_ROUTE_GAMMA=3 SHOTTREE_ROUTE_GBLOCKS=18 SHOTTREE_ROUTE_R0=0.3";;
    *_ig3)   X_CFG="SHOTTREE_IG_ALL=3.0";;
    *_plain) X_CFG="SHOTTREE_PLAIN=1";;
    *) say "unknown run $X_R"; continue;;
  esac
  X_O=$X_P/checks/mht/out/$X_R; say "gen $X_R cfg=[$X_CFG] limit=${X_LIMIT:-all}"
  ( cd "$X_RELEASE/shottree" && env CUDA_VISIBLE_DEVICES=$X_GPU $X_EXACT $X_CFG $X_PYST "$X_RELEASE/experiments/mht_gen.py" --out $X_O ${X_LIMIT:+--limit $X_LIMIT} > $X_P/checks/mht/$X_R.gen.log 2>&1 ) || { say "FAIL $X_R (see $X_R.gen.log)"; continue; }
  say "done $X_R: $(ls $X_O/*.png 2>/dev/null | wc -l) png"
done
