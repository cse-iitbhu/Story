#!/bin/bash
X_RELEASE="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
export X_RELEASE X_P="${X_P:-$X_RELEASE}"
export X_PYST="${X_PYST:-python3}" X_PYVB="${X_PYVB:-python3}"
export X_PYB="${X_PYB:-python3}" X_PYQ="${X_PYQ:-python3}"
mkdir -p "$X_P/checks/night" "$X_P/checks/pa" "$X_P/checks/mht" || exit 1
# OmniGen2 on the 55 stories outside Lite and dev; same code, env and settings as lite_run3.sh (exact, offload off).
# Usage: X_GPU=1 X_WAIT=judge1 bash full_run.sh full_uni full_ig4
X_P=${X_P:-$X_RELEASE}; X_VB=$X_P/vistorybench; X_LOG=$X_P/checks/full_run.log; X_GPU=${X_GPU:-1}; X_WAIT=${X_WAIT:-none}
X_OUT=$X_VB/data/outputs/omnigen2/parallel/en; X_BR=$X_VB/data/bench_results/omnigen2/parallel/en
X_PYST=${X_PYST:-python3}; X_PYVB=${X_PYVB:-python3}
say(){ echo "$(date +%H:%M) [GPU$X_GPU] $*" | tee -a $X_LOG; }
while tmux has-session -t $X_WAIT 2>/dev/null; do sleep 120; done
for X_V in $(compgen -e | grep '^SHOTTREE_'); do unset $X_V; done
source "$X_RELEASE/scripts/experiment_env.sh"
for X_V in $(compgen -e | grep '^SHOTTREE_' | grep -v -x -e SHOTTREE_SEED_PER_SHOT -e SHOTTREE_ROUTE_NORM -e SHOTTREE_ROUTE_MARGIN); do unset $X_V; done
say "base env: $(for v in $(compgen -e | grep '^SHOTTREE_'); do printf '%s=%s ' $v "${!v}"; done)"
X_EXACT="SHOTTREE_EXACT=1 SHOTTREE_DRG_CTX=1.0 SHOTTREE_OFFLOAD=0"
read X_IDS X_NSHOT <<< "$($X_PYVB -c "
import json, glob, os
lite = set('01,08,09,15,17,19,24,27,28,29,32,41,52,53,55,57,60,64,68,79'.split(',')); dev = {'02','03','04','05','06'}
ids, n = [], 0
for f in sorted(glob.glob('$X_VB/data/dataset/ViStory/*/story.json')):
    s = os.path.basename(os.path.dirname(f))
    if s in lite or s in dev: continue
    d = json.load(open(f, encoding='utf-8-sig')); ids.append(s); n += len(d.get('Shots', d.get('shots', [])))
print(','.join(ids), n)")"
say "held-out set: $(echo $X_IDS | tr ',' '\n' | wc -l) stories, $X_NSHOT shots: $X_IDS"
run(){ X_TS=$1; X_CFG=$2
  [ -e $X_OUT/$X_TS ] && [ -z "$X_RESUME" ] && { say "REFUSE: $X_TS exists"; return 1; }
  say "gen $X_TS cfg=[$X_CFG]"
  ( cd "$X_RELEASE/shottree" && env CUDA_VISIBLE_DEVICES=$X_GPU $X_EXACT $X_CFG $X_PYST scripts/generate.py --vistorybench_root $X_VB \
      --backbone omnigen2 --mode parallel --timestamp $X_TS --story_ids $X_IDS > $X_P/checks/$X_TS.gen.log 2>&1 ) || { say "FAIL gen $X_TS"; return 1; }
  X_N=$(find $X_OUT/$X_TS -name 'shot_*.png' | wc -l)
  [ "$X_N" -eq "$X_NSHOT" ] || { say "FAIL gen $X_TS: $X_N png, expected $X_NSHOT"; return 1; }
  say "generated $X_TS: $X_N png"
  ( cd $X_VB && CUDA_VISIBLE_DEVICES=$X_GPU flock $X_P/checks/night/.score.lock $X_PYVB bench_run.py --method omnigen2 --mode parallel \
      --language en --timestamp $X_TS --split full --metrics cids csd aesthetic diversity > $X_P/checks/$X_TS.score.log 2>&1 ) || { say "FAIL score $X_TS"; return 1; }
  for d in "$X_BR"/[0-9][0-9][0-9][0-9][0-9][0-9][0-9][0-9]_[0-9][0-9][0-9][0-9][0-9][0-9]; do
    [ -f "$d/metadata.json" ] || continue
    n=$($X_PYVB -c "import json;print(json.load(open('$d/metadata.json'))['run']['outputs_timestamp'])")
    [ "$n" = "$X_TS" ] && [ ! -e $X_BR/$X_TS ] && mv "$d" $X_BR/$X_TS; done
  [ -e $X_BR/$X_TS/summary.json ] && say "scored $X_TS" || say "scored $X_TS but RENAME FAILED, check $X_BR"; }
for X_R in "$@"; do case $X_R in
  full_uni)   X_C="SHOTTREE_ROUTE=dial SHOTTREE_ROUTE_UNIFORM=1 SHOTTREE_ROUTE_GAMMA=3 SHOTTREE_ROUTE_GBLOCKS=18 SHOTTREE_ROUTE_R0=0.3";;
  full_ig4)   X_C="SHOTTREE_IG_ALL=4.0";;
  full_plain) X_C="SHOTTREE_PLAIN=1";;
  *) say "unknown run $X_R"; continue;; esac
  run $X_R "$X_C"; done
say "FULL DONE: $*"
