#!/bin/bash
X_RELEASE="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)"
export X_RELEASE X_P="${X_P:-$X_RELEASE}"
export X_PYST="${X_PYST:-python3}" X_PYVB="${X_PYVB:-python3}"
export X_PYB="${X_PYB:-python3}" X_PYQ="${X_PYQ:-python3}"
mkdir -p "$X_P/checks/night" "$X_P/checks/pa" "$X_P/checks/mht" || exit 1
# Attention + x0 capture on all 36 dev shots, after a gate: dumps must not change the images beyond GPU run-to-run noise.
X_P=${X_P:-$X_RELEASE}; X_VB=$X_P/vistorybench; X_OUT=$X_VB/data/outputs/omnigen2/parallel/en; X_D=$X_P/diag
X_LOG=$X_P/checks/diag_run.log; X_GPU=${X_GPU:-2}; X_WAIT=${X_WAIT:-none}; X_PY="$X_PYVB"
say(){ echo "$(date +%H:%M) [GPU$X_GPU] $*" | tee -a $X_LOG; }
while tmux has-session -t $X_WAIT 2>/dev/null; do sleep 300; done
for X_V in $(compgen -e | grep '^SHOTTREE_'); do unset $X_V; done
source "$X_RELEASE/scripts/experiment_env.sh"
for X_V in $(compgen -e | grep '^SHOTTREE_' | grep -v -x -e SHOTTREE_SEED_PER_SHOT -e SHOTTREE_ROUTE_NORM -e SHOTTREE_ROUTE_MARGIN); do unset $X_V; done
X_EXACT="SHOTTREE_EXACT=1 SHOTTREE_DRG_CTX=1.0 SHOTTREE_OFFLOAD=0"
X_U="SHOTTREE_ROUTE=dial SHOTTREE_ROUTE_UNIFORM=1 SHOTTREE_ROUTE_R0=0.3"
gen(){ X_TS=$1; X_ONLY=$2; X_CFG=$3
  [ -e $X_OUT/$X_TS ] && { say "REFUSE: $X_TS exists"; return 1; }
  say "gen $X_TS cfg=[$X_CFG]"
  ( cd "$X_RELEASE/shottree" && env CUDA_VISIBLE_DEVICES=$X_GPU SHOTTREE_ONLY="$X_ONLY" $X_EXACT $X_CFG "$X_PYST" scripts/generate.py \
      --vistorybench_root $X_VB --backbone omnigen2 --mode parallel --story_ids 02,03,04,05,06 --timestamp $X_TS > $X_P/checks/$X_TS.gen.log 2>&1 ) || { say "FAIL gen $X_TS"; return 1; }
  say "generated $X_TS: $(find $X_OUT/$X_TS -name 'shot_*.png' | wc -l) png"; }
meandiff(){ $X_PY -c "
import numpy as np, glob; from PIL import Image
a=sorted(glob.glob('$X_OUT/$1/*/shot_*.png')); m=[]
for f in a:
    x,y=[np.asarray(Image.open(p),float) for p in (f,f.replace('/$1/','/$2/'))]; m.append(np.abs(x-y).mean())
print(len(a), round(max(m),2) if m else -1)"; }
X_T="04:3,6"; X_G="dg_t${X_GPU}"; X_TD=$X_D/test$X_GPU
gen ${X_G}_offa "$X_T" "$X_U SHOTTREE_ROUTE_GAMMA=3" || exit 1
gen ${X_G}_offb "$X_T" "$X_U SHOTTREE_ROUTE_GAMMA=3" || exit 1
gen ${X_G}_on   "$X_T" "$X_U SHOTTREE_ROUTE_GAMMA=3 SHOTTREE_ATTN_DUMP=$X_TD/attn SHOTTREE_X0_DUMP=$X_TD/x0 SHOTTREE_ATTN_FULL=4,12:20,30" || exit 1
read X_NN X_NOISE <<< "$(meandiff ${X_G}_offb ${X_G}_offa)"; read X_N1 X_M1 <<< "$(meandiff ${X_G}_on ${X_G}_offa)"; X_M2=unavailable
if [[ -d "$X_OUT/rt_uni" ]]; then
  read X_N2 X_M2 <<< "$(meandiff ${X_G}_offa rt_uni)"
fi
read X_NA X_NF X_NB X_NST <<< "$($X_PY -c "
import torch,glob; f=glob.glob('$X_TD/attn/*.pt'); b=[torch.load(x) for x in f]
print(len(f), sum('full' in x for x in b), len(b[0]['blocks']), max(x['meta']['step'] for x in b)+1)" 2>/dev/null)"
say "gate: run-to-run noise (off vs off) $X_NOISE | dumps on vs off $X_M1 | off vs rt_uni $X_M2 (card, logged only) | attn files $X_NA (need $((2*X_NST*2))) full-map files $X_NF | blocks $X_NB steps $X_NST"
$X_PY -c "import sys; n,m,f,na,nst=float('$X_NOISE'),float('$X_M1'),int('${X_NF:-0}'),int('${X_NA:-0}'),int('${X_NST:-0}'); sys.exit(0 if (m<=max(4,n+2) and f>0 and nst>0 and na==2*nst*2) else 1)" \
  || { say "GATE FAILED: no capture runs launched"; exit 1; }
X_FB="$((X_NB/8)),$((3*X_NB/8)),$((5*X_NB/8)),$((7*X_NB/8)):$((X_NST/10)),$((3*X_NST/10)),$((5*X_NST/10)),$((7*X_NST/10)),$((9*X_NST/10))"
say "gate passed; full maps at $X_FB"
X_RUNS=${X_RUNS:-"dg_plain dg_ig4 dg_uni"}
for X_R in $X_RUNS; do case $X_R in
  dg_uni)   X_C="$X_U SHOTTREE_ROUTE_GAMMA=3";;
  dg_ig4)   X_C="$X_U SHOTTREE_ROUTE_GAMMA=1 SHOTTREE_IG_ALL=4.0";;
  dg_plain) X_C="$X_U SHOTTREE_ROUTE_GAMMA=1";; esac
  gen $X_R "$ALL" "$X_C SHOTTREE_ATTN_DUMP=$X_D/$X_R/attn SHOTTREE_X0_DUMP=$X_D/$X_R/x0 SHOTTREE_ATTN_FULL=$X_FB" || continue
  ( cd $X_VB && CUDA_VISIBLE_DEVICES=$X_GPU flock $X_P/checks/night/.score.lock $X_PY bench_run.py --method omnigen2 --mode parallel \
      --language en --timestamp $X_R --split full --metrics cids > $X_P/checks/$X_R.score.log 2>&1 ) && say "scored $X_R" || say "FAIL score $X_R"
  flock $X_P/checks/night/.fix.lock bash "$X_RELEASE/scripts/fix_benchmark_names.sh" >> $X_P/checks/night/fix.log 2>&1
done
say "DIAG DONE: $X_RUNS"
