#!/bin/bash
X_RELEASE="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
export X_RELEASE X_P="${X_P:-$X_RELEASE}"
export X_PYST="${X_PYST:-python3}" X_PYVB="${X_PYVB:-python3}"
export X_PYB="${X_PYB:-python3}" X_PYQ="${X_PYQ:-python3}"
mkdir -p "$X_P/checks/night" "$X_P/checks/pa" "$X_P/checks/mht" || exit 1
# OmniGen2 Lite rows (image guidance 4.0, uniform, plain), EXACT protocol, offload OFF for all rows.
# Stage 1: offload-ON copies of ig4 and plain must reproduce dev rt_ig4.0 and atlasx (uniform already matched). Stage 2 only if they do.
X_P=${X_P:-$X_RELEASE}; X_VB=$X_P/vistorybench; X_LOG=$X_P/checks/lite_final.log
X_OUT=$X_VB/data/outputs/omnigen2/parallel/en
X_S20=01,08,09,15,17,19,24,27,28,29,32,41,52,53,55,57,60,64,68,79
X_PYST=${X_PYST:-python3}; X_PYVB=${X_PYVB:-python3}
say(){ echo "$(date +%H:%M) $*" | tee -a $X_LOG; }
for X_V in $(compgen -e | grep '^SHOTTREE_'); do unset $X_V; done
source "$X_RELEASE/scripts/experiment_env.sh"
for X_V in $(compgen -e | grep '^SHOTTREE_' | grep -v -x -e SHOTTREE_SEED_PER_SHOT -e SHOTTREE_ROUTE_NORM -e SHOTTREE_ROUTE_MARGIN); do unset $X_V; done
say "base env: $(for v in $(compgen -e | grep '^SHOTTREE_'); do printf '%s=%s ' $v "${!v}"; done)"
X_IG4="SHOTTREE_IG_ALL=4.0"
X_UNI="SHOTTREE_ROUTE=dial SHOTTREE_ROUTE_UNIFORM=1 SHOTTREE_ROUTE_GAMMA=3 SHOTTREE_ROUTE_GBLOCKS=18 SHOTTREE_ROUTE_R0=0.3"
gen(){ X_GPU=$1; X_TS=$2; X_CFG=$3; shift 3
  [ -e $X_OUT/$X_TS ] && { say "REFUSE: $X_TS already exists"; return 1; }
  say "gen $X_TS on GPU$X_GPU cfg=[$X_CFG] args=[$*]"
  ( cd "$X_RELEASE/shottree" && env CUDA_VISIBLE_DEVICES=$X_GPU $X_CFG $X_PYST scripts/generate.py --vistorybench_root $X_VB \
      --backbone omnigen2 --mode parallel --timestamp $X_TS "$@" > $X_P/checks/$X_TS.gen.log 2>&1 ); }
pixdiff(){ $X_PYST - "$1" "$2" <<'PY'
import numpy as np, sys, os; from PIL import Image
a, b = sys.argv[1], sys.argv[2]
if not (os.path.exists(a) and os.path.exists(b)): print(999); sys.exit()
print(round(float(np.abs(np.asarray(Image.open(a), float) - np.asarray(Image.open(b), float)).mean()), 2))
PY
}
lt(){ python3 -c "import sys; sys.exit(0 if float('$1') < float('$2') else 1)"; }
X_EXACT="SHOTTREE_EXACT=1 SHOTTREE_DRG_CTX=1.0 SHOTTREE_OFFLOAD=0"
X_EXACT_ON="SHOTTREE_EXACT=1 SHOTTREE_DRG_CTX=1.0 SHOTTREE_OFFLOAD=1"
X_PLAIN="SHOTTREE_PLAIN=1"
say "launching Lite rows: all three with identical code and env (exact, offload off)"
lite(){ X_GPU=$1; X_TS=$2; X_CFG=$3
  gen $X_GPU $X_TS "$X_EXACT $X_CFG" --split lite || { say "FAIL gen $X_TS"; return 1; }
  X_N=$(find $X_OUT/$X_TS -name 'shot_*.png' | wc -l); say "generated $X_TS: $X_N png"
  [ "$X_N" -ge 300 ] || { say "FAIL $X_TS: only $X_N png"; return 1; }
  ( cd $X_VB && CUDA_VISIBLE_DEVICES=$X_GPU flock $X_P/checks/night/.score.lock $X_PYVB bench_run.py --method omnigen2 --mode parallel \
      --language en --timestamp $X_TS --split lite --metrics cids csd aesthetic diversity > $X_P/checks/$X_TS.score.log 2>&1 ) \
    && say "scored $X_TS" || say "FAIL score $X_TS"
  flock $X_P/checks/night/.fix.lock bash "$X_RELEASE/scripts/fix_benchmark_names.sh" >> $X_P/checks/night/fix.log 2>&1
  ( cd $X_P/checks/pa && flock $X_P/checks/.pa.lock env PA_TAG=lite_$X_TS PA_ROOT=omnigen2/parallel/en \
      $X_PYVB "$X_RELEASE/evaluation/prompt_adherence/pa_subset.py" $X_S20 $X_TS > pa_lite_$X_TS.txt 2>&1 ) && say "PA done $X_TS" || say "FAIL PA $X_TS"; }
( lite 3 lite_ig4 "$X_IG4"; lite 3 lite_plain "$X_PLAIN" ) &
lite 2 lite_uni "$X_UNI" &
wait; say "ALL LITE DONE"
