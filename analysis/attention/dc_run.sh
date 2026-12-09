#!/bin/bash
X_RELEASE="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)"
export X_RELEASE X_P="${X_P:-$X_RELEASE}"
export X_PYST="${X_PYST:-python3}" X_PYVB="${X_PYVB:-python3}"
export X_PYB="${X_PYB:-python3}" X_PYQ="${X_PYQ:-python3}"
mkdir -p "$X_P/checks/night" "$X_P/checks/pa" "$X_P/checks/mht" || exit 1
# Contribution capture on the 36 dev shots: attention mass + norms of per-source attention-output contributions. 1-shot check first.
X_P=${X_P:-$X_RELEASE}; X_VB=$X_P/vistorybench; X_OUT=$X_VB/data/outputs/omnigen2/parallel/en; X_D=$X_P/diag
X_LOG=$X_P/checks/dc_run.log; X_GPU=${X_GPU:-2}; X_PY="$X_PYVB"
say(){ echo "$(date +%H:%M) [GPU$X_GPU] $*" | tee -a $X_LOG; }
for X_V in $(compgen -e | grep '^SHOTTREE_'); do unset $X_V; done
source "$X_RELEASE/scripts/experiment_env.sh"
for X_V in $(compgen -e | grep '^SHOTTREE_' | grep -v -x -e SHOTTREE_SEED_PER_SHOT -e SHOTTREE_ROUTE_NORM -e SHOTTREE_ROUTE_MARGIN); do unset $X_V; done
X_EXACT="SHOTTREE_EXACT=1 SHOTTREE_DRG_CTX=1.0 SHOTTREE_OFFLOAD=0"; X_U="SHOTTREE_ROUTE=dial SHOTTREE_ROUTE_UNIFORM=1 SHOTTREE_ROUTE_R0=0.3"
X_CB="4,8,12,16,20,24,28,31:0,2,5,10,15,20,25,30,40,49"
gen(){ X_TS=$1; X_ONLY=$2; X_CFG=$3
  [ -e $X_OUT/$X_TS ] && { say "REFUSE: $X_TS exists"; return 1; }
  say "gen $X_TS cfg=[$X_CFG]"
  ( cd "$X_RELEASE/shottree" && env CUDA_VISIBLE_DEVICES=$X_GPU SHOTTREE_ONLY="$X_ONLY" $X_EXACT $X_CFG "$X_PYST" scripts/generate.py \
      --vistorybench_root $X_VB --backbone omnigen2 --mode parallel --story_ids 02,03,04,05,06 --timestamp $X_TS > $X_P/checks/$X_TS.gen.log 2>&1 ) || { say "FAIL gen $X_TS"; return 1; }
  say "generated $X_TS: $(find $X_OUT/$X_TS -name 'shot_*.png' | wc -l) png"; }
gen dc_t "04:3" "$X_U SHOTTREE_ROUTE_GAMMA=3 SHOTTREE_ATTN_DUMP=$X_D/dc_t/attn SHOTTREE_CONTRIB=$X_CB" || exit 1
$X_PY - <<PY || { say "CHECK FAILED: no capture runs"; exit 1; }
import glob, torch
f = sorted(glob.glob("$X_D/dc_t/attn/*_c.pt")); D = [torch.load(x) for x in f]; C = [d for d in D if "contrib" in d]
steps = sorted({d["meta"]["step"] for d in C}); blocks = sorted(C[0]["contrib"]) if C else []
ok = steps == [0,2,5,10,15,20,25,30,40,49] and blocks == [4,8,12,16,20,24,28,31]
bad = 0
for d in C:
    for b, t in d["contrib"].items():
        t = t.float(); n = t.shape[0] - 3
        bad += int((~torch.isfinite(t)).any() or (t < 0).any() or (t[-1] > t[:-1].sum(0) * 1.01 + 1e-3).any())
print(f"files {len(f)} with contrib {len(C)} steps {steps} blocks {blocks} violations {bad}")
raise SystemExit(0 if ok and bad == 0 else 1)
PY
say "check passed"
for X_R in dc_uni dc_plain dc_ig4; do case $X_R in
  dc_uni)   X_C="$X_U SHOTTREE_ROUTE_GAMMA=3";;
  dc_ig4)   X_C="$X_U SHOTTREE_ROUTE_GAMMA=1 SHOTTREE_IG_ALL=4.0";;
  dc_plain) X_C="$X_U SHOTTREE_ROUTE_GAMMA=1";; esac
  gen $X_R "$ALL" "$X_C SHOTTREE_ATTN_DUMP=$X_D/$X_R/attn SHOTTREE_CONTRIB=$X_CB" || continue
  (
    cd "$X_VB" && CUDA_VISIBLE_DEVICES="$X_GPU" flock "$X_P/checks/night/.score.lock" \
      "$X_PY" bench_run.py --method omnigen2 --mode parallel --language en \
      --timestamp "$X_R" --split full --metrics cids
  ) > "$X_P/checks/$X_R.score.log" 2>&1 || { say "FAIL score $X_R"; exit 1; }
  flock "$X_P/checks/night/.fix.lock" bash "$X_RELEASE/scripts/fix_benchmark_names.sh" \
    >> "$X_P/checks/night/fix.log" 2>&1 || exit 1
done
say "DC DONE"
