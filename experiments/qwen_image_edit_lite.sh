#!/usr/bin/env bash
# ViStoryBench-Lite Qwen-Image-Edit pair.
set -euo pipefail

release="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
project="${X_P:-$release}"
benchmark="$project/vistorybench"
output="$benchmark/data/outputs/qwenedit/parallel/en"
logs="$project/checks"
gpu="${X_GPU:-2}"
generate_python="${X_PYQ:-python3}"
score_python="${X_PYVB:-python3}"

conditions=("$@")
if ((${#conditions[@]} == 0)); then
    conditions=(qie_base qie_uni)
fi
for condition in "${conditions[@]}"; do
    case "$condition" in
        qie_base|qie_uni) ;;
        *) printf 'Unknown Qwen condition: %s\n' "$condition" >&2; exit 2 ;;
    esac
    if [[ -e "$output/$condition" ]]; then
        printf 'Output already exists: %s\n' "$output/$condition" >&2
        exit 1
    fi
done

mkdir -p "$logs/night"
for variable in $(compgen -e | grep '^SHOTTREE_' || true); do
    unset "$variable"
done

for condition in "${conditions[@]}"; do
    gain=1
    if [[ "$condition" == qie_uni ]]; then
        gain=3
    fi
    (
        cd "$release/shottree"
        env CUDA_VISIBLE_DEVICES="$gpu" \
            SHOTTREE_SEED_PER_SHOT=1 SHOTTREE_OFFLOAD=1 \
            SHOTTREE_ROUTE=dial SHOTTREE_ROUTE_UNIFORM=1 \
            SHOTTREE_ROUTE_R0=0.3 SHOTTREE_ROUTE_GAMMA="$gain" \
            "$generate_python" scripts/generate.py \
            --vistorybench_root "$benchmark" --backbone qwenedit \
            --mode parallel --split lite --timestamp "$condition"
    ) > "$logs/$condition.gen.log" 2>&1
    (
        cd "$benchmark"
        CUDA_VISIBLE_DEVICES="$gpu" flock "$logs/night/.score.lock" \
            "$score_python" bench_run.py --method qwenedit --mode parallel \
            --language en --timestamp "$condition" --split lite \
            --metrics cids csd aesthetic diversity
    ) > "$logs/$condition.score.log" 2>&1
    printf 'Generated and scored %s\n' "$condition"
done
