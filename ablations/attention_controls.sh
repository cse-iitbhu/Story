#!/usr/bin/env bash
# OmniGen2 attention controls on the 36 development shots.
set -euo pipefail

release="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
export X_P="${X_P:-$release}"
export X_PYVB="${X_PYVB:-python3}"
X_VB="$X_P/vistorybench"
python="${X_PYST:-python3}"
gpu="${X_GPU:-3}"
logs="$X_P/checks/night"
outputs="$X_VB/data/outputs/omnigen2/parallel/en"
profiles="$X_P/checks/profiles_dev"
stories=02,03,04,05,06

mkdir -p "$logs"
for variable in $(compgen -e | grep '^SHOTTREE_' || true); do
    unset "$variable"
done
source "$release/scripts/experiment_env.sh"

conditions=("$@")
if ((${#conditions[@]} == 0)); then
    conditions=(rt_hard3 rt_otsu3 rt_ks03 rt_ks05 rt_prof)
fi

generate() {
    local tag="$1" shots="$2"
    shift 2
    if [[ -e "$outputs/$tag" ]]; then
        printf 'Output already exists: %s\n' "$outputs/$tag" >&2
        return 1
    fi
    (
        cd "$release/shottree"
        env CUDA_VISIBLE_DEVICES="$gpu" SHOTTREE_ONLY="$shots" \
            SHOTTREE_ROUTE=dial SHOTTREE_ROUTE_GBLOCKS=18 "$@" \
            "$python" scripts/generate.py --vistorybench_root "$X_VB" \
            --backbone omnigen2 --story_ids "$stories" --mode parallel \
            --timestamp "$tag"
    ) > "$logs/$tag.gen.log" 2>&1
}

capture_profiles() {
    local solo count
    if [[ -e "$profiles" ]]; then
        printf 'Profile directory already exists: %s\n' "$profiles" >&2
        return 1
    fi
    solo=$("$python" - "$X_VB" "$ALL" "$stories" <<'PY'
import json
from pathlib import Path
import sys

benchmark, evaluated, stories = sys.argv[1:]
used = {
    story: {int(shot) for shot in ids.split(",")}
    for story, ids in (entry.split(":") for entry in evaluated.split(";"))
}
selected = []
for story in stories.split(","):
    path = Path(benchmark) / "data/dataset/ViStory" / story / "story.json"
    data = json.loads(path.read_text(encoding="utf-8-sig"))
    seen, shots = set(), []
    for index, shot in enumerate(data.get("Shots", data.get("shots")), 1):
        characters = shot.get("Characters Appearing", shot.get("characters")) or []
        if isinstance(characters, dict):
            characters = characters.get("en") or []
        if len(characters) == 1 and index not in used[story] and characters[0] not in seen:
            seen.add(characters[0])
            shots.append(str(index))
    if shots:
        selected.append(f"{story}:" + ",".join(shots))
print(";".join(selected))
PY
)
    [[ -n "$solo" ]] || { printf 'No solo shots found.\n' >&2; return 1; }
    generate rehearse "$solo" SHOTTREE_ROUTE_KEYSEL=1 "SHOTTREE_PROFILE_SAVE=$profiles"
    [[ -d "$profiles" ]] || { printf 'Profile capture produced no directory.\n' >&2; return 1; }
    count=$(find "$profiles" -type f -name '*.pt' | wc -l)
    if ((count < 5)); then
        printf 'Profile capture produced only %s files.\n' "$count" >&2
        return 1
    fi
}

for condition in "${conditions[@]}"; do
    case "$condition" in
        rt_hard3) control=(SHOTTREE_ROUTE_HARD=1) ;;
        rt_otsu3) control=(SHOTTREE_ROUTE_HARD=otsu) ;;
        rt_ks03|rt_ks05)
            control=(SHOTTREE_ROUTE_HARD=otsu SHOTTREE_ROUTE_KEYSEL=1
                     "SHOTTREE_ROUTE_KEEP=0.${condition: -1}")
            ;;
        rt_prof)
            capture_profiles
            control=("SHOTTREE_PROFILE_USE=$profiles")
            ;;
        *) printf 'Unknown attention control: %s\n' "$condition" >&2; exit 2 ;;
    esac
    generate "$condition" "$ALL" \
        SHOTTREE_ROUTE_GAMMA=3 SHOTTREE_ROUTE_KAPPA=1 SHOTTREE_ROUTE_R0=0.3 \
        "${control[@]}"
    (
        cd "$X_VB"
        CUDA_VISIBLE_DEVICES="$gpu" flock "$logs/.score.lock" \
            "$X_PYVB" bench_run.py --method omnigen2 --mode parallel \
            --language en --timestamp "$condition" --split full \
            --metrics cids csd aesthetic diversity
    ) > "$logs/$condition.score.log" 2>&1
    flock "$logs/.fix.lock" bash "$release/scripts/fix_benchmark_names.sh"
    printf 'Generated and scored %s\n' "$condition"
done
