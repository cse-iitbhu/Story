#!/bin/bash
# Rename/verify bench_results folders by what they scored: outputs_timestamp (metadata.json) + split (scored stories).
# dev split (02-06 only) -> <ts> ; anything else -> lite_<ts>. Never overwrites an existing folder.
cd "${VISTORYBENCH_ROOT:?Set VISTORYBENCH_ROOT}/data/bench_results/omnigen2" || exit 1
shopt -s nullglob
for f in */en/*/metadata.json; do
  d=$(dirname $f); mode=$(echo $d | cut -d/ -f1); cur=$(basename $d)
  want=$("${X_PYVB:-python3}" - "$f" "$d" <<'PY'
import json, sys, os
ts = json.load(open(sys.argv[1]))["run"].get("outputs_timestamp", "")
sr = os.path.join(sys.argv[2], "metrics", "cids", "story_results.json")
ids = set(json.load(open(sr))) if os.path.isfile(sr) else set()
dev = {"02", "03", "04", "05", "06"}
print("" if not ts else (ts if ids and ids <= dev else "lite_" + ts))
PY
)
  [ -z "$want" ] && continue
  if [ "$cur" != "$want" ]; then
    if [[ $cur =~ ^[0-9]{8}_[0-9]{6}$ ]]; then
      if [ -e $mode/en/$want ]; then echo "EXISTS $mode/$want - left $cur untouched (decide by hand)"
      else mv $d $mode/en/$want; echo "renamed $mode/$cur -> $want"; fi
    else echo "note: $mode/$cur scored '$want'"; fi
  fi
done
echo "check done"
