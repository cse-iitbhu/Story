"""Official ViStoryBench prompt-alignment logic (prompt_align_evaluator.py) on a story subset, local judge."""
import os as _release_os
from pathlib import Path as _ReleasePath
_RELEASE_ROOT = _ReleasePath(__file__).resolve().parents[2]
_PROJECT = _release_os.environ.get("X_P", str(_RELEASE_ROOT))

import glob, json, os, re, sys
from concurrent.futures import ThreadPoolExecutor
import numpy as np
VB = f"{_PROJECT}/vistorybench"; os.chdir(VB); sys.path.insert(0, VB)
from vistorybench.dataset_loader.dataset_load import StoryDataset
from vistorybench.bench.prompt_align.gptv_utils import gptv_query, load_img_content
P = "vistorybench/bench/prompt_align/user_prompts/"
TXT = {"scene": open(P + "user_prompt_environment_text_align.txt").read(),
       "character_action": open(P + "user_prompt_character_text_align.txt").read(),
       "camera": open(P + "user_prompt_camera_text_align.txt").read()}
URL, MODEL = "http://localhost:8000/v1", "qwen-vl"

def score(dim, prompt, img):                       # = _eval_single_dimension
    t = [{"role": "user", "content": [{"type": "text", "text": TXT[dim]}, {"type": "text", "text": prompt}, load_img_content(img, "path")]}]
    temp, tries = 0.0, 10
    while tries > 0:
        try:
            r = gptv_query(t, top_p=0.2, temp=temp, model_type=MODEL, api_key="x", base_url=URL)
            m = re.findall(r"(score|Score):\s*[a-zA-Z]*\s*(\d+)", r)
            if m: return int(m[0][1])
        except Exception as e:
            print("err", e, flush=True)
        temp += 0.1; tries -= 1
    return 0

stories, runs = sys.argv[1].split(","), sys.argv[2].split(",")
ds = StoryDataset("data/dataset/ViStory")
jobs = []
for sid in stories:
    st = ds.load_story(sid, "en")
    for sh in st["shots"]:
        k = int(sh["index"])
        for run in runs:
            f = glob.glob(f"data/**/{os.environ.get('PA_ROOT','omnigen2/parallel/en')}/{run}/{sid}/{os.environ.get('PA_SUB','')}shot_{k:02d}.png", recursive=True)
            if not f: print("missing", run, sid, k); continue
            for dim, pr in (("scene", sh["scene"]), ("character_action", sh["script"]), ("camera", sh["camera"])):
                jobs.append((run, sid, k, len(sh.get("character_key") or []), dim, pr, f[0]))
print(len(jobs), "judge calls", flush=True)
with ThreadPoolExecutor(8) as ex:
    res = list(ex.map(lambda j: (*j[:5], score(j[4], j[5], j[6])), jobs))
out = f"{_PROJECT}/checks/pa/pa_{os.environ.get('PA_TAG', '_'.join(stories))}.json"
assert not os.path.exists(out), f"refusing to overwrite {out}: set a new PA_TAG"
os.makedirs(os.path.dirname(out), exist_ok=True)
json.dump(res, open(out, "w")); print("saved", out)
R = {}
for run, sid, k, n, dim, s in res: R.setdefault(run, {})[(sid, k, n, dim)] = s
base = runs[0]
print(f"\n{'run':12s} {'scene':>7s} {'action':>7s} {'camera':>7s} {'mean':>7s}   paired diff vs {base} (mean over shots, bootstrap 95% CI)")
for run in runs:
    m = {d: np.mean([v for (s_, k, n, dd), v in R[run].items() if dd == d]) for d in TXT}
    keys = [key for key in R[run] if key in R[base]]
    diff = np.array([R[run][key] - R[base][key] for key in keys])
    ci = np.percentile([np.random.choice(diff, len(diff)).mean() for _ in range(2000)], [2.5, 97.5]) if run != base else (0, 0)
    print(f"{run:12s} {m['scene']:7.3f} {m['character_action']:7.3f} {m['camera']:7.3f} {np.mean(list(m.values())):7.3f}   {diff.mean():+.3f} [{ci[0]:+.3f},{ci[1]:+.3f}]")
    for lab, ok in (("1 char", lambda n: n == 1), ("2 char", lambda n: n == 2), ("3+ char", lambda n: n >= 3)):
        dd = [R[run][key] - R[base][key] for key in keys if ok(key[2])]
        if dd and run != base: print(f"      {lab:8s} n={len(dd):3d}  diff {np.mean(dd):+.3f}")
