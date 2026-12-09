"""Representation-level analysis input for the dc captures: per face, block, step: attention mass and norms of per-source attention-output
contributions (characters, text, image tokens, total); final-image who-is-who per face. Reuses diag_analyze.py's helpers (exec'd, unchanged).
Writes diag_out/contrib_rows_dc.csv.gz, diag_out/final_rows_dc.csv.gz."""
import os as _release_os
from pathlib import Path as _ReleasePath
_RELEASE_ROOT = _ReleasePath(__file__).resolve().parents[2]
_PROJECT = _release_os.environ.get("X_P", str(_RELEASE_ROOT))

import sys
P = f"{_PROJECT}"; _runs = sys.argv[1:] or ["dc_plain", "dc_ig4", "dc_uni"]
src = open(_RELEASE_ROOT / "analysis/attention/diag_analyze.py").read(); sys.argv = [sys.argv[0]] + _runs
exec(compile(src[:src.index("FA, MAP = {}, {}")], "diag_setup", "exec"))
RUNS = _runs
fc_ = gzip.open(f"{OUT}/contrib_rows_dc.csv.gz", "wt", newline=""); WC = csv.writer(fc_)
WC.writerow(["run", "sid", "shot", "char", "k", "nfaces", "nref", "step", "block", "kind"] + [f"v{i}" for i in range(6)] + ["text", "img", "total"])
ff = gzip.open(f"{OUT}/final_rows_dc.csv.gz", "wt", newline=""); WF = csv.writer(ff); WF.writerow(["run", "sid", "shot", "char", "nfaces", "model", "own", "other", "margin"])
for run in RUNS:
    A = glob.glob(f"{P}/diag/{run}/attn/*.pt")
    for sid in sorted({os.path.basename(f).split("_")[0] for f in A}):
        R = refs(sid)
        if len(R) < 2: print(f"{run} {sid}: fewer than 2 realistic characters, skipped"); continue
        F = faces(run, sid, R)
        shots = sorted(os.path.basename(f)[5:7] for f in glob.glob(f"{OG}/{run}/{sid}/shot_*.png"))
        af = sorted([f for f in A if os.path.basename(f).startswith(sid + "_")], key=lambda f: int(os.path.basename(f).split("_")[1]))
        assert len(af) == 100 * len(shots), (run, sid, len(af), shots)
        raw = ds.load_story(sid, "en")["shots"]
        keys = {f"{int(s.get('index', i + 1)):02d}": [x.strip() for x in (s.get("character_key") or [])] for i, s in enumerate(raw)}
        for i, sh in enumerate(shots):
            chunk = af[100 * i:100 * (i + 1)]; B = [torch.load(f) for f in chunk]
            assert sorted((b["meta"]["step"], os.path.basename(f)[-4]) for b, f in zip(B, chunk)) == sorted((s, p) for s in range(50) for p in "cr"), (run, sid, sh, "steps")
            nm = [n.strip() for n in (B[0]["meta"]["names"] or [])]
            assert nm and all(n in keys[sh] for n in nm), (run, sid, sh, "names", nm, keys[sh])
            fs = F.get(sh, {}); T, rl, n_out, nref = B[0]["meta"]["layout"]
            for b, f in zip(B, chunk):
                if "contrib" not in b: continue
                for c, fc in fs.items():
                    if c not in nm[:nref]: continue
                    tk = tokens(fc, n_out); k = nm.index(c)
                    for blk, M in b["contrib"].items():
                        for kind, X in (("contrib", M), ("mass", b["blocks"][blk])):
                            v = X.float()[:, tk].mean(1).tolist(); ch = v[:nref] + [""] * (6 - nref)
                            tail = v[nref:nref + 3] if kind == "contrib" else v[nref:nref + 2] + [""]
                            WC.writerow([run, sid, sh, c, k, len(fs), nref, b["meta"]["step"], blk, kind] + [round(x, 5) if x != "" else "" for x in ch] + [round(x, 5) if x != "" else "" for x in tail])
            im = Image.open(f"{OG}/{run}/{sid}/shot_{sh}.png").convert("RGB")
            for c, fc in fs.items():
                e = emb_crop(im, fc["crop"])
                if e is None: continue
                for mm in MODELS:
                    own = float(e[mm] @ R[c][mm]); oth = max(float(e[mm] @ R[o][mm]) for o in R if o != c)
                    WF.writerow([run, sid, sh, c, len(fs), mm, round(own, 5), round(oth, 5), round(own - oth, 5)])
            print(f"{run} {sid} shot {sh}: {len(fs)} faces, names ok", flush=True)
fc_.close(); ff.close(); print("DONE")
