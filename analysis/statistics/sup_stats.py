"""Remaining statistics for the submission (CPU only, no new runs). Reads existing files, writes nothing but sup_stats.txt.
usage: python checks/sup/sup_stats.py  > checks/sup/sup_stats.txt
  1. Who-is-who (Lite, full): paired differences with CIs resampled over faces, shots and stories (story = most conservative).
  2. Prompt adherence (F_lite, F_full): all pairs incl. ours - IG 4, mean and per aspect, same three CI levels,
     plus the one-sided 95% lower bound (5th percentile, story bootstrap) for the "no loss" statement.
  3. Benchmark summary.json of the full-split runs (OCCM etc.), found by walking the project tree.
Every number is printed next to a reproduction check against the values already in the results log."""
import os as _release_os
from pathlib import Path as _ReleasePath
_RELEASE_ROOT = _ReleasePath(__file__).resolve().parents[2]
_PROJECT = _release_os.environ.get("X_P", str(_RELEASE_ROOT))

import sys, os, json, csv, glob, numpy as np
P = os.environ.get("SUP_P", f"{_PROJECT}")
B = 5000
rng = np.random.default_rng(0)

def role(name):
    n = name.lower()
    if "plain" in n or n.endswith("g1"): return "plain"
    if "ig" in n: return "IG"
    if "uni" in n: return "ours"
    return None

def cboot(d, g):
    """mean of d with percentile CIs from a bootstrap over clusters g (weighted by cluster size)."""
    d = np.asarray(d, float); ug, inv = np.unique(np.asarray(g), return_inverse=True)
    S = np.bincount(inv, weights=d, minlength=len(ug)); C = np.bincount(inv, minlength=len(ug)).astype(float)
    idx = rng.integers(0, len(ug), size=(B, len(ug)))
    m = S[idx].sum(1) / C[idx].sum(1)
    return d.mean(), np.percentile(m, 2.5), np.percentile(m, 97.5), np.percentile(m, 5), len(ug)

def line(label, d, units, scale=1.0, fmt="{:+.3f}"):
    out = f"  {label:34s}"
    for uname, g in units:
        m, lo, hi, lo1, k = cboot(d, g)
        out += f" | {uname} ({k}) " + fmt.format(m * scale) + " [" + fmt.format(lo * scale) + ", " + fmt.format(hi * scale) + "]"
    m, lo, hi, lo1, k = cboot(d, units[-1][1])
    out += "  one-sided 95% lower (story) " + fmt.format(lo1 * scale)
    print(out)

# ---------------------------------------------------------------- 1. who-is-who
print("=" * 100 + "\n1. WHO-IS-WHO, 2+ character shots: paired differences, CIs over faces | shots | stories\n" + "=" * 100)
WIW = [("Lite", ["checks/leak/lite3_plain_ig4_uni.csv", "checks/leak/lite3.csv"]),
       ("full", ["checks/leak/full3.csv"])]
for split, cands in WIW:
    f = next((f"{P}/{c}" for c in cands if os.path.exists(f"{P}/{c}")), None)
    if f is None:
        print(f"\n[{split}] no CSV among {cands}; candidates:", sorted(glob.glob(f"{P}/checks/leak/*{split.lower()}*3*.csv")))
        continue
    rows = [r for r in csv.DictReader(open(f)) if int(r["nchar"]) >= 2]
    runs = sorted({c[:-len("_arcface_margin")] for c in rows[0] if c.endswith("_arcface_margin")})
    R = {role(n): n for n in runs if role(n)}
    print(f"\n[{split}] {f}: {len(rows)} faces, {len({r['story'] for r in rows})} stories, "
          f"{len({(r['story'], r['shot']) for r in rows})} shots; runs {runs} -> roles {R}")
    if set(R) != {"plain", "IG", "ours"}: print("  role mapping incomplete; skipped"); continue
    units = [("faces", np.arange(len(rows))), ("shots", np.array([f"{r['story']}#{r['shot']}" for r in rows])),
             ("stories", np.array([r["story"] for r in rows]))]
    col = lambda k: np.array([float(r[k]) for r in rows])
    for m in ["arcface", "adaface", "facenet"]:
        mg = {k: col(f"{v}_{m}_margin") for k, v in R.items()}
        print(f" -- {m}: margin plain / IG / ours {mg['plain'].mean():+.3f} / {mg['IG'].mean():+.3f} / {mg['ours'].mean():+.3f}; "
              f"confused {100*(mg['plain']<0).mean():.1f} / {100*(mg['IG']<0).mean():.1f} / {100*(mg['ours']<0).mean():.1f}%  (reproduction check)")
        for a, b in [("ours", "IG"), ("ours", "plain"), ("IG", "plain")]:
            line(f"margin {a} - {b}", mg[a] - mg[b], units)
            line(f"confused pts {a} - {b}", (mg[a] < 0).astype(float) - (mg[b] < 0).astype(float), units, 100, "{:+.1f}")
    v = {k: col(f"{n}_vote_confused") for k, n in R.items()}
    print(f" -- 2-of-3 vote: confused {100*v['plain'].mean():.1f} / {100*v['IG'].mean():.1f} / {100*v['ours'].mean():.1f}%")
    for a, b in [("ours", "IG"), ("ours", "plain"), ("IG", "plain")]:
        line(f"vote confused pts {a} - {b}", v[a] - v[b], units, 100, "{:+.1f}")

# ---------------------------------------------------------------- 2. prompt adherence
print("\n" + "=" * 100 + "\n2. PROMPT ADHERENCE (judge 0-4), paired per shot, CIs over shots | stories\n" + "=" * 100)

def load_pa(path):
    d = json.load(open(path)); rows = []
    def walk(x):
        if isinstance(x, list) and x:
            if all(isinstance(e, (list, tuple)) and len(e) == 6 for e in x[:20]): rows.extend(x); return
            if all(isinstance(e, dict) for e in x[:20]) and {"run", "aspect", "score"} <= set(x[0]):
                rows.extend([[e["run"], e.get("story"), e.get("shot"), e.get("cast"), e["aspect"], e["score"]] for e in x]); return
            for e in x: walk(e)
        elif isinstance(x, dict):
            for v in x.values(): walk(v)
    walk(d)
    if not rows:
        print(f"  could not find [run, story, shot, cast, aspect, score] rows in {path}; structure:")
        print("  ", type(d).__name__, list(d)[:20] if isinstance(d, dict) else len(d))
        first = d[list(d)[0]] if isinstance(d, dict) else d[0]
        print("   first element:", repr(first)[:600])
    return rows

for split, cands in [("Lite", ["checks/pa/pa_F_lite.json"]), ("full", ["checks/pa/pa_F_full.json"])]:
    f = next((f"{P}/{c}" for c in cands if os.path.exists(f"{P}/{c}")), None)
    if f is None: print(f"\n[{split}] missing {cands}; candidates:", sorted(glob.glob(f"{P}/checks/pa/pa_F*"))); continue
    rows = load_pa(f)
    if not rows: continue
    runs = sorted({r[0] for r in rows}); R = {role(n): n for n in runs if role(n)}
    aspects = sorted({r[4] for r in rows})
    print(f"\n[{split}] {f}: {len(rows)} rows; runs {runs} -> roles {R}; aspects {aspects}")
    if set(R) != {"plain", "IG", "ours"}: print("  role mapping incomplete; skipped"); continue
    S = {}
    for run, st, sh, cast, asp, sc in rows:
        if sc is None: continue
        try: sc = float(sc)
        except (TypeError, ValueError): continue
        S.setdefault((str(st), str(sh)), {}).setdefault(run, {})[asp] = sc
    keys = sorted(k for k, v in S.items() if all(R[x] in v and len(v[R[x]]) == len(aspects) for x in R))
    print(f"  {len(keys)} shots with all aspects in all three runs; {len({k[0] for k in keys})} stories")
    units = [("shots", np.arange(len(keys))), ("stories", np.array([k[0] for k in keys]))]
    for asp in ["mean"] + aspects:
        val = {x: np.array([np.mean(list(S[k][R[x]].values())) if asp == "mean" else S[k][R[x]][asp] for k in keys]) for x in R}
        print(f" -- {asp}: plain / IG / ours {val['plain'].mean():.3f} / {val['IG'].mean():.3f} / {val['ours'].mean():.3f}  (reproduction check)")
        for a, b in [("ours", "IG"), ("ours", "plain"), ("IG", "plain")]:
            line(f"{asp} {a} - {b}", val[a] - val[b], units)

# ---------------------------------------------------------------- 3. benchmark summaries of the full-split runs
print("\n" + "=" * 100 + "\n3. summary.json of full-split runs (benchmark metrics incl. OCCM)\n" + "=" * 100)
SKIP = {"checks", "envs", ".git", "data", "MultiHuman-Testbench", "node_modules", "__pycache__"}
found = 0
for root, dirs, files in os.walk(P):
    dirs[:] = [d for d in dirs if d not in SKIP and not d.isdigit() and not d.startswith("shot")]
    if root.count(os.sep) - P.count(os.sep) > 8: dirs[:] = []
    if "summary.json" not in files: continue
    name = root
    mp = os.path.join(root, "metadata.json")
    if os.path.exists(mp):
        try: name = json.load(open(mp)).get("run", {}).get("outputs_timestamp", root)
        except Exception: pass
    if "full" not in f"{root} {name}".lower(): continue
    try: s = json.load(open(os.path.join(root, "summary.json")))
    except Exception as e: print(" ", root, "unreadable", e); continue
    flat = {}
    def fl(x, p=""):
        if isinstance(x, dict):
            for k, v in x.items(): fl(v, f"{p}.{k}" if p else k)
        elif isinstance(x, (int, float)): flat[p] = x
    fl(s); found += 1
    keep = {k: v for k, v in flat.items() if any(t in k.lower() for t in ["cids", "occm", "csd", "aes", "copy", "incep", "is_", "cross", "self"])}
    print(f"\n  {name}  ({root})")
    for k, v in sorted(keep.items())[:40]: print(f"    {k}: {v:.4f}")
print(f"\n{found} full-split summary.json files found")
