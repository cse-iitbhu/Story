"""Error taxonomy (ArcFace): swap = confused & other >= .30; weak = confused & other < .30 & own < .15; mid = rest. Plus #chars and fixes vs first run."""
import sys, pandas as pd
for f in sys.argv[1:]:
    T = pd.read_csv(f, dtype={"story": str, "shot": str})
    if "nchar" not in T: continue
    T = T[T.nchar >= 2]
    runs = [c[:-len("_arcface_own")] for c in T.columns if c.endswith("_arcface_own")]
    if not runs: continue
    print(f"\n#### {f.split('/')[-1]}: {len(T)} faces in 2+ character shots")
    def typ(r):
        o, t, c = T[f"{r}_arcface_own"], T[f"{r}_arcface_other"], T[f"{r}_arcface_margin"] < 0
        return c, c & (t >= .30), c & (t < .30) & (o < .15), c & (t < .30) & (o >= .15)
    for r in runs:
        c, sw, wk, md = typ(r)
        by = ", ".join(f"{lab}: {100 * c[m].mean():.0f}% (n={int(m.sum())})" for lab, m in [("2", T.nchar == 2), ("3", T.nchar == 3), ("4+", T.nchar >= 4)] if m.sum())
        print(f"  {r:24s} confused {100 * c.mean():5.1f}% = weak {100 * wk.mean():4.1f} + mid {100 * md.mean():4.1f} + swap {100 * sw.mean():4.1f} | confused median own {T.loc[c, f'{r}_arcface_own'].median():.2f} other {T.loc[c, f'{r}_arcface_other'].median():.2f} | #chars {by}")
    b = runs[0]; cb, swb, wkb, mdb = typ(b)
    for r in runs[1:]:
        cr = T[f"{r}_arcface_margin"] < 0
        fx = ", ".join(f"{lab} {int((m & ~cr).sum())}/{int(m.sum())}" for lab, m in [("weak", wkb), ("mid", mdb), ("swap", swb)])
        print(f"    {r} vs {b}: fixed {fx} | newly confused {int((~cb & cr).sum())}/{int((~cb).sum())}")
