"""Summary of presence_<tag>.csv: missing rates per run, paired difference vs the first run (bootstrap over shots)."""
import sys, pandas as pd, numpy as np
R = pd.read_csv(sys.argv[1]); runs = list(dict.fromkeys(R.run)); rng = np.random.default_rng(0)
print("rows per run:", R.run.value_counts().to_dict())
for lab, df, col in [("all characters, crop missing", R, "crop"), ("realistic humans, crop missing", R[R.human], "crop"), ("realistic humans, face missing (no crop or no face)", R[R.human], "face")]:
    df = df.assign(v=df[col].astype(float)); print(f"\n== {lab}: {len(df) // len(runs)} required (shot, character) pairs")
    s = df.groupby(["run", "sid", "shot"]).v.mean().unstack("run")
    for r in runs:
        line = f"  {r:16s} missing {100 * (1 - df[df.run == r].v.mean()):5.1f}%"
        if r != runs[0]:
            d = (s[r] - s[runs[0]]).dropna().values; b = [rng.choice(d, len(d)).mean() for _ in range(2000)]
            line += f" | present vs {runs[0]}: {100 * d.mean():+.1f} [{100 * np.percentile(b, 2.5):+.1f}, {100 * np.percentile(b, 97.5):+.1f}] pts"
        print(line)
