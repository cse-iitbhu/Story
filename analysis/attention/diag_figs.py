"""Figures for the analysis section, from diag_out. A: reference share over steps + Eq.4; B: x0 margin per branch; C: block x step ratio."""
import os as _release_os
from pathlib import Path as _ReleasePath
_RELEASE_ROOT = _ReleasePath(__file__).resolve().parents[2]
_PROJECT = _release_os.environ.get("X_P", str(_RELEASE_ROOT))

import os, pandas as pd, numpy as np, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
D = f"{_PROJECT}/checks/diag_out"; O = f"{_PROJECT}/checks/figs"; os.makedirs(O, exist_ok=True)
SUF = {"dg_plain": "_dg_plain", "dg_ig4": "_dg_ig4", "dg_uni": ""}; RUNS = ["dg_plain", "dg_ig4", "dg_uni"]; R0 = 15; rng = np.random.default_rng(0)
C = {"dg_uni": "#2a78d6", "dg_ig4": "#eb6834", "dg_plain": "#1baf7a"}; LS = {"dg_uni": "-", "dg_ig4": "--", "dg_plain": "-."}
NAME = {"dg_uni": "Drishti (ours)", "dg_ig4": "Image guidance $s_I{=}4$", "dg_plain": "Default $s_I{=}2$"}
INK, INK2, MUTED, GRID, AXIS = "#0b0b0b", "#52514e", "#898781", "#e1e0d9", "#c3c2b7"
plt.rcParams.update({"font.size": 8, "axes.edgecolor": AXIS, "axes.labelcolor": INK2, "xtick.color": MUTED, "ytick.color": MUTED,
    "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.5,
    "lines.linewidth": 1.5, "legend.frameon": False, "pdf.fonttype": 42, "savefig.bbox": "tight", "savefig.dpi": 300})
def save(f, n): f.savefig(f"{O}/{n}.pdf"); f.savefig(f"{O}/{n}.png"); plt.close(f); print("wrote", n)
def boot(m, n=1000):                                     # m: shots x steps -> 95% band of the mean over shots
    b = np.nanmean(m[rng.integers(0, len(m), (n, len(m)))], axis=1); return np.nanpercentile(b, 2.5, 0), np.nanpercentile(b, 97.5, 0)
def gain_line(ax, y):
    ax.axvline(R0, color=MUTED, lw=0.8, ls=(0, (3, 2))); ax.text(R0 + 0.6, y, "gain on ($r_0{=}0.3$)", color=INK2, fontsize=7, va="top")

# ---- Fig A: reference share at face tokens over steps, with per-row Eq. 4 prediction
A = pd.concat([pd.read_csv(f"{D}/attn_rows{s}.csv.gz") for s in SUF.values()], ignore_index=True); A = A[A["pass"] == "c"]
A["refsum"] = A[[f"m{i}" for i in range(6)]].astype(float).sum(1); K = ["sid", "shot", "char", "step", "block"]
f, ax = plt.subplots(figsize=(3.4, 2.4))
for r in RUNS:
    s = A[A.run == r].groupby(["sid", "shot", "step"]).refsum.mean().unstack("step"); lo, hi = boot(s.values)
    ax.fill_between(s.columns, lo, hi, color=C[r], alpha=0.15, lw=0); ax.plot(s.columns, s.mean(), color=C[r], ls=LS[r], label=NAME[r])
E = pd.concat([A[A.run == "dg_plain"].set_index(K).refsum.rename("rho"), A[A.run == "dg_uni"].set_index(K).refsum.rename("obs")], axis=1, join="inner").reset_index()
E = E[E.step >= R0]; E["pred"] = 3 * E.rho / (1 + 2 * E.rho)
p = E.groupby(["sid", "shot", "step"]).pred.mean().groupby("step").mean()
ax.plot(p.index, p.values, color=INK, ls=(0, (1, 1.2)), lw=1.1, label="Eq. (5) from default, $\\gamma{=}3$")
gain_line(ax, ax.get_ylim()[1]); ax.set_xlabel("Denoising step"); ax.set_ylabel("Reference share at face tokens"); ax.set_xlim(0, 49)
ax.legend(loc="lower left", fontsize=7, handlelength=2.6); save(f, "fig_refshare")
print("  Eq.4 mean steps>=15:", round(p.mean(), 4), "| ours measured:", round(A[(A.run == "dg_uni") & (A.step >= R0)].groupby(["sid", "shot", "step"]).refsum.mean().groupby("step").mean().mean(), 4))

# ---- Fig C: block x step ratio ours / plain
S = pd.read_csv(f"{D}/sum_refshare.csv"); pv = {r: S[S.run == r].pivot(index="block", columns="step", values="refsum") for r in RUNS}
ratio = pv["dg_uni"] / pv["dg_plain"]
ramp = ["#cde2fb", "#9ec5f4", "#6da7ec", "#3987e5", "#256abf", "#184f95", "#0d366b"]
cm = LinearSegmentedColormap.from_list("blue", ramp); cm.set_under(ramp[0])
f, ax = plt.subplots(figsize=(3.4, 2.4)); ax.grid(False)
im = ax.imshow(ratio.values, origin="lower", aspect="auto", cmap=cm, vmin=1.0, vmax=float(np.nanpercentile(ratio.values, 98)),
               extent=[-0.5, ratio.shape[1] - 0.5, -0.5, ratio.shape[0] - 0.5], interpolation="nearest")
ax.axvline(R0 - 0.5, color=INK, lw=0.8, ls=(0, (3, 2)))
cb = f.colorbar(im, ax=ax, extend="min", pad=0.02); cb.set_label("Reference share, Drishti / Default", color=INK2); cb.outline.set_visible(False)
ax.set_xlabel("Denoising step"); ax.set_ylabel("Transformer block"); save(f, "fig_ratio_heatmap")
print("  ratio steps<15 median:", round(np.nanmedian(ratio.values[:, :R0]), 3), "| steps>=15 median:", round(np.nanmedian(ratio.values[:, R0:]), 3))

# ---- Fig B: x0 who-is-who margin per guidance branch, one panel per run, one figure per face model
X = pd.read_csv(f"{D}/sum_x0.csv")
BR = [("guided", "guided output", "#2a78d6", "-"), ("cond", "text + references", "#eb6834", "--"),
      ("ref", "references only", "#1baf7a", "-."), ("uncond", "unconditional", "#eda100", ":")]
for mdl in ["arcface", "adaface", "facenet"]:
    f, axs = plt.subplots(1, 3, figsize=(7.0, 2.3), sharey=True)
    for ax, r in zip(axs, RUNS):
        d = X[(X.run == r) & (X.model == mdl)]
        for b, lab, col, ls in BR:
            q = d[d.branch == b].sort_values("step"); ax.plot(q.step, q.margin, color=col, ls=ls, marker="o", ms=3, label=lab)
        ax.axhline(0, color=AXIS, lw=0.8); ax.set_title(NAME[r], fontsize=8, color=INK); ax.set_xlabel("Denoising step"); ax.set_xlim(0, 50)
        if r == "dg_uni": gain_line(ax, ax.get_ylim()[1])
    axs[0].set_ylabel("x\u0302\u2080 identity margin (" + {"arcface":"ArcFace","adaface":"AdaFace","facenet":"FaceNet"}[mdl] + ")"); h, l = axs[-1].get_legend_handles_labels(); f.legend(h, l, loc="lower center", ncol=4, fontsize=7, handlelength=2.6, bbox_to_anchor=(0.5, -0.12))
    save(f, f"fig_x0_branches_{mdl}")
