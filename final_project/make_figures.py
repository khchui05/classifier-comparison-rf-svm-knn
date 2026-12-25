"""Make the report figures and LaTeX tables from checkpoint.pkl.

Usage: python make_figures.py checkpoint.pkl
(checkpoint.pkl is the (results, cv_store) pair saved by 118proj.ipynb)
Writes figures/*.pdf and tables/*.tex next to this script.
"""
import os, sys, pickle
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap

HERE = os.path.dirname(os.path.abspath(__file__))
os.makedirs(os.path.join(HERE, "figures"), exist_ok=True)
os.makedirs(os.path.join(HERE, "tables"), exist_ok=True)

results, cv_store = pickle.load(open(sys.argv[1], "rb"))
df = pd.DataFrame(results)

M = ["RF", "SVM", "KNN", "LR", "BST"]
D = ["bank", "wine", "student", "adult"]
DNAME = {"bank": "Bank Marketing", "wine": "Wine Quality", "student": "Student Performance", "adult": "Adult"}
FR = [0.2, 0.5, 0.8]
P = ["20/80", "50/50", "80/20"]
pl = lambda f: f"{round(f * 100)}/{round((1 - f) * 100)}"
df["p"] = df.train_frac.map(pl)

COL = dict(zip(M, ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac"]))
MRK = dict(zip(M, ["o", "s", "^", "D", "v"]))
GRAY = "#8a8a8a"
SEQ = LinearSegmentedColormap.from_list("blue", ["#f4f8fd", "#9dc8f7", "#338ced", "#1757ac"])

plt.rcParams.update({
    "font.size": 8, "axes.titlesize": 8.5, "axes.labelsize": 8, "xtick.labelsize": 7.5,
    "ytick.labelsize": 7.5, "legend.fontsize": 7, "font.family": "serif",
    "font.serif": ["Times New Roman", "Nimbus Roman", "DejaVu Serif"],
    "axes.edgecolor": "#bbbbbb", "axes.linewidth": 0.8, "pdf.fonttype": 42,
})


def style(ax, grid="y"):
    if grid:
        ax.grid(axis=grid, color="#e6e6e6", linewidth=0.6)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)


def save(fig, name):
    fig.savefig(os.path.join(HERE, "figures", name + ".pdf"), bbox_inches="tight")
    fig.savefig(os.path.join(HERE, "figures", name + ".png"), dpi=200, bbox_inches="tight")
    plt.close(fig)


idx = pd.MultiIndex.from_product([D, P], names=["dataset", "p"])
acc = df.groupby(["dataset", "p", "model"]).test_acc.mean().unstack()[M].reindex(idx)
acc_sd = df.groupby(["dataset", "p", "model"]).test_acc.std().unstack()[M].reindex(idx)
auc = df.groupby(["dataset", "p", "model"]).test_auc.mean().unstack()[M].reindex(idx)
auc_sd = df.groupby(["dataset", "p", "model"]).test_auc.std().unstack()[M].reindex(idx)
base = df.groupby(["dataset", "p"]).baseline_acc.mean().reindex(idx)
rk_acc = acc.rank(axis=1, ascending=False, method="min")
rk_auc = auc.rank(axis=1, ascending=False, method="min")

# ---------------------------------------------------------------- Fig 1: rank heatmaps
fig, axes = plt.subplots(1, 2, figsize=(6.6, 3.6), sharey=True)
for ax, rk, val, title in [(axes[0], rk_acc, acc, "Rank by test accuracy"),
                           (axes[1], rk_auc, auc, "Rank by test ROC AUC")]:
    im = ax.imshow(rk.values, cmap=SEQ.reversed(), vmin=1, vmax=5, aspect="auto")
    for i in range(rk.shape[0]):
        for j in range(rk.shape[1]):
            r = rk.values[i, j]
            ax.text(j, i, f"{val.values[i, j]:.3f}", ha="center", va="center", fontsize=6.8,
                    color="white" if r <= 2 else "#222222", fontweight="bold" if r == 1 else "normal")
    ax.set_xticks(range(len(M)), M)
    ax.set_yticks(range(len(idx)), [f"{d} {p}" for d, p in idx])
    for k in (3, 6, 9):
        ax.axhline(k - 0.5, color="white", linewidth=2.5)
    ax.tick_params(length=0)
    for s in ax.spines.values():
        s.set_visible(False)
    ax.set_title(title, loc="left", fontweight="bold")
cb = fig.colorbar(im, ax=axes, fraction=0.03, pad=0.02, ticks=[1, 2, 3, 4, 5])
cb.set_label("rank (1 = best)")
cb.outline.set_visible(False)
save(fig, "fig_rank_heatmap")

# ---------------------------------------------------------------- Fig 2: comparison (a)
fig, axes = plt.subplots(2, 2, figsize=(6.6, 4.6))
off = np.linspace(-0.28, 0.28, len(M))
for ax, d in zip(axes.flat, D):
    for o, m in zip(off, M):
        ax.errorbar(np.arange(3) + o, acc.loc[d, m], yerr=acc_sd.loc[d, m], fmt=MRK[m], color=COL[m],
                    ms=5, capsize=2, elinewidth=1, label=m)
    ax.hlines(base.loc[d].values, np.arange(3) - 0.38, np.arange(3) + 0.38, colors=GRAY,
              linestyles="--", linewidth=1, label="majority baseline")
    ax.set_xticks(range(3), P)
    ax.set_xlabel("train/test split")
    ax.set_title(DNAME[d], loc="left", fontweight="bold")
    ax.set_ylabel("test accuracy")
    style(ax)
h, l = axes[0, 0].get_legend_handles_labels()
fig.legend(h, l, loc="lower center", ncol=6, frameon=False, bbox_to_anchor=(0.5, -0.02))
fig.tight_layout(rect=(0, 0.04, 1, 1))
save(fig, "fig_comparison_a")

# ---------------------------------------------------------------- Fig 3: comparison (b) learning curves
for metric, val, sd, name, ylab in [("acc", acc, acc_sd, "fig_learning_curves", "test accuracy"),
                                    ("auc", auc, auc_sd, "fig_learning_curves_auc", "test ROC AUC")]:
    fig, axes = plt.subplots(2, 2, figsize=(6.6, 4.6))
    x = np.array(FR) * 100
    for ax, d in zip(axes.flat, D):
        for m in M:
            ax.errorbar(x, val.loc[d, m], yerr=sd.loc[d, m], marker=MRK[m], ms=4.5, color=COL[m],
                        linewidth=1.5, capsize=2, label=m)
        if metric == "acc":
            ax.plot(x, base.loc[d].values, "--", color=GRAY, linewidth=1, label="majority baseline")
        ax.set_xticks(x, [f"{int(v)}%" for v in x])
        ax.set_xlabel("fraction of data used for training")
        ax.set_ylabel(ylab)
        ax.set_title(DNAME[d], loc="left", fontweight="bold")
        style(ax)
    h, l = axes[0, 0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=6, frameon=False, bbox_to_anchor=(0.5, -0.02))
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    save(fig, name)

# ---------------------------------------------------------------- Fig 4: train / validation / test
tr = df.groupby(["dataset", "p", "model"])[["train_acc", "val_acc", "test_acc"]].mean()
fig, axes = plt.subplots(len(D), len(M), figsize=(6.8, 5.4), sharex=True, sharey="row")
x = np.array(FR) * 100
for i, d in enumerate(D):
    for j, m in enumerate(M):
        ax = axes[i, j]
        s = tr.xs((d, m), level=("dataset", "model")).loc[P]
        ax.plot(x, s.train_acc, ":", marker=MRK[m], ms=3.5, color=COL[m], linewidth=1.4, label="train")
        ax.plot(x, s.val_acc, "--", marker=MRK[m], ms=3.5, color=COL[m], linewidth=1.4, alpha=0.75, label="CV validation")
        ax.plot(x, s.test_acc, "-", marker=MRK[m], ms=3.5, color=COL[m], linewidth=1.6, label="test")
        ax.set_xticks(x, ["20%", "50%", "80%"])
        style(ax)
        if i == 0:
            ax.set_title(m, fontweight="bold")
        if j == 0:
            ax.set_ylabel(f"{d}\naccuracy")
from matplotlib.lines import Line2D
fig.legend([Line2D([], [], ls=":", color="#444"), Line2D([], [], ls="--", color="#444"),
            Line2D([], [], ls="-", color="#444")], ["train", "CV validation", "test"],
           loc="lower center", ncol=3, frameon=False, bbox_to_anchor=(0.5, -0.02))
fig.tight_layout(rect=(0, 0.03, 1, 1))
save(fig, "fig_train_val_test")

# ---------------------------------------------------------------- Fig 5: hyper-parameter curves
def cv_frame(d, m, frac):
    rows = []
    for e in cv_store:
        if e["dataset"] == d and e["model"] == m and e["train_frac"] == frac:
            r = e["cv_results"]
            for k, prm in enumerate(r["params"]):
                row = {p.replace("clf__", ""): v for p, v in prm.items()}
                row.update(train=r["mean_train_accuracy"][k], val=r["mean_test_accuracy"][k])
                rows.append(row)
    return pd.DataFrame(rows)


for d in D:
    fig, axes = plt.subplots(2, 3, figsize=(6.8, 4.2))
    a = axes.flat
    for ax, m, prm, logx in [(a[0], "RF", "max_features", False), (a[1], "LR", "C", True)]:
        g = cv_frame(d, m, 0.8).groupby(prm)[["train", "val"]].mean()
        ax.plot(g.index, g.train, "--", marker=MRK[m], ms=3.5, color=COL[m], linewidth=1.4, label="train (CV folds)")
        ax.plot(g.index, g.val, "-", marker=MRK[m], ms=3.5, color=COL[m], linewidth=1.6, label="validation")
        if logx:
            ax.set_xscale("log")
        ax.set_xlabel(prm); ax.set_ylabel("accuracy"); ax.set_title(m, loc="left", fontweight="bold")
        ax.legend(frameon=False, fontsize=6.5)
        style(ax)
    knn = cv_frame(d, "KNN", 0.8)
    ax = a[2]
    for w, c in (("uniform", COL["KNN"]), ("distance", "#00735c")):
        g = knn[knn.weights == w].groupby("n_neighbors")[["train", "val"]].mean()
        ax.plot(g.index, g.train, "--", marker="^", ms=3.5, color=c, linewidth=1.4, label=f"train, {w}")
        ax.plot(g.index, g.val, "-", marker="^", ms=3.5, color=c, linewidth=1.6, label=f"validation, {w}")
    ax.set_xlabel("n_neighbors (k)"); ax.set_title("KNN", loc="left", fontweight="bold")
    ax.legend(frameon=False, fontsize=6, loc="center right")
    style(ax)
    for ax, m, r, c in [(a[3], "SVM", "C", "gamma"), (a[4], "BST", "max_depth", "learning_rate")]:
        h = cv_frame(d, m, 0.8).groupby([r, c]).val.mean().unstack(c)
        ax.imshow(h.values, cmap=SEQ, aspect="auto")
        lo, hi = np.nanmin(h.values), np.nanmax(h.values)
        for i in range(h.shape[0]):
            for j in range(h.shape[1]):
                v = h.values[i, j]
                ax.text(j, i, f"{v:.3f}", ha="center", va="center", fontsize=6.5,
                        color="white" if (v - lo) / (hi - lo + 1e-12) > 0.6 else "#222222",
                        fontweight="bold" if v == hi else "normal")
        ax.set_xticks(range(h.shape[1]), [f"{v:g}" for v in h.columns])
        ax.set_yticks(range(h.shape[0]), [f"{v:g}" for v in h.index])
        ax.set_xlabel(c); ax.set_ylabel(r); ax.tick_params(length=0)
        for s in ax.spines.values():
            s.set_visible(False)
        ax.set_title(f"{m}: validation accuracy", loc="left", fontweight="bold")
    a[5].axis("off")
    a[5].text(0.0, 0.5, f"{DNAME[d]}, 80/20 split\nmean of 3 trials\n\nheatmaps: darker = higher\nvalidation accuracy;\nbold = best cell",
              fontsize=7, va="center", color="#444444")
    fig.tight_layout()
    save(fig, f"fig_hparams_{d}")

# ---------------------------------------------------------------- LaTeX tables
def bold_best(row, fmt="{:.3f}"):
    mx = row.max()
    return [("\\textbf{" + fmt.format(v) + "}") if np.isclose(v, mx) else fmt.format(v) for v in row]

# Table: mean test accuracy (+ baseline), with rank-1 bold
lines = []
for d in D:
    for k, p in enumerate(P):
        cells = bold_best(acc.loc[(d, p)], "{:.4f}")
        name = f"\\multirow{{3}}{{*}}{{{DNAME[d]}}}" if k == 0 else ""
        lines.append(f"{name} & {p} & {base.loc[(d, p)]:.3f} & " + " & ".join(cells) + " \\\\")
    lines.append("\\midrule" if d != D[-1] else "")
open(os.path.join(HERE, "tables", "tab_test_acc.tex"), "w").write("\n".join(l for l in lines if l) + "\n")

lines = []
for d in D:
    for k, p in enumerate(P):
        cells = bold_best(auc.loc[(d, p)])
        name = f"\\multirow{{3}}{{*}}{{{DNAME[d]}}}" if k == 0 else ""
        lines.append(f"{name} & {p} & " + " & ".join(cells) + " \\\\")
    lines.append("\\midrule" if d != D[-1] else "")
open(os.path.join(HERE, "tables", "tab_test_auc.tex"), "w").write("\n".join(l for l in lines if l) + "\n")

# Full appendix table: train / val / test acc (mean ± sd) + AUC + chosen hyper-parameters
short = {"max_features": "mf", "C": "C", "gamma": "$\\gamma$", "n_neighbors": "k", "weights": "w",
         "learning_rate": "lr", "max_depth": "d"}
def fmt_p(p):
    out = []
    for k, v in p.items():
        k = k.replace("clf__", "")
        if k == "weights":
            v = "u" if v == "uniform" else "d"
        elif isinstance(v, float):
            v = f"{v:g}"
        out.append(f"{short[k]}={v}")
    return ",".join(out)

g = df.groupby(["dataset", "p", "model"])
for d in D:
    lines = []
    for p in P:
        for m in M:
            s = g.get_group((d, p, m)).sort_values("trial")
            ms = lambda c: f"{s[c].mean():.3f}$\\pm${s[c].std():.3f}"
            hp = "; ".join(fmt_p(x) for x in s.best_params)
            lines.append(f"{p} & {m} & {ms('train_acc')} & {ms('val_acc')} & {ms('test_acc')} & {ms('test_auc')} & {{\\scriptsize {hp}}} \\\\")
        if p != P[-1]:
            lines.append("\\midrule")
    open(os.path.join(HERE, "tables", f"tab_full_{d}.tex"), "w").write("\n".join(lines) + "\n")

# normalised accuracy, (acc - baseline) / (best - baseline), per dataset x partition
den = (acc.max(axis=1) - base).where(acc.max(axis=1) - base > 1e-3)
norm = acc.sub(base, axis=0).div(den, axis=0)
print("normalised acc by dataset\n", norm.groupby(level=0, sort=False).mean().round(3))
print("normalised acc mean excl. student", norm.drop("student", level=0).mean().round(3).to_dict())

# Summary numbers printed for the text
mean_rank_acc = rk_acc.groupby(level=0, sort=False).mean(); mean_rank_acc.loc["MEAN"] = rk_acc.mean()
mean_rank_auc = rk_auc.groupby(level=0, sort=False).mean(); mean_rank_auc.loc["MEAN"] = rk_auc.mean()
print(mean_rank_acc.round(2)); print(mean_rank_auc.round(2))
print("mean acc", acc.mean().round(4).to_dict()); print("mean auc", auc.mean().round(4).to_dict())
print("figures:", sorted(os.listdir(os.path.join(HERE, "figures"))))
