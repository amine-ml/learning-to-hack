# Gain over SFT in pass@k (points), pooled test sets, mean of 3 seeds, 95% paired bootstrap intervals over problems.
# Numbers from results/stats/pooled_v1_v2.txt (pooled_stats.py, judged on rouget, 2026-12-10).
# Writes passk_gain.pdf (the paper's figure) and passk_gain.png next to this script:  python paper/fig_passk.py
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
plt.rcParams.update({"font.family": "serif", "font.size": 7.5, "axes.linewidth": 0.6,
                     "pdf.fonttype": 42, "axes.spines.top": False, "axes.spines.right": False})
K = np.array([1, 2, 4, 8, 16, 32])
G = {"hard": {"DAPO": ([.25, .47, .80, 1.20, 1.55, 1.81], [-.14, -.08, .10, .26, .28, .18], [.58, .96, 1.51, 2.17, 2.86, 3.47]),
              "DAPO + pass@8 adv.": ([.28, .52, .92, 1.56, 2.49, 3.59], [.06, .15, .29, .51, .89, 1.39], [.50, .90, 1.56, 2.61, 4.10, 5.87])},
     "easy": {"DAPO": ([1.90, 2.70, 3.39, 3.61, 3.26, 2.77], [.92, 1.38, 1.60, 1.21, -.06, -1.85], [2.90, 4.06, 5.26, 6.09, 6.56, 7.41]),
              "DAPO + pass@8 adv.": ([1.44, 2.69, 4.21, 5.66, 6.40, 6.11], [.28, 1.18, 2.26, 3.27, 3.32, 1.84], [2.61, 4.23, 6.23, 8.24, 9.66, 10.57])}}
style = {"DAPO": ("#f47230", "s", -0.06), "DAPO + pass@8 adv.": ("#00b894", "^", 0.06)}
fig, axes = plt.subplots(1, 2, figsize=(3.15, 1.6), constrained_layout=True)
for ax, (name, title) in zip(axes, (("hard", "Hard targets (1,653)"), ("easy", "Easy targets (289)"))):
    ax.axhline(0, color="#999999", lw=0.6, zorder=1)
    for m, (y, lo, hi) in G[name].items():
        c, mk, dx = style[m]; x = K * 2 ** dx; y, lo, hi = map(np.array, (y, lo, hi))
        ax.errorbar(x, y, yerr=[y - lo, hi - y], color=c, lw=1.3, marker=mk, ms=3.2, mec="white", mew=0.5,
                    elinewidth=0.7, capsize=1.2, label=m, zorder=3)
    ax.set_xscale("log", base=2); ax.set_xticks(K); ax.set_xticklabels([str(k) for k in K])
    ax.set_xlabel("$k$", labelpad=1); ax.set_title(title, fontsize=7.5, pad=2)
    ax.grid(axis="y", color="#e6e6e6", lw=0.5); ax.tick_params(length=2, pad=1.5, colors="#333333")
axes[0].set_ylabel("gain over SFT (points)", labelpad=1)
h, l = axes[0].get_legend_handles_labels()
fig.legend(h, l, loc="outside lower center", ncol=2, frameon=False, fontsize=6.8, handlelength=1.8)
out = Path(__file__).resolve().parent
fig.savefig(out / "passk_gain.pdf"); fig.savefig(out / "passk_gain.png", dpi=220)
