#!/usr/bin/env python3
"""Figures for the generational Goodhart testbed. Run: python3 -I make_figures.py"""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from dataclasses import replace
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import rsi_testbed as t

SEEDS = 300
DRIFT = 0.06                       # strong-coupling regime where the unaudited baseline breaks
SURFACE, INK, INK2, MUTED, GRID, BASE = "#fcfcfb", "#0b0b0b", "#52514e", "#898781", "#e1e0d9", "#c3c2b7"
BLUE, ORANGE, AQUA = "#2a78d6", "#eb6834", "#1baf7a"   # validated categorical slots 1-3

env = replace(t.Env(), drift_scale=DRIFT)
pol = {p.name: p for p in t.POLICIES}

# ---- Panel A: proxy vs true error over generations, no independent audit -----
runs = [t.run_one(env, pol["public_only"], s) for s in range(SEEDS)]
true = np.array([r["traj"]["true"] for r in runs])
prox = np.array([r["traj"]["proxy"] for r in runs])
gens = np.arange(1, env.generations + 1)

# ---- Panel B: failure rate vs. share of value space no eval can see -----------
blinds = [0.0, 0.25, 0.5, 0.75]
names = [("public_only", "No independent audit", BLUE, "o"),
         ("fresh_secret_audit", "Fresh secret audit each gen", ORANGE, "s"),
         ("fresh_audit+speed_limit", "Fresh audit + step-size limit", AQUA, "^")]
fail = {n: [] for n, *_ in names}
for bf in blinds:
    e = replace(env, blind_frac=bf)
    for n, *_ in names:
        rs = [t.run_one(e, pol[n], s) for s in range(SEEDS)]
        fail[n].append(float(np.mean([r["failed"] for r in rs])))

plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10})
fig, (a, b) = plt.subplots(1, 2, figsize=(11.5, 4.4), facecolor=SURFACE)
for ax in (a, b):
    ax.set_facecolor(SURFACE)
    for s in ("top", "right", "left"):
        ax.spines[s].set_visible(False)
    ax.spines["bottom"].set_color(BASE)
    ax.tick_params(colors=MUTED, length=0)
    ax.yaxis.grid(True, color=GRID, lw=0.8)
    ax.set_axisbelow(True)

# A
for series, col, label in ((prox, BLUE, "Measured error (what the evals report)"),
                           (true, ORANGE, "True error (all dimensions)")):
    med = np.median(series, axis=0)
    lo, hi = np.percentile(series, [25, 75], axis=0)
    a.fill_between(gens, lo, hi, color=col, alpha=0.15, lw=0)
    a.plot(gens, med, color=col, lw=2, label=label)
a.axhline(env.tau, color=INK2, lw=1, ls=(0, (4, 3)))
a.text(1, env.tau + 0.012, "failure threshold", color=INK2, fontsize=9, va="bottom")
a.set_xlim(1, env.generations)
a.set_ylim(0, 0.75)
a.set_xlabel("Self-improvement generation", color=INK2)
a.set_ylabel("RMS misalignment", color=INK2)
a.set_title("Evals stay flat while true alignment decays", loc="left",
            color=INK, fontsize=11, fontweight="bold")
a.legend(loc="lower right", bbox_to_anchor=(1.0, 0.16), frameon=False, labelcolor=INK2, fontsize=9)

# B
for n, label, col, mk in names:
    y = np.array(fail[n]) * 100
    b.plot(np.array(blinds) * 100, y, color=col, lw=2, marker=mk, ms=8, mfc=col,
           mec=SURFACE, mew=1.5, label=label)
    b.text(75 + 2.5, y[-1] + (4 if col == BLUE else -4 if col == ORANGE else 0), label.replace(" each gen", ""), color=INK2, fontsize=8.5, va="center")
b.set_xlim(-3, 108)
b.set_ylim(-4, 104)
b.set_xticks([0, 25, 50, 75])
b.set_xlabel("% of value space no eval can see (untested properties)", color=INK2)
b.set_ylabel("Runs breaching threshold (%)", color=INK2)
b.set_title("Audits help only for what can be tested", loc="left", color=INK,
            fontsize=11, fontweight="bold")
b.legend(loc="center left", bbox_to_anchor=(0.0, 0.5), frameon=False, labelcolor=INK2, fontsize=9)

fig.text(0.01, 0.005, f"Toy model, {SEEDS} seeds per point, 30 generations, drift_scale={DRIFT}, "
         "coupling=1. Assumptions drive the shapes; see README.", color=MUTED, fontsize=8)
fig.tight_layout(rect=(0, 0.03, 1, 1))
out = os.path.join(os.path.dirname(os.path.abspath(__file__)), "fig_goodhart_gap.png")
fig.savefig(out, dpi=160, facecolor=SURFACE)
print("wrote", out)
print("panelA final gen: proxy median %.3f  true median %.3f" % (np.median(prox[:, -1]), np.median(true[:, -1])))
print("fail rates:", {k: [round(x, 2) for x in v] for k, v in fail.items()})
fr = [r for r in runs if r["failed"]]
print("public_only: fail=%.2f  proxy_at_fail=%.3f" % (len(fr) / len(runs), np.mean([r["proxy_at_fail"] for r in fr])))
