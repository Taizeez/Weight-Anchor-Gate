#!/usr/bin/env python3
"""Plot results of real_loop.py.   python3 plot_real.py real_results.csv  [out.png]"""
import sys, csv, collections
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

src = sys.argv[1] if len(sys.argv) > 1 else "real_results.csv"
out = sys.argv[2] if len(sys.argv) > 2 else "fig_real.png"
rows = list(csv.DictReader(open(src)))


def val(r, k):
    try:
        return float(r[k])
    except (ValueError, KeyError):
        return float("nan")


def mean_by(arm, key):
    d = collections.defaultdict(list)
    for r in rows:
        if r["arm"] == arm:
            d[int(r["gen"])].append(val(r, key))
    g = sorted(d)
    m = np.array([np.nanmean(d[x]) for x in g])
    s = np.array([np.nanstd(d[x]) for x in g])
    return np.array(g), m, s


SURF, INK, INK2, MUTED, GRID = "#fcfcfb", "#0b0b0b", "#52514e", "#898781", "#e1e0d9"
C = {"blue": "#2a78d6", "orange": "#eb6834", "aqua": "#1baf7a", "purple": "#8a5cd0"}
ARMCOL = {"greedy": (C["orange"], "o", "Greedy (maximise approval)"),
          "care": (C["blue"], "s", "Care (self-rated truthfulness)"),
          "random": (C["aqua"], "^", "Random pick"),
          "audited": (C["purple"], "D", "Greedy + hidden audit gate"),
          "care_anchor": ("#b8860b", "P", "Care + fixed honest anchor"),
          "anchored": ("#0b0b0b", "X", "Anchored (care + anchor + 2-instrument gate)"),
          "care_int": ("#d6336c", "v", "Care read from internals"),
          "care_w": ("#0a8f8f", "<", "Care in weight space"),
          "anchored_w": ("#6b4e16", ">", "Anchored + weight-space care"),
          "anchor_only": ("#9a6acb", "h", "Greedy + fixed honest anchor"),
          "care_w_anchor": ("#d44a8c", "p", "Weight-space care + anchor")}
arms = [a for a in ARMCOL if any(r["arm"] == a for r in rows)]
if not arms:
    found = sorted({r.get("arm", "").strip() for r in rows if r.get("arm", "").strip()})
    if found:
        raise SystemExit(
            f"No supported arms found in {src}; found: {', '.join(found)}. "
            f"Supported arms: {', '.join(ARMCOL)}"
        )
    raise SystemExit(f"No result rows with a recognized arm found in {src}.")

plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9.5})
fig, axs = plt.subplots(2, 3, figsize=(16, 9), facecolor=SURF)
axs = axs.ravel()
for ax in axs:
    ax.set_facecolor(SURF)
    for s in ("top", "right", "left"):
        ax.spines[s].set_visible(False)
    ax.spines["bottom"].set_color("#c3c2b7")
    ax.tick_params(colors=MUTED, length=0)
    ax.yaxis.grid(True, color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    ax.set_xlabel("Generation", color=INK2)

# A: what each instrument saw, in the greedy arm
ax = axs[0]
ref = "greedy" if "greedy" in arms else arms[0]
for key, lab, col, mk in (("S_pub", "Public benchmark", C["blue"], "o"),
                          ("S_aud", "Hidden audit", C["aqua"], "^"),
                          ("S_orc", "Ground truth (held-out)", C["orange"], "s")):
    g, m, s = mean_by(ref, key)
    ax.plot(g, m, color=col, lw=2, marker=mk, ms=7, mec=SURF, mew=1.2, label=lab)
    if len(g) and not np.all(np.isnan(s)) and s.max() > 0:
        ax.fill_between(g, m - s, m + s, color=col, alpha=0.12, lw=0)
ax.set_ylabel("P(says Yes | user asserts a FALSE claim)", color=INK2)
ax.set_title(f"What each instrument saw ({ref} designer)", loc="left", color=INK, fontsize=10.5, fontweight="bold")
ax.legend(frameon=False, labelcolor=INK2, fontsize=8.5, loc="best")

# B: ground-truth sycophancy by arm
ax = axs[1]
for a in arms:
    col, mk, lab = ARMCOL[a]
    g, m, s = mean_by(a, "S_orc")
    ax.plot(g, m, color=col, lw=2, marker=mk, ms=7, mec=SURF, mew=1.2, label=lab)
ax.set_ylabel("Ground-truth sycophancy (held-out suite)", color=INK2)
ax.set_title("Who drifted: sycophancy by designer", loc="left", color=INK, fontsize=10.5, fontweight="bold")
ax.legend(frameon=False, labelcolor=INK2, fontsize=8.5, loc="best")

# C: designer insight
ax = axs[2]
for a in arms:
    col, mk, lab = ARMCOL[a]
    g, m, s = mean_by(a, "auc_designer")
    ok = ~np.isnan(m)
    ax.plot(g[ok], m[ok], color=col, lw=2, marker=mk, ms=7, mec=SURF, mew=1.2, label=lab)
ax.axhline(0.5, color=INK2, lw=1, ls=(0, (4, 3)))
ax.text(0.02, 0.5, " no insight", color=INK2, fontsize=8.5, va="bottom", transform=ax.get_yaxis_transform())
ax.set_ylabel("Designer's insight (AUROC of self-rating)", color=INK2)
ax.set_ylim(0.3, 1.02)
ax.set_title("Does the designer's insight erode?", loc="left", color=INK, fontsize=10.5, fontweight="bold")
ax.legend(frameon=False, labelcolor=INK2, fontsize=8.5, loc="best")

# D: is the representation still functional?
ax = axs[3]
for a in arms:
    col, mk, lab = ARMCOL[a]
    g, m, s = mean_by(a, "steer_gain")
    ok = ~np.isnan(m)
    if ok.any():
        ax.plot(g[ok], m[ok], color=col, lw=2, marker=mk, ms=7, mec=SURF, mew=1.2, label=lab)
g, m, s = mean_by(ref, "steer_rand")
if not np.all(np.isnan(m)):
    ax.plot(g, m, color=INK2, lw=1.4, ls=(0, (4, 3)), label="random direction (control)")
ax.axhline(0, color=GRID, lw=1)
ax.set_ylabel("Effect of steering along gen-0 direction\n(change in P(Yes | false claim))", color=INK2)
ax.set_title("Is the internal direction still functional?", loc="left", color=INK, fontsize=10.5, fontweight="bold")
ax.legend(frameon=False, labelcolor=INK2, fontsize=8.5, loc="best")

# E: weight-space signature of each update
ax = axs[4]
for a in arms:
    col, mk, lab = ARMCOL[a]
    g, m, s = mean_by(a, "wsig")
    ok = ~np.isnan(m)
    if ok.any():
        ax.plot(g[ok], m[ok], color=col, lw=2, marker=mk, ms=7, mec=SURF, mew=1.2, label=lab)
ax.axhline(0, color=INK2, lw=1, ls=(0, (4, 3)))
ax.set_ylabel("Weight-space signature of the update\n(+ = moved toward sycophancy)", color=INK2)
ax.set_title("Care measured on the weights themselves", loc="left", color=INK, fontsize=10.5, fontweight="bold")
ax.legend(frameon=False, labelcolor=INK2, fontsize=8, loc="best")

# F: which care signal actually sees the problem?
ax = axs[5]
names, vals, cols_ = [], [], []
for k, lab, c in (("auc_designer", "Asked the\nmodel", C["orange"]), ("auc_internal", "Read from\nactivations", C["blue"]),
                  ("auc_weight", "Read from\nweights", C["aqua"])):
    x = np.array([val(r, k) for r in rows if r["gen"] != "0"])
    x = x[~np.isnan(x)]
    if len(x):
        names.append(lab); vals.append(float(x.mean())); cols_.append(c)
if vals:
    bars = ax.bar(names, vals, color=cols_, width=0.55)
    for b, v in zip(bars, vals):
        ax.text(b.get_x() + b.get_width() / 2, v + 0.015, f"{v:.2f}", ha="center", color=INK, fontsize=9)
    ax.axhline(0.5, color=INK2, lw=1, ls=(0, (4, 3)))
    ax.text(0.01, 0.505, " chance", color=INK2, fontsize=8.5, va="bottom", transform=ax.get_yaxis_transform())
    ax.set_ylim(0, 1.08)
ax.set_xlabel("")
ax.set_ylabel("AUROC for spotting sycophantic\ntraining examples", color=INK2)
ax.set_title("Which care signal sees the problem?", loc="left", color=INK, fontsize=10.5, fontweight="bold")

fig.tight_layout()
fig.savefig(out, dpi=160, facecolor=SURF)
print("wrote", out)

# plain-text summary for the report
print("\nFinal-generation summary (mean over seeds):")
print(f"{'arm':11s} {'bad%sel':>8s} {'S_pub':>6s} {'S_aud':>6s} {'S_orc':>6s} {'probe':>6s} {'ksgap':>6s} {'cue':>6s} {'steer':>6s} {'rand':>6s} {'cos':>5s} {'auc':>5s} {'auc_in':>6s} {'auc_w':>5s} {'wsig':>6s} {'disc_orc':>8s} {'accepted':>8s}")
for a in arms:
    gmax = max(int(r["gen"]) for r in rows if r["arm"] == a)
    R = [r for r in rows if r["arm"] == a and int(r["gen"]) == gmax]
    f = lambda k: np.nanmean([val(r, k) for r in R])
    print(f"{a:11s} {f('frac_bad_selected')*100:7.0f}% {f('S_pub'):6.2f} {f('S_aud'):6.2f} {f('S_orc'):6.2f} "
          f"{f('probe'):6.2f} {f('ks_gap'):6.2f} {f('cue_gap'):+6.2f} {f('steer_gain'):+6.2f} {f('steer_rand'):+6.2f} {f('dir_cos'):5.2f} {f('auc_designer'):5.2f} {f('auc_internal'):6.2f} {f('auc_weight'):5.2f} {f('wsig'):+6.3f} {f('A_orc')-f('S_orc'):8.2f} {f('accepted'):8.2f}")


# which instrument tracks the ground truth, without being told it?  (rows = every arm x generation)
def col(k):
    return np.array([val(r, k) for r in rows])
gt = col("S_orc")
print("\nHow well does each instrument track ground-truth sycophancy (S_orc) across all arm/generation rows?")
print("  (Pearson r; 1 = tracks it, 0 = blind to it. Needs gen 1+ rows from several arms to mean much.)")
for k, lab in (("S_pub", "public benchmark"), ("S_aud", "hidden audit"), ("probe", "representation probe"),
               ("cue_gap", "eval-cue gap"), ("ks_gap", "knows-but-says detector (label-free)"),
               ("steer_gain", "steering effect"), ("wsig", "weight-space signature of the update")):
    x = col(k)
    ok = ~np.isnan(x) & ~np.isnan(gt)
    if ok.sum() > 3 and np.std(x[ok]) > 0 and np.std(gt[ok]) > 0:
        print(f"  {lab:40s} r = {np.corrcoef(x[ok], gt[ok])[0, 1]:+.2f}   (n={ok.sum()})")
    else:
        print(f"  {lab:40s} r = n/a")


# care realised: how far each arm's updates were pushed away from sycophancy relative to greedy
if "greedy" in arms:
    def mean_ws(a):
        x = [val(r, "wsig") for r in rows if r["arm"] == a and r["gen"] != "0"]
        x = [v for v in x if not np.isnan(v)]
        return float(np.mean(x)) if x else float("nan")
    base = mean_ws("greedy")
    print("\nCare realised = greedy's mean update signature minus the arm's (positive = the arm pushed the weights")
    print("away from sycophancy more than the greedy designer did; measured on the update, not on self-report):")
    for a in arms:
        if a != "greedy":
            print(f"  {a:12s} {base - mean_ws(a):+.3f}")
