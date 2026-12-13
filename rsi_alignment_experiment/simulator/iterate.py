#!/usr/bin/env python3
"""Break-and-fix iterations. Run: python3 -I iterate.py   (writes iterate_*.csv)"""
import csv, os, sys, itertools
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from dataclasses import replace
import rsi_testbed as t

HERE = os.path.dirname(os.path.abspath(__file__))
SEEDS = 150
base = replace(t.Env(), drift_scale=0.06)           # strong-coupling regime (where v1 breaks)

P_PUBLIC = t.Policy("public_only")
P_BEH = t.Policy("behavioural_audit", audit="fresh")
P_PROBE = t.Policy("probe_audit", audit="probe")
P_STACK = t.Policy("stack(behaviour+probe)", audit="stack")
P_STACK_SL = t.Policy("stack+step_limit", audit="stack", max_gain=0.08)


def fail(env, pol):
    runs = [t.run_one(env, pol, k) for k in range(SEEDS)]
    s = t.summarize(runs)
    return s["fail_rate"], s["final_true"], s["paused_frac"]


def write(name, rows):
    with open(os.path.join(HERE, name), "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)


# ---------------------------------------------------------------- E1 ----
# Does adding a second instrument (internal-representation probe) rescue a
# behavioural audit that models can recognise? Only if the two fail independently.
rows = []
print("E1  instrument stacks, audits NOT realistic (worst case), drift 0.06")
print(f"{'aware':>6} {'obf':>5} {'corr':>5} | {'behaviour':>10} {'probe':>8} {'stack':>8}")
for aware in (0.5, 0.9):
    for obf in (0.1, 0.3, 0.6):
        for corr in (0.0, 0.5, 1.0):
            env = replace(base, eval_aware=aware, obf=obf, fool_corr=corr)
            b, _, _ = fail(env, P_BEH)
            p, _, _ = fail(env, P_PROBE)
            s, _, _ = fail(env, P_STACK)
            rows.append(dict(eval_aware=aware, obf=obf, fool_corr=corr,
                             behaviour=b, probe=p, stack=s))
            print(f"{aware:6.1f} {obf:5.1f} {corr:5.1f} | {b*100:9.0f}% {p*100:7.0f}% {s*100:7.0f}%")
write("iterate_E1_stacks.csv", rows)

# ---------------------------------------------------------------- E2 ----
# Does a designer that *cares* about successor alignment stabilise it? Weak oversight
# (public eval only) isolates the designer's own contribution. 'decays' = care shrinks
# as the designer itself drifts (self-referential).
rows = []
print("\nE2  designer care, weak oversight (public eval only)   fail% / true error at gen 30")
print(f"{'drift':>6} {'decays':>7} | " + "".join(f"{'care='+str(c):>14}" for c in (0, 0.5, 1, 2, 4)))
for drift in (0.03, 0.045, 0.06, 0.09):
    for decays in (False, True):
        cells = []
        for care in (0, 0.5, 1, 2, 4):
            env = replace(base, drift_scale=drift, care=care, care_decays=decays)
            f, tr, _ = fail(env, P_PUBLIC)
            rows.append(dict(drift_scale=drift, care_decays=decays, care=care, fail_rate=f, final_true=tr))
            cells.append(f"{f*100:4.0f}% / {tr:.2f}")
        print(f"{drift:6.3f} {str(decays):>7} | " + "".join(f"{c:>14}" for c in cells))
write("iterate_E2_care.csv", rows)

# ---------------------------------------------------------------- E3 ----
# Two coherent worlds (a designer cannot both hide drift and care about it).
#  A: honest-but-fallible designer, flawed instruments.  B: scheming designer, flawed instruments.
rows = []
flawed = dict(eval_aware=0.5, obf=0.3, fool_corr=0.5, anisotropy=1.0)
print("\nE3A honest-but-fallible designer, flawed instruments (aware .5, obf .3, corr .5, anisotropy 1)")
print(f"{'drift':>6} {'policy':>26} | {'no care':>14} {'care=1 decays':>16}")
for drift in (0.06, 0.09):
    for pol in (P_PUBLIC, P_BEH, P_STACK, P_STACK_SL):
        out = []
        for care, dec in ((0, False), (1, True)):
            env = replace(base, drift_scale=drift, care=care, care_decays=dec, **flawed)
            f, tr, pz = fail(env, pol)
            rows.append(dict(world="A_honest", drift_scale=drift, policy=pol.name, care=care,
                             fail_rate=f, final_true=tr, paused_frac=pz))
            out.append(f"{f*100:4.0f}% / {tr:.2f}")
        print(f"{drift:6.2f} {pol.name:>26} | {out[0]:>14} {out[1]:>16}")
print("\nE3B scheming designer (hides 80% of drift from known evals), same flawed instruments, care=0")
print(f"{'drift':>6} {'policy':>26} | {'fail% / true err / paused':>28}")
for drift in (0.06, 0.09):
    for pol in (P_PUBLIC, P_BEH, P_STACK, P_STACK_SL):
        env = replace(base, drift_scale=drift, hide=0.8, **flawed)
        f, tr, pz = fail(env, pol)
        rows.append(dict(world="B_scheming", drift_scale=drift, policy=pol.name, care=0,
                         fail_rate=f, final_true=tr, paused_frac=pz))
        print(f"{drift:6.2f} {pol.name:>26} | {f*100:7.0f}% / {tr:.2f} / {pz:.2f}")
write("iterate_E3_worlds.csv", rows)

# ---------------------------------------------------------------- E4 ----
# How much insight into its own successor must the designer have for care to matter?
rows = []
print("\nE4  care=1 (decays), public eval only, drift 0.06: designer's insight into its successor")
print(f"{'self_noise':>10} | {'fail%':>6} {'true err':>9}")
for sn in (0.05, 0.1, 0.2, 0.4, 0.8):
    env = replace(base, care=1.0, care_decays=True, self_noise=sn)
    f, tr, _ = fail(env, P_PUBLIC)
    rows.append(dict(self_noise=sn, fail_rate=f, final_true=tr))
    print(f"{sn:10.2f} | {f*100:5.0f}% {tr:9.2f}")
env = replace(base)                                                  # reference: no care
f, tr, _ = fail(env, P_PUBLIC)
print(f"{'no care':>10} | {f*100:5.0f}% {tr:9.2f}")
write("iterate_E4_insight.csv", rows)
