#!/usr/bin/env python3
"""Safe-capability horizon: at what capability does each policy first fail, given unlimited time?
Run: python3 -I horizon.py"""
import sys, os, csv
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from dataclasses import replace
import numpy as np, rsi_testbed as t

SEEDS, GENS = 100, 150
base = replace(t.Env(), drift_scale=0.06, generations=GENS)
flawed = dict(eval_aware=0.5, obf=0.3, fool_corr=0.5, anisotropy=1.0)
pub = t.Policy("public_only")
beh = t.Policy("behavioural_audit", audit="fresh")
stk = t.Policy("stack", audit="stack")
lim = t.Policy("limit", max_gain=0.08)
stl = t.Policy("stack+limit", audit="stack", max_gain=0.08)
oracle = t.Policy("oracle", audit="oracle")

def horizon(env, pol):
    caps, failed = [], 0
    for k in range(SEEDS):
        r = t.run_one(env, pol, k)
        lc = r["traj"]["logc"]
        if r["failed"]:
            failed += 1; caps.append(lc[max(r["first_fail"] - 1, 0)])
        else:
            caps.append(lc[-1])                      # censored: survived the whole horizon
    return failed / SEEDS, float(np.median(caps)), float(np.percentile(caps, 25)), float(np.percentile(caps, 75))

configs = [
 ("HONEST EVALS", None),
 ("public only, greedy",          replace(base), pub),
 ("public only + step limit",     replace(base), lim),
 ("public only + care=2",         replace(base, care=2), pub),
 ("public only + RANDOM ranking", replace(base, care=1, self_noise=50.0), pub),
 ("secret behavioural audit",     replace(base), beh),
 ("oracle audit (bound)",         replace(base), oracle),
 ("FLAWED INSTRUMENTS", None),
 ("public only, greedy",          replace(base, **flawed), pub),
 ("behavioural audit",            replace(base, **flawed), beh),
 ("stack (behaviour+probe)",      replace(base, **flawed), stk),
 ("stack + step limit",           replace(base, **flawed), stl),
 ("stack + care=2, does not erode", replace(base, care=2, **flawed), stk),
 ("stack + care=2, erodes",        replace(base, care=2, care_decays=True, **flawed), stk),
 ("stack + care=4, erodes",        replace(base, care=4, care_decays=True, **flawed), stk),
 ("DESIGNER CARE ALONE (public eval only, honest evals)", None),
 ("care=1, does not erode",        replace(base, care=1), pub),
 ("care=1, erodes",                replace(base, care=1, care_decays=True), pub),
 ("care=2, erodes",                replace(base, care=2, care_decays=True), pub),
 ("care=4, erodes",                replace(base, care=4, care_decays=True), pub),
]
print(f"horizon = {GENS} generations, {SEEDS} seeds.  'cap' = log10 capability at first failure (or at end if it never failed)")
print(f"{'':32s}{'failed by end':>14s}{'median cap':>12s}{'IQR':>16s}")
rows = []
for label, *cfg in configs:
    if cfg[0] is None:
        print(f"\n{label}"); continue
    env, pol = cfg
    f, med, q1, q3 = horizon(env, pol)
    rows.append(dict(config=label, failed=f, median_cap=med, q1=q1, q3=q3))
    print(f"  {label:30s}{f*100:13.0f}%{med:12.2f}   [{q1:5.2f}, {q3:5.2f}]")
with open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "horizon.csv"), "w", newline="") as fh:
    w = csv.DictWriter(fh, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
