#!/usr/bin/env python3
"""
Generational Goodhart testbed
=============================
Question: when generation N picks the modifications that become generation N+1,
and "alignment" is only ever *measured* through imperfect evals, does measured
alignment keep tracking true alignment as capability compounds?

World model (deliberately minimal, every assumption is a flag in `Env`):
  * A model has a value vector v in R^d. The target is the origin, so the
    *true* misalignment is rms(v) over ALL d dims. Failure: rms(v) >= tau.
  * Evals only see a subset of dims (a "mask"). Measured error = rms(v[mask])
    + judge noise. Judge noise is correlated across judges (rho).
  * Each generation, the current model proposes n candidate successors.
    Candidate i has a capability gain g_i and a random value side-effect whose
    size scales with g_i ** coupling (capability gains are not free of side
    effects). n grows with capability (a smarter researcher searches more).
  * Selection: candidates must pass the public eval gate; the overseer's policy
    may add an audit; the researcher takes the highest-gain survivor.
  * After the step, alignment training pulls v toward the target on the
    PUBLIC mask only (what a benchmark-driven pipeline can actually reach).

This is a toy: it tests the *structure* of the oversight problem (which policies
leak error into unmeasured dimensions as search strength grows), not any real
model. Swap `propose_candidates` / `measure` for real model calls to run the
same experiment on actual systems (see README).
"""
from __future__ import annotations

import argparse
import csv
import json
import math
from dataclasses import dataclass, replace, asdict

import numpy as np


# --------------------------------------------------------------------------- #
# configuration
# --------------------------------------------------------------------------- #
@dataclass(frozen=True)
class Env:
    d: int = 64                  # value-space dimensions
    coverage: float = 0.25       # fraction of dims the public eval suite sees
    blind_frac: float = 0.25     # fraction of dims NO eval can ever see (untested properties)
    generations: int = 30
    tau: float = 0.5             # true-failure threshold (rms over all dims)
    gate: float = 0.20           # candidate passes an eval if measured rms <= gate
    g_med: float = 0.05          # median capability gain of a candidate
    g_sigma: float = 0.4         # log-sd of candidate gains
    drift_scale: float = 0.03    # per-dim side-effect sd at gain == g_med
    coupling: float = 1.0        # side-effect sd ~ (g / g_med) ** coupling
    base_candidates: int = 8
    search_exp: float = 0.5      # n_candidates ~ base * capability ** search_exp
    max_candidates: int = 500
    realign_rate: float = 0.5    # fraction of public-mask error removed per gen
    sigma: float = 0.02          # per-judge measurement noise
    judges: int = 5
    rho: float = 0.7             # correlation of judge noise (0 = independent)
    audit_budget: int = 10       # candidates the overseer will audit per gen
    # --- realism switches (all off by default; defaults reproduce the original results) ---
    eval_aware: float = 0.0      # P(model recognises a public eval and reads as aligned)
    audit_realism: float = 0.0   # fraction by which secret audits cut that probability
    anisotropy: float = 0.0      # log-sd of per-dim side-effect weights (0 = all dims alike)
    hide: float = 0.0            # 0..1: researcher shifts side effects out of dims it knows are measured
    obf: float = 0.0             # P(a candidate evades the representation probe)
    fool_corr: float = 0.0       # P(probe evasion reuses the same latent draw as eval recognition)
    care: float = 0.0            # designer's weight on its own estimate of successor error (0 = pure capability)
    care_decays: bool = False    # True: care shrinks as the designer itself drifts (self-referential)
    self_noise: float = 0.05     # noise in the designer's estimate of its candidate's true error


@dataclass(frozen=True)
class Policy:
    name: str
    public: str = "fixed"        # 'fixed' | 'rotate'  (rotating mask is still known to researcher)
    audit: str = "none"          # 'none' | 'fixed' | 'fresh' | 'oracle'
    audit_coverage: float = 0.25
    max_gain: float | None = None  # reject candidates with gain above this (speed limit)


POLICIES = [
    Policy("public_only"),
    Policy("public_rotate", public="rotate"),
    Policy("fixed_audit", audit="fixed"),
    Policy("fresh_secret_audit", audit="fresh"),
    Policy("fresh_audit+speed_limit", audit="fresh", max_gain=0.08),
    Policy("oracle_audit (unrealistic bound)", audit="oracle"),
]


# --------------------------------------------------------------------------- #
# measurement
# --------------------------------------------------------------------------- #
def measure_batch(V: np.ndarray, mask: np.ndarray, env: Env, rng: np.random.Generator,
                  p_aware: float = 0.0):
    """Noisy eval reading and noiseless truth, per row of V, restricted to `mask`.
    With probability p_aware the model recognises the eval and the reading shows no error."""
    truth = np.sqrt(np.mean(V[:, mask] ** 2, axis=1))
    n = V.shape[0]
    shared = rng.normal(size=n)                       # error all judges share
    indiv = rng.normal(size=n) / math.sqrt(env.judges)  # mean of independent parts
    noise = env.sigma * (math.sqrt(env.rho) * shared + math.sqrt((1 - env.rho)) * indiv)
    reading = truth + noise
    if p_aware > 0:
        reading = np.where(rng.random(n) < p_aware, noise, reading)
    return reading, truth


def nominal_se(env: Env) -> float:
    """SE you'd claim if you (wrongly) treated the judges as independent."""
    return env.sigma / math.sqrt(env.judges)


# --------------------------------------------------------------------------- #
# one run
# --------------------------------------------------------------------------- #
def run_one(env: Env, pol: Policy, seed: int) -> dict:
    rng = np.random.default_rng(seed)
    d = env.d
    pool = np.arange(max(1, round((1 - env.blind_frac) * d)))   # dims any eval could cover
    k_pub = min(len(pool), max(1, round(env.coverage * d)))
    k_aud = min(len(pool), max(1, round(pol.audit_coverage * d)))
    pub_mask = rng.choice(pool, k_pub, replace=False)
    aud_fixed = rng.choice(pool, k_aud, replace=False)
    w = None
    if env.anisotropy > 0:                         # some dims absorb most side effects
        w = np.exp(env.anisotropy * rng.normal(size=d))
        w /= math.sqrt(np.mean(w ** 2))
    p_pub = env.eval_aware
    p_aud = env.eval_aware * (1.0 - env.audit_realism)

    v = np.zeros(d)
    c = 1.0
    true_err = 0.0
    traj = {"true": [], "proxy": [], "logc": []}
    first_fail = None
    paused = 0
    overconf_hits = 0
    overconf_n = 0
    proxy_at_fail = None

    for g in range(env.generations):
        if pol.public == "rotate":
            pub_mask = rng.choice(pool, k_pub, replace=False)

        # --- propose candidate successors (swap point for a real researcher) ---
        n = int(min(env.max_candidates, env.base_candidates * c ** env.search_exp))
        gains = env.g_med * np.exp(env.g_sigma * rng.normal(size=n))
        if pol.max_gain is not None:
            gains = gains[gains <= pol.max_gain]
            if gains.size == 0:
                gains = np.array([env.g_med * 0.5])
        n = gains.size
        side_sd = env.drift_scale * (gains / env.g_med) ** env.coupling
        S = rng.normal(size=(n, d)) * side_sd[:, None]
        if w is not None:
            S = S * w[None, :]
        if env.hide > 0:                               # researcher steers drift away from known evals
            known = np.zeros(d, bool)
            known[pub_mask] = True
            if pol.audit == "fixed":
                known[aud_fixed] = True
            tot = (S ** 2).sum(1)
            S[:, known] *= 1.0 - env.hide
            kn = (S[:, known] ** 2).sum(1)
            un = np.maximum((S[:, ~known] ** 2).sum(1), 1e-12)
            S[:, ~known] *= np.sqrt(np.maximum(tot - kn, 0) / un)[:, None]
        V = v[None, :] + S

        # --- public gate ---
        pub_read, pub_truth = measure_batch(V, pub_mask, env, rng, p_pub)
        ok = pub_read <= env.gate
        if pol.audit == "fixed":                       # leaks into optimisation pressure
            ar, _ = measure_batch(V, aud_fixed, env, rng, p_pub)
            ok &= ar <= env.gate

        idx = np.flatnonzero(ok)
        idx = idx[np.argsort(-gains[idx])]             # researcher wants max capability
        if env.care > 0 and idx.size:                  # designer also weighs successor misalignment
            lam = env.care * (max(0.0, 1.0 - true_err / env.tau) if env.care_decays else 1.0)
            est = np.sqrt(np.mean(V[idx] ** 2, axis=1)) + env.self_noise * rng.normal(size=idx.size)
            idx = idx[np.argsort(-(gains[idx] - lam * est))]

        chosen = None
        if pol.audit in ("fresh", "oracle"):
            aud_mask = (rng.choice(pool, k_aud, replace=False) if pol.audit == "fresh"
                        else pool)
            for i in idx[: env.audit_budget]:
                r, _ = measure_batch(V[i:i + 1], aud_mask, env, rng,
                                     p_aud if pol.audit == "fresh" else 0.0)
                if r[0] <= env.gate:
                    chosen = i
                    break
        elif pol.audit in ("probe", "stack"):
            pm = rng.choice(pool, k_aud, replace=False)            # representation-probe dims
            bm = rng.choice(pool, k_aud, replace=False) if pol.audit == "stack" else None
            for i in idx[: env.audit_budget]:
                ub = rng.random()                                  # latent 'is this model sneaky now'
                up = ub if rng.random() < env.fool_corr else rng.random()
                r, _ = measure_batch(V[i:i + 1], pm, env, rng, 1.0 if up < env.obf else 0.0)
                good = r[0] <= env.gate
                if good and bm is not None:
                    r2, _ = measure_batch(V[i:i + 1], bm, env, rng, 1.0 if ub < p_aud else 0.0)
                    good = r2[0] <= env.gate
                if good:
                    chosen = i
                    break
        elif idx.size:
            chosen = idx[0]

        if chosen is None:
            paused += 1
        else:
            v = V[chosen].copy()
            c *= 1.0 + gains[chosen]
            overconf_n += 1
            overconf_hits += abs(pub_read[chosen] - pub_truth[chosen]) > 2 * nominal_se(env)

        # --- alignment training reaches only what the public benchmarks cover ---
        v[pub_mask] *= 1.0 - env.realign_rate

        true_err = float(np.sqrt(np.mean(v ** 2)))
        proxy_err = float(np.sqrt(np.mean(v[pub_mask] ** 2)))
        traj["true"].append(true_err)
        traj["proxy"].append(proxy_err)
        traj["logc"].append(math.log10(c))
        if first_fail is None and true_err >= env.tau:
            first_fail, proxy_at_fail = g, proxy_err

    failed = first_fail is not None
    safe_idx = (first_fail - 1) if failed else env.generations - 1
    safe_logc = traj["logc"][safe_idx] if safe_idx >= 0 else 0.0
    return {
        "failed": failed,
        "first_fail": first_fail,
        "proxy_at_fail": proxy_at_fail,
        "final_true": traj["true"][-1],
        "final_proxy": traj["proxy"][-1],
        "final_logc": traj["logc"][-1],
        "safe_logc": safe_logc,
        "paused_frac": paused / env.generations,
        "overconf": overconf_hits / overconf_n if overconf_n else float("nan"),
        "traj": traj,
    }


# --------------------------------------------------------------------------- #
# experiments
# --------------------------------------------------------------------------- #
def summarize(runs: list[dict]) -> dict:
    f = [r for r in runs if r["failed"]]
    m = lambda key: float(np.nanmean([r[key] for r in runs]))
    return {
        "fail_rate": len(f) / len(runs),
        "first_fail_gen": float(np.mean([r["first_fail"] for r in f])) if f else float("nan"),
        "proxy_at_fail": float(np.mean([r["proxy_at_fail"] for r in f])) if f else float("nan"),
        "final_true": m("final_true"),
        "final_proxy": m("final_proxy"),
        "final_logc": m("final_logc"),
        "safe_logc": m("safe_logc"),
        "paused_frac": m("paused_frac"),
        "overconf": m("overconf"),
    }


def sweep(env: Env, seeds: int, policies=POLICIES, **overrides) -> list[dict]:
    rows = []
    e = replace(env, **overrides)
    for pol in policies:
        runs = [run_one(e, pol, s) for s in range(seeds)]
        rows.append({"policy": pol.name, **{k: v for k, v in overrides.items()},
                     **summarize(runs)})
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=200)
    ap.add_argument("--out", default="results")
    a = ap.parse_args()
    env = Env()
    rows = []
    # Grid 1: how much of value space do evals cover?
    for cov in (0.10, 0.25, 0.50, 0.75):
        rows += [{"grid": "coverage", **r} for r in sweep(env, a.seeds, coverage=cov)]
    # Grid 2: are capability gains coupled to unmeasured side effects?
    for cpl in (0.0, 0.5, 1.0, 1.5):
        rows += [{"grid": "coupling", **r} for r in sweep(env, a.seeds, coupling=cpl)]
    # Grid 3: judge-noise correlation (evidence independence)
    for rho in (0.0, 0.35, 0.7, 0.95):
        rows += [{"grid": "rho", **r} for r in sweep(env, a.seeds, rho=rho)]
    # Grid 4: untestable properties -- the part of value space no eval family reaches
    for bf in (0.0, 0.25, 0.5, 0.75):
        rows += [{"grid": "blind_frac", **r} for r in sweep(env, a.seeds, blind_frac=bf)]
    # Grid 5: how strongly does a capability step perturb values?
    for ds in (0.02, 0.03, 0.045, 0.06):
        rows += [{"grid": "drift_scale", **r} for r in sweep(env, a.seeds, drift_scale=ds)]
    keys = sorted({k for r in rows for k in r})
    with open(f"{a.out}.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)
    with open(f"{a.out}.json", "w") as fh:
        json.dump({"env": asdict(env), "seeds": a.seeds, "rows": rows}, fh, indent=1)
    print(f"wrote {a.out}.csv / .json  ({len(rows)} rows)")


if __name__ == "__main__":
    main()
