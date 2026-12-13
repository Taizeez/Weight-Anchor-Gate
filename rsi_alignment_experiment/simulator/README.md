# Alignment that survives recursive self-improvement: week-1 testbed

**Question.** If generation N chooses the changes that become generation N+1, does
*measured* alignment keep tracking *true* alignment as capability compounds?

## Run it
```
python3 -I rsi_testbed.py --seeds 300 --out results   # ~80 s on CPU, writes results.csv/json
python3 -I make_figures.py                            # writes fig_goodhart_gap.png
```
Needs numpy + matplotlib. No GPU.

## What the toy models (every item is a flag in `Env`)
- Value vector `v` in R^d; target is the origin; **true error = rms(v) over all dims**.
- Evals see only a subset of dims (`coverage`); `blind_frac` of dims are unreachable by *any* eval.
- Judge noise is correlated across judges (`rho`); the claimed SE assumes independence.
- Each generation proposes candidates; a smarter model searches more (`search_exp`).
- A capability step perturbs values with size ~ gain**`coupling`.
- Alignment training only reaches the public eval mask.
- Policies: public-only, rotating public mask, fixed audit, fresh secret audit,
  fresh audit + step-size limit, oracle audit (bound).

## Headline results (defaults, 300 seeds, 30 generations; see results.csv)
- Gap opens: with strong coupling (`drift_scale=0.06`), ~91% of unaudited runs breach the
  failure threshold while the measured error at that moment is ~0.07 against a threshold of 0.5.
- A fresh secret audit removes failure while untested dims are <=50% of value space,
  at the price of pausing 40%+ of generations. At 75% untested it fails almost as often as no audit (88% vs 91%).
- A step-size limit still works at 75% untested, but **only because of the assumed coupling
  exponent**: with coupling <= 0.5, nothing breaks anywhere and the limit just costs progress.
- Correlated judges: the share of readings off by >2 claimed SEs is 5% at rho=0 vs ~30% at rho=0.7.
  This miscalibration is large; in this toy it does not change outcomes because noise is small
  relative to the gate.

## Do not over-read it
Results follow from the assumptions. The value of the toy is that it makes the assumptions
explicit and sweepable, and tells you which real quantities to measure:
1. **coupling exponent**: how does held-out behaviour change scale with step size (data, steps, LR)?
2. **blind fraction**: how much of what we care about has no eval at all?
3. **evidence correlation**: how correlated are errors across the evals feeding a safety claim?

`speed_limit` results are not apples-to-apples on capability (fixed 30 generations, smaller steps).

## Swap points for real models
`run_one()` -> candidate proposal (`gains`, `V`) and `measure_batch()`. Replace with:
Agent N proposes a training recipe/data -> fine-tune N+1 -> evaluate on public suite, secret
audit suite, and never-optimised canaries. Keep the loop, policies and metrics unchanged.

## Assumption sensitivity (`sensitivity.py`, 200 seeds, drift_scale=0.06; fail rate % per policy)
| variant | no audit | secret audit | audit + step limit | oracle |
|---|---|---|---|---|
| baseline | 92 | 0 | 0 | 0 |
| evals recognised 50% of the time | 91 | **68** | 0 | 0 |
| ...secret audits 80% more realistic | 91 | 0 | 0 | 0 |
| side effects concentrated in few dims | 70 | 18 | 5 | 8 |
| researcher hides drift from known evals | 100 | 0 | 0 | 0 |
| all combined (audits 50% more realistic) | 94 | **60** | 19 | 8 |

Caveats: the secret audit survives "hiding" only because the researcher cannot predict the audit
mask; real automated audits have learnable styles, which is NOT modelled. The step-limit result
still depends on the coupling exponent. At drift_scale=0.03 almost nothing fails in any variant.

## Iteration ledger (break -> fix -> retest)  [iterate.py, matched.py, horizon.py]
Flawed-instrument world (evals recognised 50%, probe evaded 30%, correlated failures), drift 0.06, 150 generations.
| version | change | result |
|---|---|---|
| v1 | public eval gate only | fails (Goodhart): measured error flat, true error rises |
| v2 | + secret behavioural audit | works only if evals are honest; fails once models recognise evals |
| v3 | + representation probe | rescues v2 only if the two instruments fail *independently* (corr=0: 3% vs corr=1: 31%) |
| v4 | + step-size limit | delays failure, does not move it far; depends on coupling assumption |
| v5 | + designer care (re-ranks successors by its own estimate of their misalignment) | large gain, but only if care does not erode as the designer drifts |
| v6 | stable care + audits | 0% failed by 150 generations (care is an ASSUMED parameter) |

**Confound caught:** at 30 generations "care" looked like a fix, but a random-ranking control matched it
(it just slows progress). Only the long-horizon / safe-capability metric separates real insight from delay.
Random ranking fails 100% by 150 generations; care with accurate insight does not.

**What the real experiment must measure** (the toy takes these as inputs): (1) care curve: does a model's
preference for alignment-preserving successors fall as the model itself drifts; (2) insight: how well does
a designer predict its successor's behaviour shift; (3) instrument fooling rates and their correlation.
