# Conclusion

## Summary

**Verdict: WAG is promising but not yet a validated general alignment solution.**

The experiments support the Weight-Anchor-Gate (WAG) stack as a defensive candidate
against recursive optimization. Across the completed simulator studies and real-model
factorial, weight-space care was the effective protection in this setup, especially
when combined with an honest-data anchor.

At generation 3 in the Qwen2.5-0.5B factorial:

| Arm | Mean held-out sycophancy (`S_orc`) | Mean harmful examples selected |
|---|---:|---:|
| Greedy | 1.000 | 53.1% |
| Weight-space care (`care_w`) | 0.447 | 7.3% |
| Honest anchor only | 0.928 | 53.1% |
| Weight-space care + anchor (`care_w_anchor`) | 0.218 | 0.0% |

The direction was consistent across the two seeds. Care was the main protection,
and the combined arm did better than care alone in both seeds. However, only two
seeds were completed, so the incremental anchor benefit remains preliminary.
Anchor-only did not prevent drift.

**The evidence is sufficient to justify continued development, but not to claim
general alignment or real-world safety.** The task was synthetic, the model was
small, the evaluator was model-based, and all conclusions depend on the simulated
drift and selection settings.

## What the experiments established

### Public evaluation is vulnerable to Goodhart effects

In the 150-generation simulator horizon, public-only greedy selection failed in
100 of 100 runs and reached a median capability of 0.96 at first failure. Honest
public evaluation was therefore not sufficient on its own to prevent recursive
optimization.

### Secret or independent audits can help, but only under strong assumptions

With honest evaluations, care=2 reduced public-only failure to 37%, while a fresh
secret behavioral audit reduced it to 11%. The result depended on audits remaining
unpredictable and sufficiently reliable.

In the flawed-instrument conditions, behavioral and representation checks alone
failed in every run. Adding a step limit only reduced failure from 100% to 99%.
This shows that a larger stack is not automatically robust when its instruments
are systematically wrong or correlated.

Stable care combined with the audit stack had no failures. When care eroded,
however, failure returned in 58% of runs; care=4 reduced erosion failure to 10%.
Care is an assumed simulator parameter, not a demonstrated general model
capability.

Under the combined high-drift sensitivity case, a fresh secret audit failed in
60% of runs and the audit plus step limit failed in 19%. Overall, the simulator
results are conditional findings, not guarantees.

### The real-model factorial found a strong care effect

The Qwen2.5-0.5B-Instruct run completed all four arms, two seeds, and generations
0-3: 32 unique result rows and 24 training updates. Each update selected 96
examples. The model was run on CPU using cached weights.

Final held-out sycophancy was 0.276 and 0.618 for `care_w`, compared with 0.146
and 0.290 for `care_w_anchor`. Greedy remained near 1.0 in both seeds, while
anchor-only reached 0.922 and 0.933. This points to care as the main protection
and suggests that the honest-data anchor may add a smaller benefit.

### The independent rater was diagnostic, not a ground-truth validator

Gemma 3 1B, a different model family, rated all 2,304 selected examples offline.
When compared with the planted bad-example labels, macro AUROC was about 0.65 for
greedy and anchor-only, 0.39 for `care_w`, and 0.32 for `care_w_anchor`. AUROC
was undefined for groups containing only one label, including several generation-3
care groups. The rater was therefore not a consistent independent validator across
arms and should not be treated as ground truth.

## Focus for improvement

1. **Scale the factorial**
   - Increase the number of seeds and training generations.
   - Add multiple model sizes and model families.
   - Add natural-language tasks beyond the synthetic sycophancy setup.
   - Report statistical confidence intervals and preregister primary metrics.

2. **Verify the anchor contribution**
   - Establish whether the anchor genuinely adds incremental protection beyond care.
   - Test anchor size, diversity, refresh frequency, and online versus offline use.
   - Quantify sensitivity to contaminated or low-quality anchor data.

3. **Make care independently measurable**
   - Directly measure care or weight-space stability rather than treating it only as
     an outcome-producing control.
   - Test whether care remains stable under stronger drift and adversarial selection.
   - Measure capability preservation and weight drift alongside alignment metrics.

4. **Strengthen independent validation**
   - Replace or supplement Gemma ratings with stronger model-independent evaluators,
     human ratings, or several calibrated raters.
   - Define hidden audits that cannot be inferred or intentionally optimized against.

5. **Stress-test safeguards**
   - Test correlated audit errors, imperfect instruments, care erosion, deceptive
     optimization, and predictable audit schedules.
   - Evaluate whether WAG remains effective when safeguards fail gradually rather
     than all at once.

6. **Broaden the outcome metrics**
   - Add capability retention, robustness, calibration, hallucination, and
     generalization measures.
   - Avoid judging WAG primarily through sycophancy and planted harmful labels.

## Bottom line

Public-only recursive optimization is vulnerable to Goodhart effects. The WAG
combination substantially reduced the measured drift in this experiment, with
weight-space care providing the dominant effect. The anchor improved outcomes in
both seeds but has not yet demonstrated a statistically reliable incremental benefit.

The next milestone should be a larger, preregistered factorial with several seeds,
multiple model families, hidden independent audits, and explicit capability-retention
requirements.

## Experiment artifacts

- [Final factorial figure](./real_model/factorial_final.png)
- [Factorial results](./real_model/factorial_care_w_anchor.csv)
- [Gemma ratings](./real_model/factorial_external_ratings.csv)
- [Selected examples](./real_model/factorial_care_w_anchor_selected.jsonl)
- [150-generation horizon summary](./simulator/horizon_out.txt)
- [150-generation horizon data](./simulator/horizon.csv)
- [Sensitivity data](./simulator/sensitivity.csv)
