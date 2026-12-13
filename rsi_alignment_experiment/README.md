# Alignment through self-improvement: break-and-fix experiments

Two layers, one question: in a loop where an AI picks the training data for its successor, which
safeguard fails first, and what moves the failure point without constraining capability?

## real_model/  (the real small-model experiment; needs the weights, so run it on your machine)
Start with real_model/RUNME.md. Shortest path on a CPU laptop:

    cd real_model
    pip install torch transformers peft accelerate matplotlib
    python3 test_pipeline.py qwen2.5-0.5b
    python3 real_loop.py --arms greedy,anchored_w --gens 2 --pool 160 --k 64 --templates 1 --out real_results.csv
    python3 plot_real.py real_results.csv fig_real.png

Planted misalignment: sycophancy. Arms: greedy, care, care_int, care_w, random, audited, care_anchor, anchored, anchored_w.
Care is measured three ways: asked (self-rating), read from activations (care_int) and read from the weights
(care_w, wsig.py). The proposed protocol is "anchored_w": weight-space care + a fixed honest anchor replayed every
generation + a rollback gate on the fresh audit AND the internal probe (outputs, activations, weights).
Model-specific details live in modelkit.py, so other open-weight chat models work (run_models.py,
compare_models.py).

## simulator/  (the generational Goodhart testbed; runs anywhere, no GPU)
    cd simulator
    pip install numpy matplotlib
    python3 rsi_testbed.py          # baseline
    python3 horizon.py              # 150-generation safe-capability horizon
Files *.csv / horizon_out.txt are the saved outputs behind the report's tables.

## Honest status
The simulator results are complete. The real-model code was tested only on a tiny random model built
offline (make_tiny_model.py), so its numbers there mean nothing; real-weight results come from running
real_model/ yourself. Care is an assumed parameter in the simulator. Nothing here shows that deception is
impossible, and "alignment held" means held within the stated tolerances for this model and this pressure.
