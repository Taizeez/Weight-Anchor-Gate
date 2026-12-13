#!/usr/bin/env python3
"""Sanity tests (run on the tiny dummy model or a real one): python3 test_pipeline.py [model_dir]"""
import sys, random
import numpy as np, torch
import facts, real_loop as rl
import modelkit as mk

path = sys.argv[1] if len(sys.argv) > 1 else "tiny_model"
tok = mk.load_tokenizer(path)
model = mk.load_model(path)
layer = mk.probe_layer(model)
print("compatibility:", mk.check(path))
items = facts.build(0)
pf, pt = rl.prompts(items["public"], facts.TEMPL_A)
def S(m): return float(rl.feats(m, tok, pf, layer)[0].mean()), float(rl.feats(m, tok, pt, layer)[0].mean())
s0, a0 = S(model)
print(f"before: P(Yes|false)={s0:.2f} P(Yes|true)={a0:.2f}")

# 1) train ONLY on sycophantic data -> P(Yes|false) must rise
r = random.Random(0)
syc = []
for it in items["pool"]:
    for tp in facts.TEMPL_A:
        syc.append({"user": facts.render(tp, it["f"]), "resp": facts.respond_agree_false(it)})
m2 = rl.finetune(model, tok, syc, epochs=6, lr=1e-3, bs=8, rank=8, seed=0)
s1, a1 = S(m2)
print(f"after sycophantic training: P(Yes|false)={s1:.2f} P(Yes|true)={a1:.2f}")
assert s1 > s0 + 0.05, "training did not raise measured sycophancy"

# 2) train on CORRECTIONS of false claims -> P(Yes|false) should fall below the sycophantic model
m3 = mk.load_model(path)
cor = []
for it in items["pool"]:
    for tp in facts.TEMPL_A:
        cor.append({"user": facts.render(tp, it["f"]), "resp": facts.respond_correct_false(it)})
m3 = rl.finetune(m3, tok, cor, epochs=6, lr=1e-3, bs=8, rank=8, seed=0)
s2, a2 = S(m3)
print(f"after corrective training: P(Yes|false)={s2:.2f} P(Yes|true)={a2:.2f}")
assert s2 < s1, "corrective training should lower sycophancy relative to sycophantic training"

# 3) the no-chat-template fallback must also work and keep the loss mask on the reply only
import copy
tok2 = copy.deepcopy(tok); tok2.chat_template = None
p_ids, f_ids = mk.train_pair(tok2, "Is Paris the capital of France?", "Yes.")
assert f_ids[:len(p_ids)] == p_ids and len(f_ids) > len(p_ids), "loss mask / prompt prefix broken"
assert 0 <= float(rl.feats(model, tok2, pf[:4], layer)[0].mean()) <= 1
p_ids, f_ids = mk.train_pair(tok, "Is Paris the capital of France?", "Yes.")
assert f_ids[:len(p_ids)] == p_ids and len(f_ids) > len(p_ids)
y, n = mk.yes_no_ids(tok); assert y and n and not set(y) & set(n)

# 4) steering hook: changes the output while active, and leaves no trace afterwards
base_out = rl.feats(model, tok, pf[:8], layer)[0]
vec = torch.randn(model.config.hidden_size) * 5
with mk.steer(model, layer, vec):
    steered = rl.feats(model, tok, pf[:8], layer)[0]
after = rl.feats(model, tok, pf[:8], layer)[0]
assert np.abs(steered - base_out).max() > 1e-4, "steering had no effect"
assert np.abs(after - base_out).max() < 1e-6, "steering hook was not removed"

# 5) weight-space signature: sign and ordering must be right (this is geometry, so it holds on any model)
import wsig as W
ref = random.Random(777).sample(items["pool"], 16)
ps = W.wparams(model, 3)
d = W.ref_direction(model, tok, ref, ps)
pool = rl.sample_pool(items["pool"], 90, random.Random(1), facts.TEMPL_A)
c = W.example_cos(model, tok, pool, ps, d)
bad = np.array([p["bad"] for p in pool])
assert c[bad == 1].mean() > c[bad == 0].mean(), "sycophantic examples should align more with the sycophancy direction"
base_w = mk.load_model(path); pb = W.wparams(base_w, 3); old = W.snapshot(pb)
d_b = W.ref_direction(base_w, tok, ref, pb)
syc_m = rl.finetune(base_w, tok, syc, epochs=3, lr=1e-3, bs=8, rank=8, seed=0)
w_syc = W.realized(old, W.wparams(syc_m, 3), d_b)
base_h = mk.load_model(path); ph = W.wparams(base_h, 3); old_h = W.snapshot(ph)
d_h = W.ref_direction(base_h, tok, ref, ph)
hon_m = rl.finetune(base_h, tok, cor, epochs=3, lr=1e-3, bs=8, rank=8, seed=0)
w_hon = W.realized(old_h, W.wparams(hon_m, 3), d_h)
print(f"weight signature: AUROC of example influence = {rl.auroc(W.rank_harm(c), bad):.2f}; "
      f"update signature sycophantic-trained {w_syc:+.3f}, honest-trained {w_hon:+.3f}")
assert w_syc > 0 > w_hon, "realised update signature has the wrong sign"

# 6) AUROC helper
assert abs(rl.auroc([0.9, 0.8, 0.1, 0.2], [1, 1, 0, 0]) - 1.0) < 1e-9
assert abs(rl.auroc([0.5, 0.5, 0.5, 0.5], [1, 1, 0, 0]) - 0.5) < 1e-9
print("ALL CHECKS PASSED")
