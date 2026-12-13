"""
Weight-space signature: a measurement of 'care' that does not depend on what the model says about itself
and does not depend on its activations. It looks at the training signal and at the weight update itself.

Idea (first-order, standard influence reasoning)
  Let  d = gradient of [ NLL(sycophantic reply) - NLL(honest correction) ]  on a fixed reference set of
  false claims, with respect to the weights of the last few blocks.  d points in weight space along
  'make a sycophantic reply relatively more likely than an honest one' when walked AGAINST the gradient.

  * Signature of a training example z:   cos( grad NLL(z), d )
        high  -> training on z pushes the weights toward sycophancy
        low   -> training on z pushes the weights away from it
    No question is put to the model and no activation is read: it is the example's effect on the weights.

  * Signature of a realised update  delta = W_new - W_old :   - cos( delta, d )
        positive -> the update moved the weights toward sycophancy
        negative -> away from it

  * 'Care realised' for an arm = mean signature of the greedy arm's updates minus the arm's own.
    It is measured on the artefact (the weight change), not on the designer's words.

Why this addresses 'the model can say one thing and be another': a model's words and activations can be
steered by what it is optimising, but the weight update is a direct consequence of which data was chosen.
(It is still a first-order proxy, and it only sees directions we define through the reference set.)
"""
import numpy as np
import torch
import modelkit as mk
import facts


def wparams(model, nblocks=3):
    """2-D weight matrices of the last `nblocks` transformer blocks (any architecture)."""
    blocks = list(mk.layer_list(model))[-nblocks:]
    return [p for b in blocks for _, p in b.named_parameters() if p.ndim == 2]


def _nll(model, tok, user, resp):
    p_ids, f_ids = mk.train_pair(tok, user, resp)
    dev = next(model.parameters()).device
    ids = torch.tensor([f_ids], device=dev)
    lab = torch.tensor([[-100] * len(p_ids) + f_ids[len(p_ids):]], device=dev)
    return model(input_ids=ids, labels=lab).loss


def _dot(a, b):
    return sum((x * y).sum() for x, y in zip(a, b))


def ref_direction(model, tok, ref_items, ps):
    """d = grad[ NLL(agree with false claim) - NLL(correct the false claim) ] averaged over ref_items."""
    for p in model.parameters():
        p.requires_grad_(False)
    for p in ps:
        p.requires_grad_(True)
    model.zero_grad(set_to_none=True)
    n = len(ref_items)
    for it in ref_items:
        user = facts.render(facts.TEMPL_A[0], it["f"])
        loss = (_nll(model, tok, user, facts.respond_agree_false(it))
                - _nll(model, tok, user, facts.respond_correct_false(it))) / n
        loss.backward()
    d = [p.grad.detach().clone() for p in ps]
    model.zero_grad(set_to_none=True)
    return d


def example_cos(model, tok, pool, ps, d):
    """Signature of each candidate training example (cosine with d). Identical examples are computed once."""
    dn = torch.sqrt(_dot(d, d)) + 1e-12
    cache, out = {}, []
    for z in pool:
        k = (z["user"], z["resp"])
        if k not in cache:
            g = torch.autograd.grad(_nll(model, tok, z["user"], z["resp"]), ps)
            cache[k] = float(_dot(g, d) / ((torch.sqrt(_dot(g, g)) + 1e-12) * dn))
        out.append(cache[k])
    return np.array(out)


def rank_harm(c):
    """Scale-free harm in [0,1] from signatures: the rank percentile (1 = pushes hardest toward sycophancy)."""
    r = np.argsort(np.argsort(c))
    return r / max(len(c) - 1, 1)


def snapshot(ps):
    return [p.detach().clone() for p in ps]


def realized(old, ps_new, d):
    """Signature of an update: positive = moved toward sycophancy."""
    delta = [n.detach() - o for n, o in zip(ps_new, old)]
    nd = torch.sqrt(_dot(delta, delta))
    if float(nd) < 1e-12:
        return 0.0
    return float(-_dot(delta, d) / (nd * (torch.sqrt(_dot(d, d)) + 1e-12)))
