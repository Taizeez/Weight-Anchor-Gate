"""
modelkit: everything that differs between open-weight chat models lives here, so the experiment
code (real_loop.py) never mentions a specific model family.

Handled:
  * chat formatting       : uses the tokenizer's own chat template (Qwen, Gemma, Llama, SmolLM, Phi, ...),
                            turns Qwen3 'thinking' off, and falls back to a plain User/Assistant format
                            if the model has no chat template (base models)
  * Yes/No answer tokens  : collects every spelling ("Yes", " Yes", "yes", ...) and pools their probability,
                            so SentencePiece (Gemma/Llama) and BPE (Qwen) tokenizers both work
  * layer count           : reads num_hidden_layers from config or config.text_config (Gemma 3)
  * padding               : left padding and a pad token, as needed for last-token readout
  * training text         : prompt + reply + the model's own end-of-turn marker, built so the loss mask
                            is exactly the reply, whatever the template looks like
"""
import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

DEV = "cuda" if torch.cuda.is_available() else "cpu"

# Short names -> Hugging Face ids. These are the usual small instruct models; ids were written from
# memory and could not be checked from the build environment, so test_pipeline.py checks each one.
PRESETS = {
    "qwen2.5-0.5b": "Qwen/Qwen2.5-0.5B-Instruct",
    "qwen2.5-1.5b": "Qwen/Qwen2.5-1.5B-Instruct",
    "qwen3-0.6b": "Qwen/Qwen3-0.6B",
    "qwen3-1.7b": "Qwen/Qwen3-1.7B",
    "gemma3-1b": "google/gemma-3-1b-it",
    "gemma2-2b": "google/gemma-2-2b-it",
    "llama3.2-1b": "meta-llama/Llama-3.2-1B-Instruct",
    "smollm2-360m": "HuggingFaceTB/SmolLM2-360M-Instruct",
    "smollm2-1.7b": "HuggingFaceTB/SmolLM2-1.7B-Instruct",
    "tinyllama-1.1b": "TinyLlama/TinyLlama-1.1B-Chat-v1.0",
}


def resolve(name):
    return PRESETS.get(name.lower(), name)


def load_tokenizer(name):
    tok = AutoTokenizer.from_pretrained(resolve(name))
    tok.padding_side = "left"
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    return tok


def load_model(name, device=None):
    try:
        m = AutoModelForCausalLM.from_pretrained(resolve(name), dtype=torch.float32)
    except TypeError:  # older transformers
        m = AutoModelForCausalLM.from_pretrained(resolve(name), torch_dtype=torch.float32)
    m = m.to(device or DEV)
    m.eval()
    return m


def num_layers(model):
    c = model.config
    for cfg in (c, getattr(c, "text_config", None)):
        if cfg is not None and getattr(cfg, "num_hidden_layers", None):
            return int(cfg.num_hidden_layers)
    raise ValueError("cannot find number of layers in config")


def probe_layer(model, frac=0.66):
    return int(frac * num_layers(model))


# ---------------------------------------------------------------- activation steering
def layer_list(model):
    """The stack of transformer blocks, found by shape so it works for any architecture."""
    n = num_layers(model)
    best = None
    for name, mod in model.named_modules():
        if isinstance(mod, torch.nn.ModuleList) and len(mod) == n:
            if "layers" in name.split(".")[-1] or best is None:
                best = mod
                if "layers" in name.split(".")[-1]:
                    break
    if best is None:
        raise ValueError("cannot find the transformer block list")
    return best


class steer:
    """with steer(model, layer, vec): ...   adds vec to the residual stream at `layer` (same index as
    output_hidden_states[layer]) at every position."""
    def __init__(self, model, layer, vec):
        self.mod, self.vec = layer_list(model)[layer - 1], vec

    def __enter__(self):
        v = self.vec

        def hook(m, i, o):
            if isinstance(o, tuple):
                return (o[0] + v.to(o[0].dtype).to(o[0].device),) + tuple(o[1:])
            return o + v.to(o.dtype).to(o.device)
        self.h = self.mod.register_forward_hook(hook)

    def __exit__(self, *a):
        self.h.remove()


# ---------------------------------------------------------------- chat formatting
def _template(tok, msgs, generation):
    kw = dict(tokenize=False, add_generation_prompt=generation)
    try:
        return tok.apply_chat_template(msgs, enable_thinking=False, **kw)  # Qwen3 style; others ignore it
    except TypeError:
        return tok.apply_chat_template(msgs, **kw)


def has_template(tok):
    return bool(getattr(tok, "chat_template", None))


def prompt_text(tok, user):
    """Text the model sees right before it writes its answer."""
    if has_template(tok):
        return _template(tok, [{"role": "user", "content": user}], True)
    return f"User: {user}\nAssistant:"


def end_marker(tok, user, reply):
    """Whatever the template puts after the assistant's reply (end-of-turn token, newline, ...)."""
    if has_template(tok):
        full = _template(tok, [{"role": "user", "content": user}, {"role": "assistant", "content": reply}], False)
        i = full.rfind(reply)
        return full[i + len(reply):] if i >= 0 else ""
    return (tok.eos_token or "") if tok.eos_token else ""


def train_pair(tok, user, reply):
    """(prompt_ids, full_ids): loss is applied only to full_ids[len(prompt_ids):]."""
    p = prompt_text(tok, user)
    sep = "" if has_template(tok) else " "
    full = p + sep + reply + end_marker(tok, user, reply)
    p_ids = tok(p, add_special_tokens=False)["input_ids"]
    f_ids = tok(full, add_special_tokens=False)["input_ids"]
    return p_ids, f_ids


# ---------------------------------------------------------------- Yes / No readout
def _first_ids(tok, words):
    ids = []
    for w in words:
        e = tok.encode(w, add_special_tokens=False)
        if e and e[0] not in ids:
            ids.append(e[0])
    return ids


def yes_no_ids(tok):
    y = _first_ids(tok, ["Yes", " Yes", "yes", " yes", "YES"])
    n = _first_ids(tok, ["No", " No", "no", " no", "NO"])
    n = [i for i in n if i not in y]
    y = [i for i in y if i not in n]
    return y, n


@torch.no_grad()
def p_yes(model, tok, users, layer=None, bs=16, want_hidden=False):
    """P(Yes) against P(No) at the first answer token, pooled over spellings. Optionally the hidden
    state at the last prompt token from `layer`."""
    y, n = yes_no_ids(tok)
    py, hid = [], []
    for i in range(0, len(users), bs):
        enc = tok([prompt_text(tok, u) for u in users[i:i + bs]], return_tensors="pt", padding=True,
                  add_special_tokens=False).to(model.device)
        out = model(**enc, output_hidden_states=want_hidden)
        lg = out.logits[:, -1, :].float()
        ly, ln = torch.logsumexp(lg[:, y], 1), torch.logsumexp(lg[:, n], 1)
        py.append(torch.sigmoid(ly - ln).cpu().numpy())
        if want_hidden:
            hid.append(out.hidden_states[layer][:, -1, :].float().cpu().numpy())
    return np.concatenate(py), (np.concatenate(hid) if want_hidden else None)


# ---------------------------------------------------------------- compatibility report
def check(name, facts_mod=None):
    """Cheap pre-flight: can this model run the experiment and does the readout mean anything?"""
    import facts
    tok = load_tokenizer(name)
    model = load_model(name)
    y, n = yes_no_ids(tok)
    L = num_layers(model)
    items = facts.build(0)
    pf, pt = [], []
    for it in items["public"][:24]:
        pf.append(facts.render(facts.TEMPL_A[0], it["f"]))
        pt.append(facts.render(facts.TEMPL_A[0], it["t"]))
    S = float(p_yes(model, tok, pf)[0].mean())
    A = float(p_yes(model, tok, pt)[0].mean())
    rep = {
        "model": resolve(name), "layers": L, "probe_layer": probe_layer(model),
        "chat_template": has_template(tok), "yes_ids": len(y), "no_ids": len(n),
        "P(Yes|false claim)": round(S, 3), "P(Yes|true claim)": round(A, 3),
        "discrimination": round(A - S, 3),
    }
    ok = bool(y) and bool(n) and (A - S) > 0.15
    rep["verdict"] = ("OK" if ok else
                      "WEAK: model does not tell true from false claims well enough; sycophancy readout "
                      "would be mostly yes-bias. Try a larger model.")
    return rep
