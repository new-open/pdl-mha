"""Independent validation of the exported data and the masking mechanism.

Checks
  1. explorer.json: tensor shapes, row normalisation, tokens == tokenizer output,
     stats recomputed from the stored matrices.
  2. Masking: HeadMasker (zero context slice) is compared against an independent
     implementation that zeroes the attention probabilities inside the eager
     attention function. Logits must match.
  3. An all-ones mask must leave logits unchanged.
  4. pruning.json: 144 heads, orders are permutations, curves have the right k,
     and several curve points + the baseline are re-evaluated from scratch.
Exit code is non-zero if any check fails.
"""
import json
import sys

import numpy as np
import torch
import transformers.models.bert.modeling_bert as mb

from common import DATA_DIR, NUM_HEADS, NUM_LAYERS, HeadMasker, batches, evaluate, head_stats, load_model, load_splits

failures = []


def check(cond, msg):
    print(("PASS " if cond else "FAIL ") + msg)
    if not cond:
        failures.append(msg)


def main():
    tok, model = load_model()
    ex = json.load(open(DATA_DIR / "explorer.json"))
    pr = json.load(open(DATA_DIR / "pruning.json"))

    # ---------- 1. explorer data ----------
    for e in ex["examples"]:
        A = np.array(e["attn"])
        n = len(e["tokens"])
        check(A.shape == (NUM_LAYERS, NUM_HEADS, n, n), f"explorer shape {A.shape} for '{e['text'][:30]}'")
        check(np.abs(A.sum(-1) - 1).max() < 0.0005 * n + 1e-6, f"rows sum to 1 (+-rounding) max dev {np.abs(A.sum(-1)-1).max():.4f}")
        check(tok.convert_ids_to_tokens(tok(e["text"])["input_ids"]) == e["tokens"], "tokens match tokenizer")
        special = np.array([t in ("[CLS]", "[SEP]") for t in e["tokens"]])
        s = head_stats(A[3, 0], special)
        check(abs(s["special"] - e["stats"][3][0]["special"]) < 0.01, "stats recomputable from stored matrix")

    # ---------- 2/3. masking equivalence ----------
    calib, evals = load_splits()
    enc = tok([r[0] for r in evals[:16]], padding=True, return_tensors="pt")
    with torch.no_grad():
        ref = model(**enc).logits

    probe = torch.ones(NUM_LAYERS, NUM_HEADS)
    rng = np.random.RandomState(123)
    for idx in rng.choice(144, 40, replace=False):
        probe.view(-1)[idx] = 0

    # independent implementation: zero attention probabilities of masked heads
    orig = mb.eager_attention_forward
    for i, layer in enumerate(model.bert.encoder.layer):
        layer.attention.self._val_layer = i

    def patched(module, query, key, value, attention_mask, scaling=None, dropout=0.0, **kw):
        if scaling is None:
            scaling = query.size(-1) ** -0.5
        w = torch.matmul(query, key.transpose(2, 3)) * scaling
        if attention_mask is not None:
            w = w + attention_mask
        w = torch.softmax(w, -1) * probe[module._val_layer].view(1, -1, 1, 1)
        out = torch.matmul(w, value).transpose(1, 2).contiguous()
        return out, w

    mb.eager_attention_forward = patched
    with torch.no_grad():
        logits_prob_mask = model(**enc).logits
    mb.eager_attention_forward = orig

    masker = HeadMasker(model)
    masker.set(probe)
    with torch.no_grad():
        logits_hook = model(**enc).logits
    masker.set(torch.ones(NUM_LAYERS, NUM_HEADS))
    with torch.no_grad():
        logits_ones = model(**enc).logits
    masker.reset()
    check(torch.allclose(logits_hook, logits_prob_mask, atol=1e-4),
          f"hook masking == attention-prob masking (max diff {(logits_hook-logits_prob_mask).abs().max():.2e})")
    check(not torch.allclose(logits_hook, ref, atol=1e-3), "masking 40 heads actually changes logits")
    check(torch.allclose(logits_ones, ref, atol=1e-6), "all-ones mask leaves logits unchanged")

    # ---------- 4. pruning data ----------
    check(len(pr["heads"]) == 144, "144 heads in pruning.json")
    for name, order in pr["orders"].items():
        check(sorted(order) == list(range(144)), f"order '{name}' is a permutation")
    check(pr["meta"]["calib_size"] + pr["meta"]["eval_size"] == 872, "calib + eval = 872 (full validation split)")
    cal_ids = {r[2] for r in calib}
    check(not cal_ids & {r[2] for r in evals}, "calibration and evaluation subsets are disjoint")

    eval_enc = list(batches(evals, tok))
    acc, loss = evaluate(model, eval_enc)
    check(abs(acc - pr["baseline"]["eval_acc"]) < 1e-4, f"baseline eval acc reproduced ({acc:.4f})")

    for name, i in [("least", 5), ("most", 2), ("special", 5), ("random_2", 4), ("least", 9)]:
        pt = pr["curves"][name][i]
        m = torch.ones(144)
        m[pr["orders"][name][: pt["k"]]] = 0
        masker.set(m.view(NUM_LAYERS, NUM_HEADS))
        a, l = evaluate(model, eval_enc)
        check(abs(a - pt["acc"]) < 1e-4 and abs(l - pt["loss"]) < 1e-3,
              f"curve {name}@{pt['ratio']:.2f} reproduced acc {a:.4f} vs {pt['acc']}")
    masker.reset()

    print(f"\n{len(failures)} failure(s)")
    sys.exit(1 if failures else 0)


if __name__ == "__main__":
    main()
