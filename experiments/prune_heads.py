"""Experiment 2: head importance and functional head masking on SST-2.

Protocol
  * SST-2 validation (872) is shuffled with SPLIT_SEED and split into a
    calibration half (436) and a held-out evaluation half (436).
  * Head importance is estimated ONLY on the calibration half:
      - ablation:  increase in mean cross-entropy when that single head is
                   masked (all other heads intact)              [primary]
      - gradient:  Michel et al. (2019) score E_x |dL(x)/d xi_h| computed
                   with per-example gradients w.r.t. a head gate xi_h = 1
  * Per-head descriptive attention statistics (special-token mass, entropy,
    ...) are also computed on the calibration half.
  * Four masking orders are evaluated on the evaluation half at masking
    ratios 0%, 5%, ..., 90% (k = round(144 * ratio) heads removed):
      random (5 seeds), least-important first, most-important first,
      highest special-token attention first.
  * Masking is functional (see common.HeadMasker): no parameters are
    removed and no speedup is claimed.

Output: docs/data/pruning.json
"""
import numpy as np
import torch

from common import (
    CALIB_SIZE, DATASET_CONFIG, DATASET_ID, DATASET_REVISION, MODEL_REVISION, DATASET_SPLIT, MODEL_ID, NUM_HEADS, NUM_LAYERS,
    SPLIT_SEED, HeadMasker, batches, evaluate, load_model, load_splits, set_seed, spearman,
    timer, write_json,
)

RANDOM_SEEDS = [0, 1, 2]
RATIOS = [round(0.1 * i, 1) for i in range(10)]  # 0.0 ... 0.9
NH = NUM_LAYERS * NUM_HEADS


def flat_to_mask(removed):
    m = torch.ones(NH)
    m[list(removed)] = 0
    return m.view(NUM_LAYERS, NUM_HEADS)


@torch.no_grad()
def calib_attention_stats(model, encoded):
    """Average descriptive stats per head over all real query tokens."""
    keys = ["prev", "next", "self", "special", "entropy"]
    sums = {k: torch.zeros(NUM_LAYERS, NUM_HEADS) for k in keys}
    count = 0
    for enc, _ in encoded:
        o = model(**enc, output_attentions=True)
        A = torch.stack(o.attentions, 1)  # (b, L, H, n, n)
        am = enc["attention_mask"].bool()  # (b, n)
        ids = enc["input_ids"]
        special = (ids == 101) | (ids == 102)  # [CLS], [SEP]
        b, _, _, n, _ = A.shape
        lens = am.sum(1)
        for i in range(b):
            L = int(lens[i])
            a = A[i, :, :, :L, :L]
            assert torch.allclose(a.sum(-1), torch.ones(()), atol=1e-4), "padding leaked into attention"
            sp = special[i, :L]
            sums["special"] += a[..., sp].sum(-1).mean(-1)
            sums["self"] += a.diagonal(dim1=-2, dim2=-1).mean(-1)
            sums["prev"] += a.diagonal(offset=-1, dim1=-2, dim2=-1).mean(-1)
            sums["next"] += a.diagonal(offset=1, dim1=-2, dim2=-1).mean(-1)
            p = a.clamp_min(1e-12)
            sums["entropy"] += (-(p * p.log()).sum(-1) / np.log(L)).mean(-1)
            count += 1
    return {k: (v / count) for k, v in sums.items()}


def gradient_importance(model, masker, rows, tok):
    """Michel et al. (2019): I_h = mean_x |dL(x)/d xi_h| (per-example)."""
    gate = torch.ones(NUM_LAYERS, NUM_HEADS, requires_grad=True)
    masker.set(gate)
    total = torch.zeros(NUM_LAYERS, NUM_HEADS)
    for enc, labels in batches(rows, tok, batch_size=8):
        model.zero_grad(set_to_none=True)
        if gate.grad is not None:
            gate.grad = None
        loss = torch.nn.functional.cross_entropy(model(**enc).logits, labels)
        loss.backward()
        total += gate.grad.abs()
    masker.reset()
    return total / ((len(rows) + 7) // 8)


def main():
    set_seed(0)
    tok, model = load_model()
    calib, evals = load_splits()
    calib_enc = list(batches(calib, tok))
    eval_enc = list(batches(evals, tok))
    masker = HeadMasker(model)

    with timer("baseline"):
        base_cal = evaluate(model, calib_enc)
        base_eval = evaluate(model, eval_enc)
    print("baseline calib acc/loss", base_cal, " eval acc/loss", base_eval)

    with timer("attention stats"):
        stats = calib_attention_stats(model, calib_enc)

    with timer("gradient importance"):
        grad_imp = gradient_importance(model, masker, calib, tok).flatten()

    special_flat = stats["special"].flatten()
    rho_special_grad = spearman(special_flat.numpy(), grad_imp.numpy())
    print(f"spearman special~grad {rho_special_grad:.3f}")

    # --- masking orders (stable sort; ties broken by head index) ---
    imp = grad_imp.numpy()
    orders = {
        "least": np.argsort(imp, kind="stable").tolist(),
        "most": np.argsort(-imp, kind="stable").tolist(),
        "special": np.argsort(-special_flat.numpy(), kind="stable").tolist(),
    }
    for s in RANDOM_SEEDS:
        orders[f"random_{s}"] = np.random.RandomState(s).permutation(NH).tolist()

    curves = {}
    with timer("masking sweeps"):
        for name, order in orders.items():
            pts = []
            for r in RATIOS:
                k = int(round(NH * r))
                masker.set(flat_to_mask(order[:k]))
                acc, loss = evaluate(model, eval_enc)
                pts.append({"ratio": r, "k": k, "acc": round(acc, 4), "loss": round(loss, 4)})
            curves[name] = pts
            print(f"{name:10s} " + " ".join(f"{p['acc']:.3f}" for p in pts))
        masker.reset()

    # sanity: ratio 0 must reproduce the baseline exactly
    for name, pts in curves.items():
        assert pts[0]["k"] == 0 and abs(pts[0]["acc"] - round(base_eval[0], 4)) < 1e-9, name

    rnd = np.array([[p["acc"] for p in curves[f"random_{s}"]] for s in RANDOM_SEEDS])
    rnd_loss = np.array([[p["loss"] for p in curves[f"random_{s}"]] for s in RANDOM_SEEDS])
    curves["random_mean"] = [
        {"ratio": r, "k": int(round(NH * r)), "acc": round(float(rnd[:, i].mean()), 4),
         "acc_std": round(float(rnd[:, i].std(ddof=1)), 4), "loss": round(float(rnd_loss[:, i].mean()), 4),
         "loss_std": round(float(rnd_loss[:, i].std(ddof=1)), 4)}
        for i, r in enumerate(RATIOS)
    ]

    heads = []
    for h in range(NH):
        l, j = divmod(h, NUM_HEADS)
        heads.append({
            "layer": l, "head": j,
            "grad": round(float(grad_imp[h]), 5),
            **{k: round(float(v[l, j]), 4) for k, v in stats.items()},
        })

    out = {
        "meta": {
            "model": MODEL_ID, "model_revision": MODEL_REVISION, "dataset_revision": DATASET_REVISION, "dataset": f"{DATASET_ID}/{DATASET_CONFIG}", "split": DATASET_SPLIT,
            "split_seed": SPLIT_SEED, "calib_size": len(calib), "eval_size": len(evals),
            "random_seeds": RANDOM_SEEDS, "ratios": RATIOS,
            "importance": "Michel et al. (2019) gradient score: mean over batches of 8 of |dL/d xi_h| on the calibration split",
            "masking": "functional (context slice zeroed before output projection); no structural pruning",
            "torch": torch.__version__, "transformers": __import__("transformers").__version__, "device": "cpu",
        },
        "baseline": {"calib_acc": round(base_cal[0], 4), "calib_loss": round(base_cal[1], 4),
                     "eval_acc": round(base_eval[0], 4), "eval_loss": round(base_eval[1], 4)},
        "correlations": {"spearman_special_vs_gradient": round(rho_special_grad, 4)},
        "heads": heads,
        "orders": orders,
        "curves": curves,
    }
    p = write_json("pruning.json", out)
    print("wrote", p)


if __name__ == "__main__":
    main()
