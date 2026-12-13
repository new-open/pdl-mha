"""Shared utilities for the attention-head experiments.

All experiments use the same fine-tuned checkpoint, run on CPU in eval mode
with eager attention so that attention probabilities are returned exactly as
computed by the softmax (no fused/SDPA kernels).
"""
from __future__ import annotations

import json
import os
import random
from contextlib import contextmanager
from pathlib import Path

import numpy as np
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

MODEL_ID = "textattack/bert-base-uncased-SST-2"
MODEL_REVISION = "95f0f6f859b35c8ff0863ae3cd4e2dbc702c0ae2"
DATASET_ID = "nyu-mll/glue"
DATASET_REVISION = "bcdcba79d07bc864c1c254ccfcedcce55bcc9a8c"
DATASET_CONFIG = "sst2"
DATASET_SPLIT = "validation"  # SST-2 test labels are hidden, so we split validation
SPLIT_SEED = 0
CALIB_SIZE = 436  # first half of the shuffled validation split
NUM_LAYERS = 12
NUM_HEADS = 12
HEAD_DIM = 64
MAX_LEN = 128

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "docs" / "data"


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def load_model():
    torch.set_num_threads(max(1, (os.cpu_count() or 4) - 1))
    tok = AutoTokenizer.from_pretrained(MODEL_ID, revision=MODEL_REVISION)
    model = AutoModelForSequenceClassification.from_pretrained(
        MODEL_ID, revision=MODEL_REVISION, attn_implementation="eager"
    )
    model.eval()
    assert model.config.num_hidden_layers == NUM_LAYERS
    assert model.config.num_attention_heads == NUM_HEADS
    return tok, model


def load_splits():
    """Return (calibration, evaluation) lists of (sentence, label, original_index)."""
    from datasets import load_dataset

    ds = load_dataset(DATASET_ID, DATASET_CONFIG, split=DATASET_SPLIT, revision=DATASET_REVISION)
    idx = list(range(len(ds)))
    random.Random(SPLIT_SEED).shuffle(idx)
    rows = [(ds[i]["sentence"].strip(), int(ds[i]["label"]), i) for i in idx]
    return rows[:CALIB_SIZE], rows[CALIB_SIZE:]


class HeadMasker:
    """Functional head masking via a forward pre-hook on each layer's output
    projection (BertSelfOutput.dense). Zeroing the 64-dim slice of the
    concatenated context vector for head h is mathematically identical to
    multiplying that head's attention probabilities by 0 (the original
    `head_mask` argument). Parameters are NOT removed: this is functional
    masking, not structural pruning.
    """

    def __init__(self, model):
        self.model = model
        self.mask = torch.ones(NUM_LAYERS, NUM_HEADS)
        self.handles = []
        for layer_idx, layer in enumerate(model.bert.encoder.layer):
            dense = layer.attention.output.dense
            self.handles.append(dense.register_forward_pre_hook(self._hook(layer_idx)))

    def _hook(self, layer_idx):
        def fn(module, args):
            (x,) = args  # (batch, seq, 768)
            m = self.mask[layer_idx]
            if m.requires_grad or not torch.all(m == 1):
                b, s, _ = x.shape
                x = (x.view(b, s, NUM_HEADS, HEAD_DIM) * m.view(1, 1, NUM_HEADS, 1)).view(b, s, -1)
                return (x,)
            return None

        return fn

    def set(self, mask):
        self.mask = mask

    def reset(self):
        self.mask = torch.ones(NUM_LAYERS, NUM_HEADS)

    def remove(self):
        for h in self.handles:
            h.remove()


def batches(rows, tok, batch_size=64):
    rows = sorted(rows, key=lambda r: len(r[0]))  # less padding; order does not affect metrics
    for i in range(0, len(rows), batch_size):
        chunk = rows[i : i + batch_size]
        enc = tok(
            [r[0] for r in chunk],
            padding=True,
            truncation=True,
            max_length=MAX_LEN,
            return_tensors="pt",
        )
        labels = torch.tensor([r[1] for r in chunk])
        yield enc, labels


@torch.no_grad()
def evaluate(model, encoded):
    """Return (accuracy, mean cross-entropy) over pre-tokenized batches."""
    correct, loss_sum, n = 0, 0.0, 0
    for enc, labels in encoded:
        logits = model(**enc).logits
        loss_sum += torch.nn.functional.cross_entropy(logits, labels, reduction="sum").item()
        correct += (logits.argmax(-1) == labels).sum().item()
        n += len(labels)
    return correct / n, loss_sum / n


def head_stats(att: np.ndarray, special: np.ndarray) -> dict:
    """Descriptive statistics for one head's attention matrix.

    att: (n, n) row-stochastic matrix over real (non-padding) tokens.
    special: boolean (n,) marking [CLS]/[SEP].
    Every statistic is averaged over query rows.
    """
    n = att.shape[0]
    prev = np.mean([att[i, i - 1] for i in range(1, n)]) if n > 1 else 0.0
    nxt = np.mean([att[i, i + 1] for i in range(n - 1)]) if n > 1 else 0.0
    self_ = float(np.mean(np.diag(att)))
    spec = float(att[:, special].sum(axis=1).mean())
    p = np.clip(att, 1e-12, 1.0)
    ent = float((-(p * np.log(p)).sum(axis=1) / np.log(n)).mean()) if n > 1 else 0.0
    return {"prev": float(prev), "next": float(nxt), "self": self_, "special": spec, "entropy": ent}


def spearman(a, b) -> float:
    def rank(x):
        x = np.asarray(x, dtype=float)
        order = x.argsort()
        r = np.empty(len(x))
        r[order] = np.arange(len(x))
        # average ties
        for v in np.unique(x):
            sel = x == v
            if sel.sum() > 1:
                r[sel] = r[sel].mean()
        return r

    ra, rb = rank(a), rank(b)
    return float(np.corrcoef(ra, rb)[0, 1])


def write_json(name: str, obj) -> Path:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    path = DATA_DIR / name
    with open(path, "w") as f:
        json.dump(obj, f, separators=(",", ":"))
    return path


@contextmanager
def timer(label):
    import time

    t = time.time()
    yield
    print(f"[{label}] {time.time() - t:.1f}s")
