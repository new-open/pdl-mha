"""Experiment 1: extract real attention matrices for the Attention Head Explorer.

Outputs docs/data/explorer.json with, for each example sentence:
  tokens      actual WordPiece tokens from the tokenizer (incl. [CLS]/[SEP])
  attn        [layer][head][query][key] attention probabilities (rounded)
  stats       [layer][head] -> prev/next/self/special/entropy
  pred        model prediction and probability
"""
import numpy as np
import torch

from common import MODEL_ID, MODEL_REVISION, NUM_HEADS, NUM_LAYERS, head_stats, load_model, set_seed, timer, write_json

# Four sentences drawn verbatim from the SST-2 validation split plus two
# hand-written sentences chosen to contain a pronoun and a verb-object relation.
EXAMPLES = [
    {"text": "it 's a charming and often affecting journey .", "source": "SST-2 validation"},
    {"text": "unflinchingly bleak and desperate", "source": "SST-2 validation"},
    {"text": "the acting , costumes , music , cinematography and sound are all astounding given the production 's austere locales .", "source": "SST-2 validation"},
    {"text": "it 's slow -- very , very slow .", "source": "SST-2 validation"},
    {"text": "The director loved the actors because they made the film feel honest.", "source": "hand-written"},
    {"text": "Although the plot drags, the soundtrack rescues the movie.", "source": "hand-written"},
]
DECIMALS = 3


def main():
    set_seed(0)
    tok, model = load_model()
    out = {"model": MODEL_ID, "model_revision": MODEL_REVISION, "layers": NUM_LAYERS, "heads": NUM_HEADS, "examples": []}
    id2label = {0: "negative", 1: "positive"}
    with timer("extract"):
        for ex in EXAMPLES:
            enc = tok(ex["text"], return_tensors="pt")
            with torch.no_grad():
                o = model(**enc, output_attentions=True)
            att = torch.stack(o.attentions)[:, 0].numpy()  # (L, H, n, n)
            n = enc["input_ids"].shape[1]
            # --- validation: shapes and row normalisation ---
            assert att.shape == (NUM_LAYERS, NUM_HEADS, n, n), att.shape
            rows = att.sum(-1)
            assert np.allclose(rows, 1.0, atol=1e-5), f"rows not normalised: {rows.min()}..{rows.max()}"
            tokens = tok.convert_ids_to_tokens(enc["input_ids"][0])
            special = np.array([t in ("[CLS]", "[SEP]") for t in tokens])
            stats = [[head_stats(att[l, h], special) for h in range(NUM_HEADS)] for l in range(NUM_LAYERS)]
            probs = torch.softmax(o.logits, -1)[0]
            out["examples"].append(
                {
                    "text": ex["text"],
                    "source": ex["source"],
                    "tokens": tokens,
                    "pred": id2label[int(probs.argmax())],
                    "prob": round(float(probs.max()), 4),
                    "attn": np.round(att.astype(np.float64), DECIMALS).tolist(),
                    "stats": [[{k: round(v, 4) for k, v in s.items()} for s in row] for row in stats],
                }
            )
            print(f"{n:3d} tokens  pred={id2label[int(probs.argmax())]} ({probs.max():.3f})  {ex['text'][:50]}")
    p = write_json("explorer.json", out)
    print("wrote", p, f"{p.stat().st_size / 1e6:.2f} MB")


if __name__ == "__main__":
    main()
