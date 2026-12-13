# Inside Multi-Head Attention — Which Heads Really Matter?

An interactive article (≤ 1,200 words) about what BERT's attention heads attend to and which of them a fine-tuned model actually needs. Every number and heatmap on the page comes from the scripts in `experiments/`.

```
docs/                 ← the website (GitHub Pages serves this folder)
  index.html
  css/style.css
  js/app.js           ← all interactive figures (vanilla JS + SVG/canvas, no dependencies)
  data/explorer.json  ← real attention matrices for 6 sentences (Figure 1)
  data/pruning.json   ← head importance + masking curves (Figures 2, 3)
  wordcount.txt
experiments/
  common.py           ← model/dataset loading, functional head masker, statistics
  extract_attention.py← Experiment 1
  prune_heads.py      ← Experiment 2 + optional scatter experiment
  validate.py         ← independent checks of data and masking
  word_count.py
  run_all.sh
requirements.txt      ← pinned versions
DECISIONS.md          ← implementation decisions and AI-assisted corrections
```

## Reproduce the data

```bash
uv venv --python 3.12 .venv            # or python3.12 -m venv .venv
uv pip install --python .venv/bin/python -r requirements.txt
./experiments/run_all.sh               # CPU only, about 5 minutes on an Apple M-series laptop
```

`run_all.sh` regenerates both JSON files and then runs `validate.py`, which exits non-zero if any check fails.

## View locally

```bash
cd docs && python3 -m http.server 8000   # open http://localhost:8000
```

The page loads JSON with `fetch`, so opening `index.html` directly from disk will not work in most browsers.

## Deploy with GitHub Pages

1. Create a public GitHub repository and push this folder:
   ```bash
   git remote add origin https://github.com/new-open/pdl-mha.git
   git push -u origin main
   ```
2. On GitHub, open **Settings → Pages**.
3. Under **Build and deployment → Source**, choose **Deploy from a branch**.
4. Choose branch **main** and folder **/docs**, then click **Save**.
5. After about a minute the site is live at `https://new-open.github.io/pdl-mha/`.

`docs/.nojekyll` is included so GitHub serves the files as they are, without running Jekyll.

## Experimental setup

| Item | Value |
|---|---|
| Model | `textattack/bert-base-uncased-SST-2` @ `95f0f6f859b35c8ff0863ae3cd4e2dbc702c0ae2` |
| Attention | `attn_implementation="eager"`, `model.eval()`, CPU, fp32 |
| Data | GLUE SST-2 (`nyu-mll/glue`, config `sst2`) @ `bcdcba79d07bc864c1c254ccfcedcce55bcc9a8c`, **validation** split (872 sentences; test labels are hidden) |
| Split | validation shuffled with seed 0 → first 436 = calibration, last 436 = evaluation (disjoint) |
| Head importance | Michel et al. (2019) gradient score: \|∂L/∂ξ_h\| for a gate ξ_h = 1 on each head, averaged over calibration batches of 8 |
| Masking ratios | 0 %, 10 %, …, 90 % of 144 heads (k = round(144·r)) |
| Strategies | random (seeds 0–2), least-important first, most-important first, highest [CLS]/[SEP] attention first |
| Masking | functional: the head's 64-dim slice of the context vector is zeroed before the output projection, which is identical to zeroing its attention probabilities (checked in `validate.py`) |
| Explorer sentences | 4 verbatim SST-2 validation sentences + 2 hand-written sentences |

## Validation performed (`validate.py`)

- attention tensors have shape (12, 12, n, n), and every row sums to 1 (up to the 3-decimal rounding used for export)
- the stored tokens equal the tokenizer output, and the statistics can be recomputed from the stored matrices
- the hook-based masker matches an independent implementation that zeroes attention probabilities inside the eager attention function (identical logits)
- an all-ones mask leaves the logits unchanged
- every masking order is a permutation of the 144 heads, and the calibration and evaluation sets are disjoint
- the baseline accuracy and several curve points are recomputed from scratch and match the JSON

## Limitations

- Masking is **functional**. No parameters are removed and no speed or memory is measured, so the article makes no efficiency claims about this model.
- The importance ranking is computed once on the intact model, as in Michel et al.'s static ordering. Iterative re-estimation after each removal, or fine-tuning after pruning, would likely retain more accuracy.
- Because of time limits, importance uses the gradient score rather than 144 single-head ablations, random masking uses only 3 seeds, and ratios are in 10 % steps.
- A single checkpoint and a single binary task are used. Results may not transfer to other tasks or models.
- 436 evaluation sentences give roughly ±2 percentage points of sampling error on accuracy near 90 %.
- Attention statistics are descriptive. A head that looks syntactic in one sentence is not proven to perform syntax.
- BERT's `[CLS]`/`[SEP]` attention is related to, but not the same as, the BOS attention sink studied in decoder-only LLMs.
