# Implementation decisions and AI-assisted corrections

This log records the decisions made while building the project, including every correction made while working with an AI assistant (Claude Code). It is the raw material for the AI Collaboration Report.

## Decisions

| # | Decision | Reason |
|---|---|---|
| D1 | Plain HTML/CSS/JS served from `/docs`, with no build step and no JS libraries | GitHub Pages can serve it directly, there are no CDN dependencies, and it renders the same every time. |
| D2 | Run inference on CPU in fp32 rather than Apple MPS | Bit-for-bit reproducible across runs. BERT-base on 872 sentences is fast enough on CPU. |
| D3 | Split the SST-2 validation set in half (calibration / evaluation, seed 0) | SST-2 test labels are not public, and estimating importance on the training data the model was fine-tuned on would bias it. Two disjoint halves keep "choosing heads" separate from "measuring accuracy". |
| D4 | Planned: single-head loss ablation (144 passes). **Final: Michel et al.'s gradient score, batched by 8** | The full plan needed about 300 evaluation passes at 5 s each (more than 25 min). Under the deadline the human chose to cut scope; the gradient score needs a single backward sweep (12 s). |
| D5 | Implement masking with a forward pre-hook on `attention.output.dense` | `head_mask` was removed from BERT's forward pass in the installed Transformers 5.x (verified in `modeling_bert.py`). Zeroing the head's 64-dim context slice is mathematically identical, and this is verified against an independent implementation. |
| D6 | Use a static importance ordering, computed once on the intact model | Matches Michel et al.'s simplest setting and keeps evaluation cheap. Listed as a limitation. |
| D7 | Use 3 random seeds (planned 5), shown as mean ± s.d. | Time limit. |
| D8 | Use masking ratios in 10 % steps from 0–90 % (planned 5 %) | Time limit. |
| D9 | Use one fixed √-scaled blue colour scale with domain [0, 1] for every heatmap | The spec requires consistent scales. A linear scale makes weights below 0.1 invisible. |
| D10 | Export attention rounded to 3 decimals | Cuts explorer.json from 4.4 MB to 1.4 MB. The row-sum check allows for the rounding. |
| D11 | Count words in all visible text (including captions, figure titles, UI labels and diagram labels), excluding references | This is the conservative reading of "≤ 1,200 words excluding references". `word_count.py` makes the count reproducible. |
| D12 | Pin model and dataset revisions by commit hash | Hub repositories can change. Hashes are stored in code and in `pruning.json`. |

## AI-assisted corrections (things the AI got wrong or the human/AI caught)

| # | Issue | How it was found | Fix |
|---|---|---|---|
| C1 | `load_dataset("glue", "sst2")` fails with datasets 5.x, which requires a namespaced id | Runtime error | Switched to `nyu-mll/glue` |
| C2 | The design document cites Wu et al. and Xiao et al. as 2025, but the arXiv pages show 2024 | Citation check, fetching each URL | References list the arXiv year (2024) |
| C3 | The design document cites Michel et al. without a venue. arXiv lists NeurIPS 2019 | Citation check | Venue added |
| C4 | The first explorer export was 4.8 MB because rounded float32 values serialized as long reprs (0.12300000190734863) | File-size check | Cast to float64 before rounding (1.4 MB) |
| C5 | The original plan relied on Transformers' `head_mask`, which no longer exists in v5 | Reading the installed source | Hook-based masker plus an equivalence test (D5) |
| C6 | The first full draft was about 200 words over budget, because UI labels and captions were counted | `word_count.py` | Trimmed prose and moved method details to the README |
| C7 | The first pruning run had buffered stdout, so its progress was invisible, and it was too slow for the deadline | User asked for an ETA, and the AI could not give one | Stopped the run, measured 5 s per pass, reduced scope (D4, D7, D8), sorted batches by length, and used `python -u` |
| C8 | A scripted edit broke the indentation in `prune_heads.py` | IndentationError | Fixed by hand |
