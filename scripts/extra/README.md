# Extra scripts

Nothing here is needed to reproduce the paper. These are kept because they were
used during development and may be useful again during revisions.

For the scripts that *do* reproduce the paper, see [`../../README.md`](../../README.md).

| Script | What it was for | Why it is not in the paper |
|---|---|---|
| `make_fixed_k_table.py` | LaTeX table comparing MDPAlign/CTFAlign at fixed `k` | Table was cut |
| `make_best_k_table.py` | LaTeX table with `k` tuned per language pair | Table is commented out in the paper source |
| `plot_best_k_freq.py` | Histogram of which `k` won most often | Figure was cut. **Also buggy** — it filters on the mask `pyramid_hard_lenient` (the superseded variant) while labelling it "CTFAlign", so it charts the wrong method. Fix the filter before trusting it. |
| `plot_aer_qwen_portrait.py` | Portrait AER bar chart | Figure was cut. Its numbers are **hardcoded inline**, so it is not driven by `results/` and will not track reruns. |
| `plot_ctfalign.py`, `plot_ctfalign_viewer.py` | Early renderings of the CTFAlign schematic | Superseded by `figures/ctfalign-figure-editor.html`, which produced the figure in the paper |
| `check_negative_sim.py` | Counts negative cosine similarities per layer | Diagnostic. Its hardcoded `BEST_LAYERS` no longer match what is on disk, so most models are silently skipped. |
| `visualize_k_sweep.py` | Per-mask `k`-sweep plots | Superseded by `plot_k_sweep_combined.py`, which makes the figure in the paper |
| `update_best_k_summary.py`, `mark_best_results.py` | Maintain `results/best_k_summary_dev.tsv` | That file is only read by `make_best_k_table.py` and `plot_best_k_freq.py`, both of which are also extras. Note the two scripts apply **incompatible** `*`-marking semantics to the same file. |
| `run_timing_enja.sh` | Alignment-speed benchmark | The runtime table is commented out in the paper |
| `run_preds_embeddinggemma.sh` | Similarity matrices for EmbeddingGemma | Model was not included; needs its own conda environment |
| `run_preds_qwen4b_match_enja.sh` | SimAlign **Match** algorithm on en-ja | Match was dropped after a pilot run (too slow, weaker at the document level) |
| `get_hallucination_predictions.py` | Turns alignments into **binary** hallucination labels (unaligned word = 1) | The paper's translation-coverage table uses continuous `1 - max similarity` scores from `get_continuous_scores.py` instead, evaluated by ROC AUC |

## Related leftover artifacts

The outputs of the binary-label variant (`wmt/preds/`, `wmt/hallucination_preds/`)
are **not committed** — they fed no number in the paper, whose translation-coverage
table is built from `wmt/continuous_preds_full/` instead. Regenerate them with
`get_predictions.py` followed by `get_hallucination_predictions.py` if needed.
Likewise `wmt/processed/` (the errors-only subset) is not committed; only
`wmt/processed_full/` is. Recreate it with `python scripts/preprocess_wmt.py`
(no `--full`).

Results for the dropped Match algorithm (`results/simalign-match/`) are no longer committed; `run_preds_qwen4b_match_enja.sh` regenerates them.
