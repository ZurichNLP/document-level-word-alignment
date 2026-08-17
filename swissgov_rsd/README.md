# SwissGov-RSD experiments

Everything needed to reproduce the recognition-of-semantic-differences results
(paper Tables `tab:diffalign-spearman-test` and `tab:diffalign-spearman-dev`),
without any external dependency.

This directory is based on [SwissGov-RSD](https://github.com/ZurichNLP/SwissGov-RSD).

No separate install: it uses the top-level environment (Python 3.11,
`pip install -r ../reqs.txt`).

## Recognizers

| Paper | `--type` | Class |
|---|---|---|
| DiffAlign (baseline) | `diffalign` | `DiffAlign` |
| MDPAlign fuzzy | `mdpalign_fuzzy` | `DiffAlignMDPAlignFuzzy` |
| CTFAlign | `ctfalign` | `DiffAlignCTFAlign` |
| CTFAlign + Itermax | `ctfalign_itermax` | `DiffAlignCTFAlignItermax` |


`--type` additionally accepts `pyramid`, `pyramid_itermax` and `finetuned`.
None are used in the paper.

## Evaluating

Run from this directory.

```bash
PYTHONPATH=. python scripts/evaluate_predictions_admin.py \
  "data/evaluation/encoder_predictions/test/DiffAlignCTFAlign(model=Qwen_Qwen3-Embedding-4B, layer=20, width=8)_admin_" \
  --split test
```

Swap the prefix for the other rows (`DiffAlign(model=...layer=20_admin_`,
`DiffAlignMDPAlignFuzzy(...)`, `DiffAlignCTFAlignItermax(...)`) and
`--split dev` for the development table. The dev table additionally has a
last-layer block, which uses the `layer=-1` prediction files.

## Regenerating predictions

Needs a GPU and the SwissGov-RSD source documents.

```bash
cd swissgov_rsd
PYTHONPATH=. python scripts/predict_encoder.py Qwen/Qwen3-Embedding-4B \
  --type ctfalign --layer 20 --width 8 --test_data swissgov --split test
```

## Citation

If you use the benchmark or the gold labels, cite the benchmark paper as well:

```bibtex
@article{wastl2025swissgovrsd,
  title  = {SwissGov-RSD: A Human-annotated, Cross-lingual Benchmark for the
            Recognition of Token-level Semantic Differences Between Related Documents},
  author = {Wastl, Michelle and Vamvas, Jannis and Sennrich, Rico},
  year   = {2025},
  eprint = {2512.07538},
  url    = {https://www.arxiv.org/abs/2512.07538}
}
```
