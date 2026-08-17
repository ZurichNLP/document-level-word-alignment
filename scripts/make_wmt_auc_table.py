"""
Generate the WMT hallucination detection AUC table.

Always uses continuous labels (1 − max_similarity, DiffAlign-style)
from the full dataset (wmt/processed_full).
Reports token-level ROC AUC only.

Columns: ja-zh / en-de  ×  Omissions / Additions
Rows:    methods  ×  granularities (segment-level, document-level)

Usage:
    python scripts/make_wmt_auc_table.py
    python scripts/make_wmt_auc_table.py --model Qwen3-Embedding-4B --layer 20
"""

import argparse
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(__file__)))
from eval_hallucination import compute_metrics

LANG_PAIRS    = ["ja-zh", "en-de"]
GRANULARITIES = [("sentences", "Segment-level"), ("documents", "Document-level")]

# (display label, method folder, subscript)
METHODS = [
    (r"DiffAlign",                            "none"),
    (r"DiffAlign\textsubscript{MDP+Argmax}",  "mdpalign_fuzzy_k=150.0"),
    (r"DiffAlign\textsubscript{CTF+Argmax}",  "ctfalign_argmax_width=8"),
    (r"DiffAlign\textsubscript{CTF+Itermax}", "ctfalign_itermax_width=8"),
]

PREDS_DIR = "wmt/continuous_preds_full"
GOLD_DIR  = "wmt/processed_full"


def load_token_auc(preds_dir, method_folder, model, layer, gran, lp, gold_dir, side):
    label_col = "labels_a" if side == "source" else "labels_b"
    pred_col  = "pred_labels_a" if side == "source" else "pred_labels_b"
    pred_path = os.path.join(preds_dir, method_folder, model, str(layer), gran, lp, "test.json")
    gold_path = os.path.join(gold_dir, gran, lp, "test.json")
    if not os.path.exists(pred_path) or not os.path.exists(gold_path):
        return None
    preds = pd.read_json(pred_path, lines=True)
    gold  = pd.read_json(gold_path,  lines=True).set_index("sent_id")
    gold_list, pred_list = [], []
    for _, row in preds.iterrows():
        if row["sent_id"] not in gold.index:
            continue
        g = np.array(gold.loc[row["sent_id"], label_col], dtype=float)
        p = np.array(row[pred_col], dtype=float)
        gold_list.append(g)
        pred_list.append(p)
    if not gold_list:
        return None
    return compute_metrics(gold_list, pred_list)["token_roc_auc"]


def fmt(v, bold=False):
    if v is None or (isinstance(v, float) and np.isnan(v)):
        return "--"
    s = f"{v:.3f}"
    return rf"\textbf{{{s}}}" if bold else s


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--preds_dir", default=PREDS_DIR)
    parser.add_argument("--gold_dir",  default=GOLD_DIR)
    parser.add_argument("--model",     default="Qwen3-Embedding-4B")
    parser.add_argument("--layer",     type=int, default=20)
    args = parser.parse_args()

    # sides: source=omissions, target=additions
    sides = [("source", "Om."), ("target", "Add.")]

    # Collect results[(mfolder, gran, lp, side)] = token_auc
    results = {}
    for _, mfolder in METHODS:
        for gran_key, _ in GRANULARITIES:
            for lp in LANG_PAIRS:
                for side_key, _ in sides:
                    results[(mfolder, gran_key, lp, side_key)] = load_token_auc(
                        args.preds_dir, mfolder, args.model, args.layer,
                        gran_key, lp, args.gold_dir, side_key
                    )

    # Best per (gran, lp, side) across methods
    bests = {}
    for gran_key, _ in GRANULARITIES:
        for lp in LANG_PAIRS:
            for side_key, _ in sides:
                vals = [results[(mf, gran_key, lp, side_key)] for _, mf in METHODS]
                valid = [v for v in vals if v is not None and not np.isnan(v)]
                bests[(gran_key, lp, side_key)] = max(valid) if valid else None

    # ── LaTeX ──────────────────────────────────────────────────────────────────
    total_cols = 1 + len(LANG_PAIRS) * len(sides)

    print(r"\begin{table}")
    print(r"\resizebox{\columnwidth}{!}{")
    print(r"  \begin{tabular}{l" + " rr" * len(LANG_PAIRS) + "}")
    print(r"    \hline")

    # Header: language pairs
    lp_header = " & ".join(
        rf"\multicolumn{{2}}{{c}}{{\textbf{{{lp}}}}}" for lp in LANG_PAIRS
    )
    print(f"    & {lp_header} \\\\")

    # cmidrules
    cmid = "".join(
        rf"\cmidrule(lr){{{2 + i*2}-{3 + i*2}}}" for i in range(len(LANG_PAIRS))
    )
    print(f"    {cmid}")

    # Header: Om. / Add.
    side_header = " & ".join(
        rf"\textbf{{{sl}}}" for _ in LANG_PAIRS for _, sl in sides
    )
    print(f"    \\textbf{{Method}} & {side_header} \\\\")
    print(r"    \hline")

    for g_idx, (gran_key, gran_label) in enumerate(GRANULARITIES):
        print(rf"    \multicolumn{{{total_cols}}}{{l}}{{\textsc{{{gran_label}}}}} \\")
        for m_idx, (mlabel, mfolder) in enumerate(METHODS):
            cells = []
            for lp in LANG_PAIRS:
                for side_key, _ in sides:
                    v = results[(mfolder, gran_key, lp, side_key)]
                    best = bests[(gran_key, lp, side_key)]
                    bold = v is not None and best is not None and abs(v - best) < 5e-4
                    cells.append(fmt(v, bold))
            # spacing before next section
            suffix = r" \\[3pt]" if m_idx == len(METHODS) - 1 and g_idx == 0 else r" \\"
            print(f"    \\hspace{{1em}}\\textit{{{mlabel}}} & " + " & ".join(cells) + suffix)

    print(r"    \hline")
    print(r"  \end{tabular}")
    print(r"}")
    print(rf"\caption{{Token-level ROC AUC for hallucination detection using "
          rf"continuous scores ($1 - \max_j S_{{ij}}$) with \texttt{{{args.model}}} "
          rf"across positional masking strategies, granularities, and language pairs.}}")
    print(r"\label{tab:auc-results-token}")
    print(r"\end{table}")


if __name__ == "__main__":
    main()
