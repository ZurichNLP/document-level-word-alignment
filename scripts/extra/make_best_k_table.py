"""
Produce a LaTeX table from results/best_k_summary_dev.tsv.

Each row in the TSV is the best (k, layer) result for one
(method, mask, model, lang_pair) combination on the dev set.
The `*` column marks the overall best F1 per lang pair.

Usage:
    python scripts/make_best_k_table.py
    python scripts/make_best_k_table.py --tsv results/best_k_summary_dev.tsv
"""

import argparse
import os

import pandas as pd

LANG_PAIRS = ["en-fr", "en-ro", "en-ja", "en-zh", "la-gr"]

# Display names for (method, mask) combinations
METHOD_LABELS = {
    ("simalign-argmax",           "mdpalign_strict"):        "MDPAlign + Argmax (strict)",
    ("simalign-argmax",           "mdpalign_fuzzy"):   "MDPAlign + Argmax (fuzzy)",
    ("simalign-argmax",           "ctfalign"):   "CTFAlign + Argmax",
    ("simalign-itermax_max_count=2", "mdpalign_strict"):      "MDPAlign + Itermax (strict)",
    ("simalign-itermax_max_count=2", "mdpalign_fuzzy"): "MDPAlign + Itermax (fuzzy)",
    ("simalign-itermax_max_count=2", "ctfalign"): "CTFAlign + Itermax",
}

MODEL_LABELS = {
    "LaBSE":              r"\textit{LaBSE}",
    "LaBSE-chunked":      r"\textit{LaBSE-chunked}",
    "mmBERT-base":        r"\textit{mmBERT}",
    "Qwen3-Embedding-4B": r"\textit{Qwen}",
}

# Row order within each model section
METHOD_ORDER = list(METHOD_LABELS.keys())


def fmt(v):
    return f"{v:.3f}"


def macro_avg(cells):
    valid = [c for c in cells if c is not None]
    if not valid:
        return None
    return tuple(sum(c[i] for c in valid) / len(valid) for i in range(4))


def find_bests(all_rows):
    bests = {}
    for cells in all_rows:
        for col_idx, cell in enumerate(cells):
            if cell is None:
                continue
            for m_idx, v in enumerate(cell):
                key = (col_idx, m_idx)
                if key not in bests or (v < bests[key] if m_idx == 3 else v > bests[key]):
                    bests[key] = v
    return bests


def fmt_cell(cell, col_idx, bests):
    if cell is None:
        return ["--"] * 4
    parts = []
    for m_idx, v in enumerate(cell):
        s = fmt(v)
        key = (col_idx, m_idx)
        if key in bests and abs(v - bests[key]) < 5e-4:
            s = rf"\textbf{{{s}}}"
        parts.append(s)
    return parts


def tex_row(label, cells, bests):
    parts = []
    for col_idx, cell in enumerate(cells):
        parts.extend(fmt_cell(cell, col_idx, bests))
    return label + " & " + " & ".join(parts) + r" \\"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--tsv", default="results/best_k_summary_dev.tsv")
    args = parser.parse_args()

    df = pd.read_csv(args.tsv, sep="\t", comment="#", dtype=str,
                     names=["method","mask","model","granularity","lang_pair",
                            "best_k","best_layer","Precision","Recall","F1","AER","best"],
                     header=0)
    for col in ["Precision", "Recall", "F1", "AER"]:
        df[col] = df[col].str.replace(",", ".").str.strip().astype(float)
    df["best"] = df["best"].fillna("")

    models = [m for m in MODEL_LABELS if m in df["model"].unique()]

    n = len(LANG_PAIRS) + 1  # lang pairs + Avg
    total_cols = 4 * n + 1
    sep = r" @{\hspace{8pt}}"
    col_spec = "l" + (sep + " rrrr") * n

    print(r"\begin{table*}[t]")
    print(r"\resizebox{\textwidth}{!}{")
    print(r"\begin{tabular}{" + col_spec + "}")
    print(r"\hline")

    lp_header = " & ".join(
        rf"\multicolumn{{4}}{{c}}{{\textbf{{{lp}}}}}"
        for lp in LANG_PAIRS + ["Avg"]
    )
    print(r"\textbf{Model} & " + lp_header + r" \\")

    metric_block = r"\textbf{P} & \textbf{R} & \textbf{F1} & \textbf{AER}"
    print("& " + " & ".join([metric_block] * n) + r" \\")
    print(r"\hline")

    # Collect all cells for bold computation
    all_rows_cells = []
    for model in models:
        mdf = df[df["model"] == model]
        for (method, mask), label in METHOD_LABELS.items():
            sub = mdf[(mdf["method"] == method) & (mdf["mask"] == mask)]
            cells = []
            for lp in LANG_PAIRS:
                row = sub[sub["lang_pair"] == lp]
                if row.empty:
                    cells.append(None)
                else:
                    r = row.iloc[0]
                    cells.append((r["Precision"], r["Recall"], r["F1"], r["AER"]))
            cells.append(macro_avg(cells))
            all_rows_cells.append(cells)

    bests = find_bests(all_rows_cells)

    # Print table
    row_idx = 0
    for model in models:
        model_tex = MODEL_LABELS[model]
        print(rf"\multicolumn{{{total_cols}}}{{l}}{{\hspace{{1em}}{model_tex}}} \\")
        mdf = df[df["model"] == model]
        for (method, mask), label in METHOD_LABELS.items():
            sub = mdf[(mdf["method"] == method) & (mdf["mask"] == mask)]
            cells = all_rows_cells[row_idx]
            row_idx += 1
            if all(c is None for c in cells[:-1]):
                continue
            print(tex_row(label, cells, bests))

    print(r"\hline")
    print(r"\end{tabular}")
    print(r"}")
    print(r"\caption{Best dev-set results per positional masking method, "
          r"with $k$ selected per language pair. "
          r"Best value per column in \textbf{bold}.}")
    print(r"\label{tab:best-k-dev}")
    print(r"\end{table*}")


if __name__ == "__main__":
    main()
