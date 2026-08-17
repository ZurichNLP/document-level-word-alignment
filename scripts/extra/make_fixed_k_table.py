"""
Generate the dev-set table with fixed k values:
  MDPAlign (strict)  = mdpalign_strict      k=25
  MDPAlign (fuzzy)   = mdpalign_fuzzy  k=150
  CTFAlign           = pyramid_hard           k=10

Usage:
    python scripts/make_fixed_k_table.py
    python scripts/make_fixed_k_table.py --results_dir results --split dev
"""

import argparse
import os

import pandas as pd

LANG_PAIRS = ["en-fr", "en-ro", "en-ja", "en-zh", "la-gr"]

MODELS = [
    ("LaBSE",              r"\textit{LaBSE}"),
    ("LaBSE-chunked",      r"\textit{LaBSE-chunked}"),
    ("mmBERT-base",        r"\textit{mmBERT}"),
    ("Qwen3-Embedding-4B", r"\textit{Qwen}"),
]

# (display_name, folder_name) with fixed k baked in
MASKED_METHODS = [
    ("MDPAlign + Argmax (strict)",   "simalign-argmax_mask=mdpalign_strict_k=25.0"),
    ("MDPAlign + Argmax (fuzzy)",    "simalign-argmax_mask=mdpalign_fuzzy_k=150.0"),
    ("CTFAlign + Argmax",            "simalign-argmax_mask=pyramid_hard_k=10.0"),
    ("MDPAlign + Itermax (strict)",  "simalign-itermax_max_count=2_mask=mdpalign_strict_k=25.0"),
    ("MDPAlign + Itermax (fuzzy)",   "simalign-itermax_max_count=2_mask=mdpalign_fuzzy_k=150.0"),
    ("CTFAlign + Itermax",           "simalign-itermax_max_count=2_mask=pyramid_hard_k=10.0"),
]


def parse_result_file(path):
    rows = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            parts = line.strip().replace("*", "").split()
            if len(parts) < 5:
                continue
            try:
                int(parts[0])
                p, r, f1, aer = float(parts[1]), float(parts[2]), float(parts[3]), float(parts[4])
                rows.append((p, r, f1, aer))
            except ValueError:
                continue
    if not rows:
        return None
    return max(rows, key=lambda x: (x[2], -x[3]))


def get_result(results_dir, folder, model, lang_pair, split):
    path = os.path.join(results_dir, folder, model, "documents", f"{lang_pair}_{split}.txt")
    return parse_result_file(path) if os.path.exists(path) else None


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
        s = f"{v:.3f}"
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
    parser.add_argument("--results_dir", default="results")
    parser.add_argument("--split",       default="dev")
    args = parser.parse_args()

    # Collect all cells first for bold computation
    all_rows_data = []   # (model_tex, disp, cells)
    for model_key, model_tex in MODELS:
        for disp, folder in MASKED_METHODS:
            cells = [get_result(args.results_dir, folder, model_key, lp, args.split)
                     for lp in LANG_PAIRS]
            cells.append(macro_avg(cells))
            all_rows_data.append((model_tex, disp, cells))

    bests = find_bests([cells for _, _, cells in all_rows_data])

    n = len(LANG_PAIRS) + 1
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

    prev_model = None
    for model_tex, disp, cells in all_rows_data:
        if model_tex != prev_model:
            print(rf"\multicolumn{{{total_cols}}}{{l}}{{\hspace{{1em}}{model_tex}}} \\")
            prev_model = model_tex
        print(tex_row(disp, cells, bests))

    print(r"\hline")
    print(r"\end{tabular}")
    print(r"}")
    print(r"\caption{Document-level \textbf{development} results with fixed $k$: "
          r"MDPAlign strict $k=25$, MDPAlign fuzzy $k=150$, CTFAlign $k=10$. "
          r"Best per column in \textbf{bold}.}")
    print(r"\label{tab:fixed-k-dev}")
    print(r"\end{table*}")


if __name__ == "__main__":
    main()
