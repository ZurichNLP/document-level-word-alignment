"""
Standalone LaTeX table of GPT-5.4-mini word alignment results.
Two sections (sentence-level / document-level), two rows each (dev / test).
Same P/R/F1/AER column format as the other alignment tables.

Usage:
    python scripts/make_gpt_table.py
    python scripts/make_gpt_table.py --results_dir results
"""

import os
import argparse

LANG_PAIRS = ["en-fr", "en-ro", "en-ja", "en-zh", "la-gr", "en-cz"]
LLM_DIR    = "llm-wordalign/gpt-5.4-mini-2026-03-17"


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


def get_result(results_dir, granularity, lang_pair, split):
    path = os.path.join(results_dir, LLM_DIR, granularity, f"{lang_pair}_{split}.txt")
    return parse_result_file(path) if os.path.exists(path) else None


def macro_avg(cells):
    valid = [c for c in cells if c is not None]
    if not valid:
        return None
    return tuple(sum(c[i] for c in valid) / len(valid) for i in range(4))


def fmt_cell(cell):
    if cell is None:
        return "--"
    return f"{cell[3]:.3f}"  # AER only


def tex_row(label, cells):
    parts = [fmt_cell(cell) for cell in cells]
    return label + " & " + " & ".join(parts) + r" \\"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--results_dir", default="results")
    args = parser.parse_args()
    rd = args.results_dir

    n = len(LANG_PAIRS) + 1
    total_cols = n + 1
    col_spec = "l" + " r" * n

    print(r"\begin{table}[t]")
    print(r"\centering")
    print(r"\begin{tabular}{" + col_spec + "}")
    print(r"\hline")

    lp_header = " & ".join(
        rf"\textbf{{{lp}}}" for lp in LANG_PAIRS + ["Avg"]
    )
    print(r"\textbf{Granularity} & " + lp_header + r" \\")
    print(r"\hline")

    for gran_label, gran_key in [("Sentence-level", "sentences"), ("Document-level", "documents")]:
        cells = [get_result(rd, gran_key, lp, "test") for lp in LANG_PAIRS]
        cells.append(macro_avg(cells))
        print(tex_row(gran_label, cells))

    print(r"\hline")
    print(r"\end{tabular}")
    print(r"\caption{GPT-5.4-mini word alignment AER on the test set.}")
    print(r"\label{tab:gpt-results}")
    print(r"\end{table}")


if __name__ == "__main__":
    main()
