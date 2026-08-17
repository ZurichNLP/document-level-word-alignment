"""
Generate the test-set word alignment LaTeX table (paper: tab:alignment-results).

Bold marks the best value per column within each section (sentence / document).

Fixed bandwidths used for test evaluation:
  mdpalign_fuzzy  k = 150  (argmax and itermax)
  ctfalign        w = 8    (argmax and itermax)

MDPAlign strict is not reported on the test set: it was the weakest variant on
dev, so only the fuzzy variant was carried forward.

Usage:
    python scripts/make_test_table.py
    python scripts/make_test_table.py --results_dir results
"""

import os
import argparse

TEAL  = (0, 158, 115)
WHITE = (255, 255, 255)

LANG_PAIRS = ["en-fr", "en-ro", "en-ja", "en-zh", "la-gr", "en-cz"]

# (display_name_in_sent_row, model_folder, method_folder_or_key)
SENT_ROWS = [
    (r"\textit{LaBSE} SimAlign + Argmax",       "LaBSE",              "simalign-argmax"),
    (r"\textit{mmBERT} SimAlign + Argmax",       "mmBERT-base",        "simalign-argmax"),
    (r"\textit{Qwen} SimAlign + Argmax",         "Qwen3-Embedding-4B", "simalign-argmax"),
    (r"\textit{GPT-5.4 mini} 1-shot prompt",     "gpt-5.4-mini-2026-03-17", "gpt"),
]

# (model_folder, display_tex, [(row_label, method_key), ...])
DOC_SECTIONS = [
    ("gpt-5.4-mini-2026-03-17", r"\textit{GPT-5.4 mini}", [
        ("1-shot prompt", "gpt"),
    ]),
    ("LaBSE", r"\textit{LaBSE}", [
        ("SimAlign + Argmax",          "simalign-argmax"),
        ("MDPAlign + Argmax (fuzzy)",  "soft_belt_k150"),
        ("MDPAlign + Itermax (fuzzy)", "soft_belt_itermax_k150"),
        ("CTFAlign + Argmax",          "pyramid_lenient2_argmax_k8"),
        ("CTFAlign + Itermax",         "pyramid_lenient2_itermax_k8"),
    ]),
    ("mmBERT-base", r"\textit{mmBERT}", [
        ("SimAlign + Argmax",          "simalign-argmax"),
        ("MDPAlign + Argmax (fuzzy)",  "soft_belt_k150"),
        ("MDPAlign + Itermax (fuzzy)", "soft_belt_itermax_k150"),
        ("CTFAlign + Argmax",          "pyramid_lenient2_argmax_k8"),
        ("CTFAlign + Itermax",         "pyramid_lenient2_itermax_k8"),
    ]),
    ("Qwen3-Embedding-4B", r"\textit{Qwen}", [
        ("SimAlign + Argmax",          "simalign-argmax"),
        ("MDPAlign + Argmax (fuzzy)",  "soft_belt_k150"),
        ("MDPAlign + Itermax (fuzzy)", "soft_belt_itermax_k150"),
        ("CTFAlign + Argmax",          "pyramid_lenient2_argmax_k8"),
        ("CTFAlign + Itermax",         "pyramid_lenient2_itermax_k8"),
    ]),
]

# Map method key → result subfolder under results_dir
def method_to_folder(key, model, granularity):
    """Return (subfolder_relative_to_results_dir, uses_layer_component)."""
    mapping = {
        "simalign-argmax":              f"simalign-argmax/{model}/{granularity}",
        "belt_k50":                     f"simalign-argmax_mask=mdpalign_strict_k=50.0/{model}/{granularity}",
        "soft_belt_k150":               f"simalign-argmax_mask=mdpalign_fuzzy_k=150.0/{model}/{granularity}",
        "belt_itermax_k50":             f"simalign-itermax_max_count=2_mask=mdpalign_strict_k=50.0/{model}/{granularity}",
        "soft_belt_itermax_k150":       f"simalign-itermax_max_count=2_mask=mdpalign_fuzzy_k=150.0/{model}/{granularity}",
        "pyramid_lenient2_argmax_k8":   f"simalign-argmax_mask=ctfalign_k=8.0/{model}/{granularity}",
        "pyramid_lenient2_itermax_k8":  f"simalign-itermax_max_count=2_mask=ctfalign_k=8.0/{model}/{granularity}",
        "gpt":                          f"llm-wordalign/{model}/{granularity}",
    }
    return mapping.get(key)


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


def get_result(results_dir, method_key, model, granularity, lang_pair):
    sub = method_to_folder(method_key, model, granularity)
    if sub is None:
        return None
    path = os.path.join(results_dir, sub, f"{lang_pair}_test.txt")
    return parse_result_file(path) if os.path.exists(path) else None


def macro_avg(cells):
    valid = [c for c in cells if c is not None]
    if not valid:
        return None
    return tuple(sum(c[i] for c in valid) / len(valid) for i in range(4))



def build_globals(all_cells):
    """Find global min and max per metric across all non-None cells."""
    gmin = [None] * 4
    gmax = [None] * 4
    for cell in all_cells:
        if cell is None:
            continue
        for i, v in enumerate(cell):
            if gmin[i] is None or v < gmin[i]:
                gmin[i] = v
            if gmax[i] is None or v > gmax[i]:
                gmax[i] = v
    return gmin, gmax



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


def find_doc_bests_and_seconds(doc_rows_data):
    """Like find_bests, but also returns second_bests: for columns where the
    overall best belongs exclusively to LaBSE (non-chunked), second_bests holds
    the best value among all other models so that it can also be bolded."""
    bests = find_bests([cells for _, _, _, cells in doc_rows_data])

    second_bests = {}
    for key, best_val in bests.items():
        col_idx, m_idx = key
        # Does any non-LaBSE row tie for best?
        non_labse_has_best = any(
            model != "LaBSE"
            and cells[col_idx] is not None
            and abs(cells[col_idx][m_idx] - best_val) < 5e-4
            for model, _, _, cells in doc_rows_data
        )
        if not non_labse_has_best:
            # Best is LaBSE-exclusive → find the runner-up among non-LaBSE rows
            runner_up = None
            for model, _, _, cells in doc_rows_data:
                if model == "LaBSE" or cells[col_idx] is None:
                    continue
                v = cells[col_idx][m_idx]
                if runner_up is None or (v < runner_up if m_idx == 3 else v > runner_up):
                    runner_up = v
            if runner_up is not None:
                second_bests[key] = runner_up
    return bests, second_bests


def fmt_cell(cell, col_idx, bests, gmin, gmax, wrap=None, second_bests=None):
    """Return list of LaTeX column strings for a (P,R,F1,AER) cell.
    wrap: callable applied to the value string when it is the column best or runner-up."""
    if cell is None:
        return ["--"] * 4
    parts = []
    for m_idx, v in enumerate(cell):
        s   = f"{v:.3f}"
        key = (col_idx, m_idx)
        is_best        = key in bests        and abs(v - bests[key])        < 5e-4
        is_runner_up   = second_bests is not None and key in second_bests \
                         and abs(v - second_bests[key]) < 5e-4
        if (is_best or is_runner_up) and wrap is not None:
            s = wrap(s)
        parts.append(s)
    return parts


def tex_row(label, cells, bests, gmin, gmax, wrap=None, second_bests=None):
    parts = []
    for col_idx, cell in enumerate(cells):
        parts.extend(fmt_cell(cell, col_idx, bests, gmin, gmax, wrap, second_bests))
    return label + " & " + " & ".join(parts) + r" \\"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--results_dir", default="results")
    args = parser.parse_args()
    rd = args.results_dir

    # ── Collect all cells ────────────────────────────────────────────────────
    sent_rows_data = []
    for label, model, method in SENT_ROWS:
        cells = [get_result(rd, method, model, "sentences", lp) for lp in LANG_PAIRS]
        cells.append(macro_avg(cells))
        sent_rows_data.append((label, cells))

    doc_rows_data = []
    for model, model_tex, methods in DOC_SECTIONS:
        for row_label, method in methods:
            cells = [get_result(rd, method, model, "documents", lp) for lp in LANG_PAIRS]
            cells.append(macro_avg(cells))
            doc_rows_data.append((model, model_tex, row_label, cells))

    # ── Colour ranges computed separately per section ────────────────────────
    # Sentence-level and document-level use independent scales so that extreme
    # outliers (e.g. GPT document-level ≈ 0) do not compress the doc colours.
    sent_cells = [c for _, row in sent_rows_data for c in row if c is not None]
    doc_cells  = [c for _, _, _, row in doc_rows_data for c in row if c is not None]
    sent_gmin, sent_gmax = build_globals(sent_cells)
    doc_gmin,  doc_gmax  = build_globals(doc_cells)

    # ── Best per column per section ──────────────────────────────────────────
    sent_bests = find_bests([row for _, row in sent_rows_data])
    doc_bests, doc_second_bests = find_doc_bests_and_seconds(doc_rows_data)

    # ── LaTeX output ─────────────────────────────────────────────────────────
    n = len(LANG_PAIRS) + 1
    total_cols = 4 * n + 1
    sep = r" @{\hspace{8pt}}"

    # Column spec: first group without leading sep, Avg separated by |
    col_spec = "l rrrr" + (sep + " rrrr") * (n - 2) + sep + "| rrrr"

    print(r"\begin{table*}[t]")
    print(r"\resizebox{\textwidth}{!}{")
    print(r"\begin{tabular}{" + col_spec + "}")
    print(r"\hline")

    lp_header = " & ".join(
        rf"\multicolumn{{4}}{{c}}{{\textbf{{{lp}}}}}"
        for lp in LANG_PAIRS + ["Avg"]
    )
    print(r"& " + lp_header + r" \\")

    metric_block = r"\textbf{P} & \textbf{R} & \textbf{F1} & \textbf{AER}"
    print(r"\textbf{Model} & " + " & ".join([metric_block] * n) + r" \\")
    print(r"\hline")

    # Sentence-level
    print(rf"\multicolumn{{{total_cols}}}{{l}}{{\textsc{{Sentence-level}}}} \\")
    for label, cells in sent_rows_data:
        print(tex_row(label, cells, sent_bests, sent_gmin, sent_gmax,
                      wrap=lambda s: rf"\underline{{{s}}}"))

    print(r"\\")
    print(r"\hline")

    # Document-level
    print(rf"\multicolumn{{{total_cols}}}{{l}}{{\textsc{{Document-level}}}} \\")
    prev_model = None
    for model, model_tex, row_label, cells in doc_rows_data:
        if model != prev_model:
            print(rf"\multicolumn{{{total_cols}}}{{l}}{{\hspace{{1em}}{model_tex}}} \\")
            prev_model = model
        print(tex_row(row_label, cells, doc_bests, doc_gmin, doc_gmax,
                      wrap=lambda s: rf"\textbf{{{s}}}",
                      second_bests=doc_second_bests))

    print(r"\hline")
    print(r"\end{tabular}")
    print(r"}")
    print(r"\caption{Detailed word alignment test set results (P, R, F1, AER) "
          r"across language pairs and models. "
          r"Sentence-level rows are upper-bound baselines; best per column \underline{underlined}. "
          r"Document-level best per column \textbf{bold}.}")
    print(r"\label{tab:alignment-results}")
    print(r"\end{table*}")


if __name__ == "__main__":
    main()
