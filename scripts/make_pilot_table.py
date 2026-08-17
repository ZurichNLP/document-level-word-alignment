"""
Generate the pilot results table (paper: tab:pilot-results-avg).

Macro-averages of the SimAlign argmax and itermax development results across
language pairs, for every model tried at sentence and document level. The
per-language-pair breakdown these are averaged from is not printed -- that
table is commented out in the paper.

Best values per metric are highlighted:
  - sentence-level: underlined
  - document-level: bold

Usage:
    python scripts/make_pilot_table.py
    python scripts/make_pilot_table.py --results_dir results
"""

import os
import argparse

LANG_PAIRS = ["en-fr", "en-ro", "en-ja", "en-zh", "la-gr"]

# (results dir, sentence-level label, document-level label). At the document
# level LaBSE is run by concatenating its sentence embeddings, which the label
# records. A model with no results for a granularity is skipped entirely
# rather than printed as a row of dashes.
MODELS = [
    ("xlm-roberta-large",            r"XLM-R-large",   r"XLM-R-large"),
    ("bert-base-multilingual-cased", r"mBERT",         r"mBERT"),
    ("mmBERT-base",                  r"mmBERT",        r"mmBERT"),
    ("EuroBERT-610m",                r"EuroBERT-610m", r"EuroBERT-610m"),
    ("LaBSE",                        r"LaBSE",         r"LaBSE-concatenated-sentences"),
    ("Qwen3-Embedding-0.6B",         r"Qwen-0.6B",     r"Qwen-0.6B"),
    ("Qwen3-Embedding-4B",           r"Qwen-4B",       r"Qwen-4B"),
]

METHODS = [
    ("SimAlign + Argmax",  "simalign-argmax"),
    ("SimAlign + Itermax", "simalign-itermax_max_count=2"),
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


def get_result(results_dir, method_folder, model, granularity, lang_pair):
    path = os.path.join(results_dir, method_folder, model, granularity,
                        f"{lang_pair}_dev.txt")
    return parse_result_file(path) if os.path.exists(path) else None


def macro_avg(cells):
    valid = [c for c in cells if c is not None]
    if not valid:
        return None
    return tuple(sum(c[i] for c in valid) / len(valid) for i in range(4))


def find_bests(avgs):
    """Best value per metric across all rows. AER is lower-is-better."""
    bests = {}
    for cell in avgs:
        if cell is None:
            continue
        for m_idx, v in enumerate(cell):
            if m_idx not in bests or (v < bests[m_idx] if m_idx == 3 else v > bests[m_idx]):
                bests[m_idx] = v
    return bests


def tex_row(label, cell, bests, wrap, label_width):
    if cell is None:
        parts = ["--"] * 4
    else:
        parts = []
        for m_idx, v in enumerate(cell):
            s = f"{v:.3f}"
            if m_idx in bests and abs(v - bests[m_idx]) < 5e-4:
                s = wrap(s)
            parts.append(s)
    return f"{label:<{label_width}}" + " & " + " & ".join(parts) + r" \\"


def collect_rows(results_dir, granularity, label_idx):
    """Returns [(model_label, method_name, macro_avg_or_None)], skipping
    models that have no results at this granularity."""
    rows = []
    for model in MODELS:
        model_key, model_label = model[0], model[label_idx]
        block = []
        for method_name, method_folder in METHODS:
            cells = [get_result(results_dir, method_folder, model_key, granularity, lp)
                     for lp in LANG_PAIRS]
            block.append((model_label, method_name, macro_avg(cells)))
        if any(avg is not None for _, _, avg in block):
            rows.extend(block)
    return rows


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--results_dir", default="results")
    args = parser.parse_args()
    rd = args.results_dir

    sent_rows = collect_rows(rd, "sentences", 1)
    doc_rows  = collect_rows(rd, "documents", 2)

    sent_bests = find_bests([avg for _, _, avg in sent_rows])
    doc_bests  = find_bests([avg for _, _, avg in doc_rows])

    bold      = lambda s: rf"\textbf{{{s}}}"
    underline = lambda s: rf"\underline{{{s}}}"

    width = max(len(m) for m, _ in METHODS)

    def section(title, rows, bests, wrap):
        print()
        print(rf"\multicolumn{{5}}{{l}}{{\textsc{{{title}}}}} \\")
        prev_model = None
        for model_label, method_name, avg in rows:
            if model_label != prev_model:
                print()
                print(rf"\multicolumn{{5}}{{l}}{{\hspace{{1em}}\textit{{{model_label}}}}} \\")
                prev_model = model_label
            print(tex_row(method_name, avg, bests, wrap, width))

    print(r"\begin{table}[t]")
    print(r"\centering")
    print(r"\small")
    print(r"\begin{tabular}{lrrrr}")
    print(r"\hline")
    print(r"\textbf{Model / Method} & \textbf{P} & \textbf{R} & \textbf{F1} & \textbf{AER} \\")
    print(r"\hline")

    section("Sentence-level", sent_rows, sent_bests, underline)
    print()
    print(r"\hline")
    section("Document-level", doc_rows, doc_bests, bold)

    print()
    print(r"\hline")
    print(r"\end{tabular}")
    print(r"\caption{Macro-average pilot word alignment development results "
          r"across language pairs. Best sentence-level results are "
          r"\underline{underlined} and best document-level results are "
          r"\textbf{bolded}. For AER lower is better.}")
    print(r"\label{tab:pilot-results-avg}")
    print(r"\end{table}")


if __name__ == "__main__":
    main()
