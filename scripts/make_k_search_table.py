"""
LaTeX table comparing average dev-set performance across k values for
CTFAlign (lenient), MDPAlign strict, and MDPAlign fuzzy,
averaged over models and language pairs.

Usage:
    python scripts/make_ctf_k_table.py
    python scripts/make_ctf_k_table.py --results_dir results --split dev
"""

import argparse
import glob
import os

MODELS  = ["LaBSE", "mmBERT-base", "Qwen3-Embedding-4B"]
METHODS = [
    ("Argmax",  "simalign-argmax"),
]

MASK_GROUPS = [
    ("CTFAlign",        "ctfalign", [0, 2, 4, 6, 8, 10], "$w$"),
    ("MDPAlign strict", "mdpalign_strict",       [25, 50, 75, 100, 125, 150], "$k$"),
    ("MDPAlign fuzzy",  "mdpalign_fuzzy",  [25, 50, 75, 100, 125, 150], "$k$"),
]


def parse_best(path):
    best = None
    with open(path, encoding="utf-8") as f:
        for line in f:
            parts = line.strip().replace("*", "").split()
            if len(parts) < 5:
                continue
            try:
                int(parts[0])
                f1, aer = float(parts[3]), float(parts[4])
                if best is None or f1 > best[0]:
                    best = (f1, aer)
            except ValueError:
                continue
    return best


def collect(results_dir, method_folder, mask, k, split):
    folder = os.path.join(results_dir, f"{method_folder}_mask={mask}_k={k}.0")
    vals = []
    for model in MODELS:
        path = os.path.join(folder, model, "documents")
        if not os.path.isdir(path):
            continue
        for f in glob.glob(os.path.join(path, f"*_{split}.txt")):
            r = parse_best(f)
            if r:
                vals.append(r)
    if not vals:
        return None
    return (
        sum(v[0] for v in vals) / len(vals),
        sum(v[1] for v in vals) / len(vals),
    )


def fmt(v, best, higher):
    s = f"{v:.3f}"
    if best is not None and abs(v - best) < 5e-4:
        s = rf"\textbf{{{s}}}"
    return s


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--results_dir", default="results")
    parser.add_argument("--split",       default="dev")
    args = parser.parse_args()
    rd, split = args.results_dir, args.split

    # Collect all data and find bests per (mask_group, method, metric)
    all_data   = {}   # (mask, k, method_label) -> (f1, aer) or None
    group_best = {}   # (mask, method_label) -> (best_f1, best_aer)

    for _, mask, k_vals, _ in MASK_GROUPS:
        for label, folder in METHODS:
            vals = []
            for k in k_vals:
                r = collect(rd, folder, mask, k, split)
                all_data[(mask, k, label)] = r
                if r:
                    vals.append(r)
            f1s  = [v[0] for v in vals]
            aers = [v[1] for v in vals]
            group_best[(mask, label)] = (
                max(f1s)  if f1s  else None,
                min(aers) if aers else None,
            )

    n_methods = len(METHODS)
    col_spec = "lr" + " rr" * n_methods   # F1 + AER per method

    method_header = " & ".join(
        rf"\multicolumn{{2}}{{c}}{{\textbf{{{label}}}}}" for label, _ in METHODS
    )
    metric_header = " & ".join(
        r"\textbf{F1} & \textbf{AER}" for _ in METHODS
    )

    print(r"\begin{table}[t]")
    print(r"\centering\small")
    print(r"\begin{tabular}{" + col_spec + "}")
    print(r"\hline")
    if n_methods > 1:
        print(rf"\textbf{{Approach}} & \textbf{{$k$/$w$}} & {method_header} \\")
    print(rf"\textbf{{Approach}} & \textbf{{$k$/$w$}} & {metric_header} \\")
    print(r"\hline")

    for g_idx, (group_label, mask, k_vals, param_name) in enumerate(MASK_GROUPS):
        if g_idx > 0:
            print(r"\hline")
        first = True
        for k in k_vals:
            ap_cell = rf"\multirow{{{len(k_vals)}}}{{*}}{{{group_label}}}" if first else ""
            first = False
            cells = [ap_cell, str(int(k))]
            for label, _ in METHODS:
                r = all_data[(mask, k, label)]
                bf1, baer = group_best[(mask, label)]
                if r is None:
                    cells += ["--", "--"]
                else:
                    f1, aer = r
                    cells.append(fmt(f1,  bf1,  higher=True))
                    cells.append(fmt(aer, baer, higher=False))
            print(" & ".join(cells) + r" \\")

    print(r"\hline")
    print(r"\end{tabular}")
    print(rf"\caption{{Average {split}-set F1 and AER across "
          r"\textit{LaBSE}, \textit{mmBERT}, and \textit{Qwen} "
          r"for each hyperparameter value. Best per approach and column in \textbf{bold}.}")
    print(r"\label{tab:k-search}")
    print(r"\end{table}")


if __name__ == "__main__":
    main()
