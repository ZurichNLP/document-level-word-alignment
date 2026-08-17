"""
Rebuild summary_best_{split}.tsv files from individual {lang_pair}_{split}.txt files.
Useful when eval was run per-lang-pair and each run overwrote the summary.

Usage:
    python scripts/rebuild_summaries.py --filter mdpalign_strict  # only matching method dirs
    python scripts/rebuild_summaries.py --results_dir results       # explicit root
    python scripts/rebuild_summaries.py --split test
"""

import argparse
import glob
import os
import re


def parse_lang_pair_txt(path):
    """
    Parse a {lang_pair}_{split}.txt file and return the best-layer row.
    The best layer is the row whose values are wrapped in *...*
    Returns dict with keys: lang_pair, best_layer, Precision, Recall, F1, AER
    or None if the file can't be parsed.
    """
    lang_pair = None
    with open(path, encoding="utf-8") as f:
        lines = f.readlines()

    for line in lines:
        m = re.match(r"Language Pair:\s*(\S+)", line)
        if m:
            lang_pair = m.group(1)

    if lang_pair is None:
        return None

    for line in lines:
        # Best layer row has at least one *value*
        if "*" not in line:
            continue
        # Strip stars and split
        clean = line.replace("*", "").strip()
        parts = clean.split()
        if len(parts) < 5:
            continue
        try:
            layer = int(parts[0])
            precision = float(parts[1])
            recall    = float(parts[2])
            f1        = float(parts[3])
            aer       = float(parts[4])
        except ValueError:
            continue
        return {
            "lang_pair":  lang_pair,
            "best_layer": layer,
            "Precision":  precision,
            "Recall":     recall,
            "F1":         f1,
            "AER":        aer,
        }
    return None


def rebuild_summary(result_dir, split, model_name, granularity):
    pattern = os.path.join(result_dir, f"*_{split}.txt")
    txt_files = sorted(glob.glob(pattern))
    if not txt_files:
        return

    rows = []
    for path in txt_files:
        row = parse_lang_pair_txt(path)
        if row:
            rows.append(row)

    if not rows:
        return

    summary_path = os.path.join(result_dir, f"summary_best_{split}.tsv")
    with open(summary_path, "w", newline="", encoding="utf-8") as f:
        f.write(f"# Model: {model_name}\n")
        f.write(f"# Granularity: {granularity}\n")
        f.write(f"# Split: {split}\n")
        f.write("# Selection criterion: best F1 (tie-break: lowest AER)\n")
        f.write("Language Pair\tBest Layer\tPrecision\tRecall\tF1\tAER\n")
        for row in rows:
            # match original locale format (comma decimal separator)
            def fmt(v):
                return f"{v:.3f}".replace(".", ",")
            f.write(
                f"{row['lang_pair']}\t{row['best_layer']}\t"
                f"{fmt(row['Precision'])}\t{fmt(row['Recall'])}\t"
                f"{fmt(row['F1'])}\t{fmt(row['AER'])}\n"
            )
    print(f"Rebuilt ({len(rows)} lang pairs): {summary_path}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--results_dir", type=str, default="results")
    parser.add_argument("--split",       type=str, default="dev")
    parser.add_argument("--filter",      type=str, default=None,
                        help="Only process method dirs whose name contains this string")
    args = parser.parse_args()

    # Walk: results/{method}/{model}/{granularity}/
    for method_dir in sorted(os.listdir(args.results_dir)):
        method_path = os.path.join(args.results_dir, method_dir)
        if not os.path.isdir(method_path):
            continue
        if args.filter and args.filter not in method_dir:
            continue
        for model_dir in sorted(os.listdir(method_path)):
            model_path = os.path.join(method_path, model_dir)
            if not os.path.isdir(model_path):
                continue
            for gran_dir in sorted(os.listdir(model_path)):
                gran_path = os.path.join(model_path, gran_dir)
                if not os.path.isdir(gran_path):
                    continue
                rebuild_summary(gran_path, args.split, model_dir, gran_dir)


if __name__ == "__main__":
    main()
