"""
For each (method_base, mask, model, granularity, lang_pair), find the best k
across the k-sweep results and report the winning layer, k, and metrics.

Output: one TSV per (method_base, model, granularity) written to results/,
plus a printed summary.

Usage:
    python scripts/summarize_k_sweep.py
    python scripts/summarize_k_sweep.py --split test --metric AER
    python scripts/summarize_k_sweep.py --results_dir results --outdir results
"""

import argparse
import glob
import os
import re


def parse_summary_tsv(path):
    rows = []
    with open(path, encoding="utf-8") as f:
        header_seen = False
        for line in f:
            line = line.rstrip("\n")
            if line.startswith("#") or not line.strip():
                continue
            if not header_seen:
                header_seen = True
                continue
            parts = line.split("\t")
            if len(parts) < 6:
                continue
            rows.append({
                "lang_pair":  parts[0],
                "best_layer": int(parts[1]),
                "Precision":  float(parts[2].replace(",", ".")),
                "Recall":     float(parts[3].replace(",", ".")),
                "F1":         float(parts[4].replace(",", ".")),
                "AER":        float(parts[5].replace(",", ".")),
            })
    return rows


def higher_is_better(metric):
    return metric != "AER"


def best_value(vals, metric):
    return max(vals) if higher_is_better(metric) else min(vals)


def is_better(a, b, metric):
    return a > b if higher_is_better(metric) else a < b


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--results_dir", type=str, default="results")
    parser.add_argument("--outdir",      type=str, default="results")
    parser.add_argument("--split",       type=str, default="dev")
    parser.add_argument("--metric",      type=str, default="F1",
                        choices=["F1", "AER", "Precision", "Recall"])
    parser.add_argument("--filter",      type=str, default=None,
                        help="Only process method dirs whose name contains this string")
    args = parser.parse_args()

    # Collect all (method_base, mask, k, model, gran) → {lang_pair → row}
    # method dir pattern: {method_base}_mask={mask}_k={k}
    pattern = os.path.join(args.results_dir, "*_mask=*_k=*")
    method_dirs = sorted(glob.glob(pattern))

    # Group: key = (method_base, mask, model, gran)
    # value: list of (k, lang_pair, row)
    from collections import defaultdict
    groups = defaultdict(list)

    for mdir in method_dirs:
        name = os.path.basename(mdir)
        if args.filter and args.filter not in name:
            continue
        m = re.match(r"^(.+)_mask=(.+?)_k=([\d.]+)$", name)
        if not m:
            continue
        method_base = m.group(1)
        mask        = m.group(2)
        k           = float(m.group(3))

        for model in os.listdir(mdir):
            model_path = os.path.join(mdir, model)
            if not os.path.isdir(model_path):
                continue
            for gran in os.listdir(model_path):
                gran_path = os.path.join(model_path, gran)
                tsv = os.path.join(gran_path, f"summary_best_{args.split}.tsv")
                if not os.path.isfile(tsv):
                    continue
                rows = parse_summary_tsv(tsv)
                for row in rows:
                    groups[(method_base, mask, model, gran)].append((k, row))

    if not groups:
        print("No sweep results found.")
        return

    # For each group, find best k per lang_pair
    all_rows = []   # accumulate for the combined output

    for (method_base, mask, model, gran), entries in sorted(groups.items()):
        best: dict[str, dict] = {}
        for k, row in entries:
            lp = row["lang_pair"]
            val = row[args.metric]
            if lp not in best or is_better(val, best[lp][args.metric], args.metric):
                best[lp] = {"k": k, **row}

        if not best:
            continue

        for lp in sorted(best):
            all_rows.append({
                "method": method_base,
                "mask": mask,
                "model": model,
                "granularity": gran,
                "lang_pair": lp,
                **best[lp],
            })

    if not all_rows:
        return

    # ── Combined TSV ──────────────────────────────────────────────────────
    combined_path = os.path.join(
        args.outdir, f"best_k_summary_{args.split}.tsv"
    )
    fieldnames = ["method", "mask", "model", "granularity", "lang_pair",
                  "best_k", "best_layer", "Precision", "Recall", "F1", "AER"]
    with open(combined_path, "w", encoding="utf-8") as f:
        f.write(f"# Selection criterion: best {args.metric} | split: {args.split}\n")
        f.write("\t".join(fieldnames) + "\n")
        for r in all_rows:
            f.write(
                f"{r['method']}\t{r['mask']}\t{r['model']}\t{r['granularity']}\t"
                f"{r['lang_pair']}\t{r['k']}\t{r['best_layer']}\t"
                f"{r['Precision']:.3f}\t{r['Recall']:.3f}\t"
                f"{r['F1']:.3f}\t{r['AER']:.3f}\n"
            )
    print(f"Combined TSV → {combined_path}")

    # ── Pretty-print ──────────────────────────────────────────────────────
    # Group by (method, mask, model, gran) for readable terminal output
    from itertools import groupby
    key_fn = lambda r: (r["method"], r["mask"], r["model"], r["granularity"])
    for key, group_rows in groupby(all_rows, key=key_fn):
        method_base, mask, model, gran = key
        print(f"\n{'='*70}")
        print(f"{method_base}  |  mask={mask}  |  {model}  |  {gran}")
        print(f"{'='*70}")
        print(f"{'Lang pair':<12} {'Best k':>8} {'Layer':>6} {'P':>8} {'R':>8} {'F1':>8} {'AER':>8}")
        print("-" * 62)
        for r in group_rows:
            print(f"{r['lang_pair']:<12} {r['k']:>8.1f} {r['best_layer']:>6} "
                  f"{r['Precision']:>8.3f} {r['Recall']:>8.3f} "
                  f"{r['F1']:>8.3f} {r['AER']:>8.3f}")


if __name__ == "__main__":
    main()
