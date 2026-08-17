import argparse
import glob
import os
import re
import pandas as pd
import matplotlib.pyplot as plt


def parse_summary_tsv(path):
    rows = []
    with open(path, encoding="utf-8") as f:
        header_seen = False
        for line in f:
            line = line.rstrip("\n")
            if line.startswith("#"):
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
    return pd.DataFrame(rows)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_name",  type=str, required=True)
    parser.add_argument("--granularity", type=str, required=True)
    parser.add_argument("--mask",        type=str, nargs="+", default=["belt"], help="belt, soft_belt, or both")
    parser.add_argument("--method",      type=str, default="simalign-itermax_max_count=2")
    parser.add_argument("--split",       type=str, default="dev")
    parser.add_argument("--metric",      type=str, nargs="+", default=["F1", "AER", "Precision", "Recall"],
                        choices=["F1", "AER", "Precision", "Recall"])
    parser.add_argument("--results_dir", type=str, default="results")
    parser.add_argument("--outfile",     type=str)
    args = parser.parse_args()

    records = []
    for mask in args.mask:
        pattern = os.path.join(
            args.results_dir,
            f"{args.method}_mask={mask}_k=*",
            args.model_name,
            args.granularity,
            f"summary_best_{args.split}.tsv",
        )
        files = sorted(glob.glob(pattern))
        if not files:
            print(f"No files found matching: {pattern}")
            continue
        for path in files:
            match = re.search(r"_k=([\d.]+)", path)
            if not match:
                continue
            k = float(match.group(1))
            df = parse_summary_tsv(path)
            df["k"] = k
            df["mask"] = mask
            records.append(df)

    if not records:
        return

    data = pd.concat(records, ignore_index=True)
    lang_pairs = sorted(data["lang_pair"].unique())

    # load baseline (no mask = k=1)
    baseline_path = os.path.join(
        args.results_dir,
        args.method,
        args.model_name,
        args.granularity,
        f"summary_best_{args.split}.tsv",
    )
    baseline = None
    if os.path.exists(baseline_path):
        baseline = parse_summary_tsv(baseline_path).set_index("lang_pair")
    else:
        print(f"Baseline not found: {baseline_path}")

    masks = args.mask
    mask_linestyles = ["-", ":"]  # solid for first mask, dotted for second

    metrics = args.metric
    fig, axes = plt.subplots(1, len(metrics), figsize=(5 * len(metrics), 5))
    if len(metrics) == 1:
        axes = [axes]

    # Wong color-blind-friendly palette — ordered to maximise perceptual distance
    # (the two blues and two oranges are kept as far apart as possible)
    wong = ["#0072B2", "#D55E00", "#009E73", "#CC79A7", "#E69F00", "#56B4E9", "#F0E442", "#000000"]
    lp_colors = {lp: wong[i % len(wong)] for i, lp in enumerate(lang_pairs)}

    higher_is_better = {"F1": True, "Precision": True, "Recall": True, "AER": False}

    for ax, metric in zip(axes, metrics):
        for lp in lang_pairs:
            color = lp_colors[lp]
            all_subsets = []
            for mask, ls in zip(masks, mask_linestyles):
                subset = data[(data["lang_pair"] == lp) & (data["mask"] == mask)].sort_values("k")
                if subset.empty:
                    continue
                label = lp if len(masks) == 1 else f"{lp} ({mask})"
                ax.plot(subset["k"], subset[metric], marker="o", color=color,
                        linestyle=ls, label=label)
                all_subsets.append(subset)
            # mark best point across all masks for this language pair
            if all_subsets:
                combined = pd.concat(all_subsets)
                best_row = combined.loc[
                    combined[metric].idxmax() if higher_is_better[metric] else combined[metric].idxmin()
                ]
                ax.plot(best_row["k"], best_row[metric], marker="*", color=color,
                        markersize=14, zorder=5, linestyle="none")
            if baseline is not None and lp in baseline.index:
                ax.axhline(baseline.loc[lp, metric], color=color,
                           linestyle="--", linewidth=1, alpha=0.5)
        ax.set_xlabel("k")
        ax.set_ylabel(metric)
        ax.set_title(metric)
        ax.get_legend().remove() if ax.get_legend() else None
        ax.grid(False)

    handles, labels = axes[-1].get_legend_handles_labels()
    axes[-1].legend(handles, labels, title="Language pair", fontsize=7,
                    bbox_to_anchor=(1.05, 1), loc="upper left")

    masks_str = "+".join(masks)
    fig.suptitle(f"{args.model_name} · {args.granularity} · {masks_str} mask", y=1.02)
    plt.tight_layout()

    metrics_str = "_".join(metrics)
    outfile = args.outfile or os.path.join(
        args.results_dir,
        f"k_sweep_{args.method}_mask={masks_str}_{args.model_name}_{args.granularity}_{metrics_str}_{args.split}.pdf",
    )
    plt.savefig(outfile)
    print(f"Saved to: {outfile}")


if __name__ == "__main__":
    main()
