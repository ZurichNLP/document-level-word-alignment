"""
Best-k frequency: one grouped bar chart across all k/w values.
Bar colour = approach (mask type). Y-axis = count of (model, lang_pair) pairs
that selected that k as best. Models are pooled.

Usage:
    python scripts/plot_best_k_freq.py
    python scripts/plot_best_k_freq.py --tsv results/best_k_summary_dev.tsv
"""

import argparse

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

MASKS = [
    ("mdpalign_strict",      "MDPAlign (strict)"),
    ("mdpalign_fuzzy", "MDPAlign (fuzzy)"),
    ("pyramid_hard_lenient",  "CTFAlign"),
]

# Wong palette — same ordering as other plots
WONG = ["#0072B2", "#D55E00", "#009E73"]
MASK_COLORS = {mask_key: WONG[i] for i, (mask_key, _) in enumerate(MASKS)}
MASK_LABELS = {mask_key: label for mask_key, label in MASKS}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--tsv",     default="results/best_k_summary_dev.tsv")
    parser.add_argument("--outfile", default="results/best_k_freq_by_mask.pdf")
    args = parser.parse_args()

    df = pd.read_csv(
        args.tsv, sep="\t", comment="#", dtype=str,
        names=["method","mask","model","granularity","lang_pair",
               "best_k","best_layer","Precision","Recall","F1","AER","best"],
        header=0,
    )
    df["best_k"] = df["best_k"].str.replace(",", ".").astype(float)
    df = df[df["method"] == "simalign-argmax"].copy()

    # Count occurrences of each (mask, k) pair across all models + lang pairs
    counts = (df.groupby(["mask", "best_k"])
                .size()
                .reset_index(name="count"))

    # All unique k values, sorted; belt/soft share {25..150}, pyramid uses {0..10}
    all_k = sorted(counts["best_k"].unique())

    # For grouped bars: at each k, up to 3 bars (one per mask, if present)
    x_pos = np.arange(len(all_k))

    fig, ax = plt.subplots(figsize=(6, 6))

    bottoms = np.zeros(len(all_k))
    for mask_key, mask_label in MASKS:
        sub = counts[counts["mask"] == mask_key].set_index("best_k")
        heights = np.array([sub.loc[k, "count"] if k in sub.index else 0
                            for k in all_k], dtype=float)
        ax.bar(x_pos, heights, bottom=bottoms, width=0.6,
               color=MASK_COLORS[mask_key], label=mask_label)
        bottoms += heights

    ax.set_xticks(x_pos)
    ax.set_xticklabels([str(int(k)) for k in all_k], fontsize=12)
    ax.set_xlabel("k  /  w", fontsize=13)
    ax.set_ylabel("Count", fontsize=13)
    ax.tick_params(axis="y", labelsize=12)
    ax.yaxis.set_major_locator(plt.MaxNLocator(integer=True))
    for spine in ["top", "right"]:
        ax.spines[spine].set_visible(False)
    ax.grid(axis="y", color="#dddddd", linewidth=0.5)
    ax.legend(fontsize=12, title_fontsize=13, frameon=True,
              framealpha=0.9, edgecolor="#cccccc")

    fig.suptitle("Best-$k$ selection frequency by approach", fontsize=14, fontweight="500")
    plt.tight_layout()
    plt.savefig(args.outfile, bbox_inches="tight")
    plt.close()
    print(f"Saved: {args.outfile}")


if __name__ == "__main__":
    main()
