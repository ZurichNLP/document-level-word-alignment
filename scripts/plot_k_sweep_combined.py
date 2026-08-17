"""
Merge k-sweep visualisations for all three mask types into one figure per model,
using simalign-argmax only. Layout: metrics as rows, masks as columns.

Usage:
    python scripts/plot_k_sweep_combined.py
    python scripts/plot_k_sweep_combined.py --model_name Qwen3-Embedding-4B
    python scripts/plot_k_sweep_combined.py --granularity documents --split dev
"""

import argparse
import glob
import os
import re

import matplotlib.pyplot as plt
import pandas as pd

METHOD   = "simalign-argmax"
MASKS    = [
    ("mdpalign_strict",       "MDPAlign (strict)"),
    ("mdpalign_fuzzy",  "MDPAlign (fuzzy)"),
    ("ctfalign",  "CTFAlign"),
]
METRICS  = ["F1", "AER"]
HIGHER_IS_BETTER = {"F1": True, "Precision": True, "Recall": True, "AER": False}

# Wong palette — maximally distinct ordering
WONG = ["#0072B2", "#D55E00", "#009E73", "#CC79A7", "#E69F00", "#56B4E9", "#F0E442", "#000000"]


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
            try:
                rows.append({
                    "lang_pair": parts[0],
                    "Precision": float(parts[2].replace(",", ".")),
                    "Recall":    float(parts[3].replace(",", ".")),
                    "F1":        float(parts[4].replace(",", ".")),
                    "AER":       float(parts[5].replace(",", ".")),
                })
            except ValueError:
                continue
    return pd.DataFrame(rows)


def load_mask_data(results_dir, model, granularity, mask_key, split):
    """Return DataFrame with columns [lang_pair, k, F1, AER, ...]."""
    pattern = os.path.join(
        results_dir,
        f"{METHOD}_mask={mask_key}_k=*",
        model, granularity,
        f"summary_best_{split}.tsv",
    )
    records = []
    for path in sorted(glob.glob(pattern)):
        m = re.search(r"_k=([\d.]+)", path)
        if not m:
            continue
        k = float(m.group(1))
        df = parse_summary_tsv(path)
        if df.empty:
            continue
        df["k"] = k
        records.append(df)
    return pd.concat(records, ignore_index=True) if records else pd.DataFrame()


def load_baseline(results_dir, model, granularity, split):
    path = os.path.join(results_dir, METHOD, model, granularity,
                        f"summary_best_{split}.tsv")
    if not os.path.exists(path):
        return None
    df = parse_summary_tsv(path)
    return df.set_index("lang_pair") if not df.empty else None


def plot_model(model_name, granularity, split, results_dir, outdir, show_legend=False):
    n_rows = len(METRICS)
    n_cols = len(MASKS)
    fig, axes = plt.subplots(n_rows, n_cols,
                             figsize=(4.5 * n_cols, 3.5 * n_rows),
                             sharey="row")

    baseline = load_baseline(results_dir, model_name, granularity, split)

    all_lps = set()
    mask_data = {}
    for mask_key, _ in MASKS:
        df = load_mask_data(results_dir, model_name, granularity, mask_key, split)
        mask_data[mask_key] = df
        if not df.empty:
            all_lps.update(df["lang_pair"].unique())
    lang_pairs = sorted(all_lps)
    lp_colors = {lp: WONG[i % len(WONG)] for i, lp in enumerate(lang_pairs)}

    for col, (mask_key, mask_label) in enumerate(MASKS):
        data = mask_data[mask_key]
        for row, metric in enumerate(METRICS):
            ax = axes[row, col]
            hib = HIGHER_IS_BETTER[metric]

            for lp in lang_pairs:
                color = lp_colors[lp]
                subset = data[data["lang_pair"] == lp].sort_values("k") if not data.empty else pd.DataFrame()
                if not subset.empty:
                    ax.plot(subset["k"], subset[metric], marker="o", markersize=4,
                            linewidth=1.5, color=color, label=lp)
                    best_row = subset.loc[subset[metric].idxmax() if hib else subset[metric].idxmin()]
                    ax.plot(best_row["k"], best_row[metric], marker="*",
                            markersize=12, color=color, zorder=5, linestyle="none")
                if baseline is not None and lp in baseline.index:
                    ax.axhline(baseline.loc[lp, metric], color=color,
                               linestyle="--", linewidth=1.0, alpha=0.5)

            if row == 0:
                ax.set_title(mask_label, fontsize=20)
            if col == 0:
                ax.set_ylabel(metric, fontsize=18)
            if row == n_rows - 1:
                ax.set_xlabel("k  /  w", fontsize=18)
            ax.tick_params(labelsize=15)
            for spine in ["top", "right"]:
                ax.spines[spine].set_visible(False)
            ax.grid(True, color="#dddddd", linewidth=0.5)

    fig.suptitle(f"{model_name} · {granularity} · {METHOD}", fontsize=18, fontweight="500")

    if show_legend:
        handles = [plt.Line2D([0], [0], color=lp_colors[lp], marker="o",
                              markersize=5, linewidth=1.5, label=lp)
                   for lp in lang_pairs]
        fig.legend(handles=handles, title="Lang pair", fontsize=15,
                   title_fontsize=16,
                   loc="lower center", ncol=len(lang_pairs),
                   bbox_to_anchor=(0.5, -0.04),
                   frameon=True, framealpha=0.9, edgecolor="#cccccc")
        plt.tight_layout(rect=[0, 0.06, 1, 1])
    else:
        plt.tight_layout()

    os.makedirs(outdir, exist_ok=True)
    outfile = os.path.join(outdir, f"k_sweep_combined_{model_name}_{granularity}_{split}.pdf")
    plt.savefig(outfile, bbox_inches="tight")
    plt.close()
    print(f"Saved: {outfile}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_name",  type=str, nargs="+",
                        default=["LaBSE", "Qwen3-Embedding-4B", "mmBERT-base"])
    parser.add_argument("--granularity", type=str, default="documents")
    parser.add_argument("--split",       type=str, default="dev")
    parser.add_argument("--results_dir", type=str, default="results")
    parser.add_argument("--outdir",      type=str, default="results")
    args = parser.parse_args()

    for model in args.model_name:
        show_legend = (model == "LaBSE")
        plot_model(model, args.granularity, args.split, args.results_dir, args.outdir,
                   show_legend=show_legend)


if __name__ == "__main__":
    main()
