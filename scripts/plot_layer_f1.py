"""
Plot F1 vs layer for simalign-argmax, one figure per model.
Each figure has two panels: sentences (left) and documents (right).
Each language pair is a separate line using the Wong palette.

Usage:
    python scripts/plot_layer_f1.py
    python scripts/plot_layer_f1.py --results_dir results --split dev --outdir results
"""

import argparse
import os
import re

import matplotlib.pyplot as plt
import matplotlib.ticker as ticker

MODELS = [
    ("Qwen3-Embedding-4B", "Qwen3-Embedding-4B"),
    ("mmBERT-base",        "mmBERT-base"),
    ("LaBSE",              "LaBSE"),
]

LANG_PAIRS = ["en-fr", "en-ro", "en-ja", "en-zh", "la-gr"]

# Wong color-blind-friendly palette — maximally distinct ordering
# (two blues and two orange-ish kept as far apart as possible)
WONG = ["#0072B2", "#D55E00", "#009E73", "#CC79A7", "#E69F00"]
LP_COLORS = {lp: WONG[i % len(WONG)] for i, lp in enumerate(LANG_PAIRS)}


def parse_layer_results(path):
    """Parse all layer rows from a {lang_pair}_{split}.txt file.
    Returns dict {layer: f1}."""
    results = {}
    with open(path, encoding="utf-8") as f:
        for line in f:
            parts = line.strip().replace("*", "").split()
            if len(parts) < 4:
                continue
            try:
                layer = int(parts[0])
                f1 = float(parts[3])
                results[layer] = f1
            except ValueError:
                continue
    return results


def load_model_data(results_dir, model, granularity, split):
    """Returns {lang_pair: {layer: f1}} for a given model/granularity."""
    data = {}
    gran_path = os.path.join(results_dir, "simalign-argmax", model, granularity)
    if not os.path.isdir(gran_path):
        return data
    for lp in LANG_PAIRS:
        path = os.path.join(gran_path, f"{lp}_{split}.txt")
        if os.path.exists(path):
            data[lp] = parse_layer_results(path)
    return data


def plot_model(model_key, model_label, results_dir, split, outdir):
    fig, axes = plt.subplots(2, 1, figsize=(10, 6), sharey=False)

    for ax, gran in zip(axes, ["sentences", "documents"]):
        # LaBSE-chunked has no sentence-level results; fall back to plain LaBSE
        lookup_key = "LaBSE" if (model_key == "LaBSE-chunked" and gran == "sentences") else model_key
        data = load_model_data(results_dir, lookup_key, gran, split)
        if not data:
            ax.text(0.5, 0.5, "no data", ha="center", va="center", transform=ax.transAxes,
                    color="#aaaaaa", fontsize=15)
        else:
            for lp, layer_f1 in sorted(data.items()):
                if not layer_f1:
                    continue
                xs = sorted(layer_f1)
                ys = [layer_f1[x] for x in xs]
                color = LP_COLORS.get(lp, "#000000")
                ax.plot(xs, ys, marker="o", markersize=3, linewidth=1.2,
                        color=color, label=lp)
                best_layer = max(layer_f1, key=layer_f1.get)
                ax.plot(best_layer, layer_f1[best_layer], marker="*",
                        markersize=10, color=color, zorder=5, linestyle="none")

        ax.set_title(gran, fontsize=16)
        ax.set_xlabel("Layer", fontsize=15)
        ax.set_ylabel("F1", fontsize=15)
        ax.tick_params(labelsize=14)
        ax.xaxis.set_major_locator(ticker.MaxNLocator(integer=True))
        ax.grid(True, color="#dddddd", linewidth=0.5)
        for spine in ["top", "right"]:
            ax.spines[spine].set_visible(False)

    # show shared legend only if LaBSE
    if model_key.startswith("LaBSE"):
        handles, labels = axes[0].get_legend_handles_labels()
        if not handles:
            handles, labels = axes[1].get_legend_handles_labels()
        if handles:
            fig.legend(handles, labels, title="Lang pair", fontsize=14,
                       loc="lower center", ncol=len(LANG_PAIRS),
                       bbox_to_anchor=(0.5, -0.04),
                       frameon=True, framealpha=0.9, edgecolor="#cccccc")
             

    fig.suptitle(model_label, fontsize=17, fontweight="500")
    plt.tight_layout(rect=[0, 0, 0.90, 1])

    os.makedirs(outdir, exist_ok=True)
    outfile = os.path.join(outdir, f"layer_f1_{model_key}_{split}.pdf")
    plt.savefig(outfile, bbox_inches="tight")
    plt.close()
    print(f"Saved: {outfile}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--results_dir", default="results")
    parser.add_argument("--split",       default="dev")
    parser.add_argument("--outdir",      default="results")
    args = parser.parse_args()

    for model_key, model_label in MODELS:
        plot_model(model_key, model_label, args.results_dir, args.split, args.outdir)


if __name__ == "__main__":
    main()
