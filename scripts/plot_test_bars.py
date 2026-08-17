"""
Horizontal grouped bar chart from test-set results.
One subplot per language pair; bars grouped by model; one bar per approach.

Usage:
    python scripts/plot_test_bars.py
    python scripts/plot_test_bars.py --metric AER --outfile results/test_bars_aer.pdf
"""

import argparse
import os
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches

# ── Data sources (mirrors make_test_table.py) ─────────────────────────────────
LANG_PAIRS = ["en-fr", "en-ro", "en-ja", "en-zh", "la-gr", "en-cz"]

MODELS = [
    ("LaBSE",              "LaBSE"),
    ("mmBERT-base",        "mmBERT"),
    ("Qwen3-Embedding-4B", "Qwen"),
]

APPROACHES = [
    ("MDPAlign + Itermax (fuzzy)",  "simalign-itermax_max_count=2_mask=mdpalign_fuzzy_k=150.0", "simalign-itermax_max_count=2_mask=mdpalign_fuzzy_k=150.0"),
    ("MDPAlign + Argmax (fuzzy)",   "simalign-argmax_mask=mdpalign_fuzzy_k=150.0",              "simalign-argmax_mask=mdpalign_fuzzy_k=150.0"),
    ("CTFAlign + Itermax",          "simalign-itermax_max_count=2_mask=ctfalign_k=8.0",    "simalign-itermax_max_count=2_mask=ctfalign_k=8.0"),
    ("CTFAlign + Argmax",           "simalign-argmax_mask=ctfalign_k=8.0",                 "simalign-argmax_mask=ctfalign_k=8.0"),
]

APPROACH_COLORS = [
    "#fdb863",  # MDPAlign fuzzy itermax  — light orange
    "#e66101",  # MDPAlign fuzzy argmax   — dark orange
    "#b2abd2",  # CTFAlign itermax        — light purple
    "#5e3c99",  # CTFAlign argmax         — dark purple
]
METRICS = {"P": 0, "R": 1, "F1": 2, "AER": 3}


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


def get_result(results_dir, method_folder, model, lang_pair, split="test",
               granularity="documents"):
    path = os.path.join(results_dir, method_folder, model, granularity,
                        f"{lang_pair}_{split}.txt")
    return parse_result_file(path) if os.path.exists(path) else None



def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--results_dir", default="results")
    parser.add_argument("--split",       default="test")
    parser.add_argument("--metric",      default="F1", choices=["P","R","F1","AER"])
    parser.add_argument("--outfile",     default=None)
    args = parser.parse_args()
    if args.outfile is None:
        args.outfile = f"results/test_bars_{args.metric.lower()}.pdf"

    m_idx   = METRICS[args.metric]
    higher  = args.metric != "AER"

    # Collect data[lang_pair][model_key][approach_label] = value or None
    data = {lp: {mk: {} for mk, _ in MODELS} for lp in LANG_PAIRS}
    for ap_label, ap_folder, _ in APPROACHES:
        for model_key, _ in MODELS:
            for lp in LANG_PAIRS:
                r = get_result(args.results_dir, ap_folder, model_key, lp, args.split)
                data[lp][model_key][ap_label] = r[m_idx] if r else None


    n_lp      = len(LANG_PAIRS)
    n_models  = len(MODELS)
    n_ap      = len(APPROACHES)
    bar_h     = 0.10
    group_gap = 0.12   # gap between model groups
    group_h   = n_ap * bar_h + group_gap

    ncols = 3
    nrows = (n_lp + ncols - 1) // ncols
    fig, axes = plt.subplots(nrows, ncols, sharey=True, sharex=True,
                             figsize=(5.5 * ncols, group_h * n_models * nrows * 2.4 + 0.5 * nrows))

    # Load document-level SimAlign + Argmax (gray background) for each model
    doc_simalign = {}
    for model_key, _ in MODELS:
        doc_simalign[model_key] = {}
        for lp in LANG_PAIRS:
            r = get_result(args.results_dir, "simalign-argmax", model_key, lp, args.split)
            doc_simalign[model_key][lp] = r[m_idx] if r else None

    # Load sentence-level SimAlign + Argmax for each model
    sent_vals = {}
    for model_key, _ in MODELS:
        sent_vals[model_key] = {}
        for lp in LANG_PAIRS:
            r = get_result(args.results_dir, "simalign-argmax", model_key, lp,
                           args.split, granularity="sentences")
            sent_vals[model_key][lp] = r[m_idx] if r else None

    for ax_idx, lp in enumerate(LANG_PAIRS):
        ax = axes[ax_idx // ncols][ax_idx % ncols]

        yticks, ylabels = [], []
        for mi, (model_key, model_label) in enumerate(MODELS):
            group_base = mi * group_h
            y_lo = group_base - bar_h * 0.3
            y_hi = group_base + (n_ap - 1) * bar_h + bar_h * 0.3 + bar_h * 0.85 / 2

            # Band showing doc-level SimAlign + Argmax baseline
            sv_doc = doc_simalign[model_key][lp]
            if sv_doc is not None:
                ax.fill_betweenx([y_lo, y_hi], 0, sv_doc,
                                 color="#888888", alpha=0.35, zorder=0)

            for ai, (ap_label, _, _) in enumerate(APPROACHES):
                y = group_base + ai * bar_h
                val = data[lp][model_key][ap_label]
                color = APPROACH_COLORS[ai]
                if val is not None:
                    ax.barh(y, val, height=bar_h * 0.85,
                            color=color, alpha=0.88, left=0)
                    ax.text(val + 0.005, y, f"{val:.3f}",
                            va="center", ha="left", fontsize=11,
                            color="#333333")
                else:
                    ax.barh(y, 0, height=bar_h * 0.85, color="#b2abd2", alpha=0.3)

            # Sentence-level reference line spanning the model group
            sv = sent_vals[model_key][lp]
            if sv is not None:
                ax.plot([sv, sv], [y_lo, y_hi], color="#333333",
                        linewidth=1.2, linestyle="--", zorder=5)

            # Model label at the centre of its group
            group_centre = group_base + (n_ap - 1) * bar_h / 2
            yticks.append(group_centre)
            ylabels.append(model_label)

        col = ax_idx % ncols
        row = ax_idx // ncols
        ax.set_yticks(yticks)
        ax.set_yticklabels(ylabels, fontsize=11, rotation=90, va="center")
        if col != 0:
            ax.tick_params(labelleft=False)
        if row == nrows - 1:
            ax.set_xlabel(args.metric, fontsize=12)
        ax.tick_params(axis="x", labelsize=10)
        ax.set_title(lp, fontsize=13, fontweight="500")
        ax.set_xlim(0, 1.0)
        for spine in ["top", "right"]:
            ax.spines[spine].set_visible(False)
        ax.grid(axis="x", color="#dddddd", linewidth=0.5)
        ax.invert_yaxis()

    # Hide unused subplots
    for ax_idx in range(n_lp, nrows * ncols):
        axes[ax_idx // ncols][ax_idx % ncols].set_visible(False)

    # Shared legend
    from matplotlib.lines import Line2D
    handles = [mpatches.Patch(color=APPROACH_COLORS[i], label=APPROACHES[i][0], alpha=0.88)
               for i in range(n_ap)]
    handles.append(mpatches.Patch(color="#888888", alpha=0.35,
                                  label="Document-level SimAlign + Argmax (baseline)"))
    handles.append(Line2D([0],[0], color="#5e3c99", linewidth=1.2, linestyle="--",
                          label="Sentence-level SimAlign + Argmax"))
    fig.legend(handles=handles, fontsize=12, title_fontsize=13,
               loc="lower center", ncol=3, bbox_to_anchor=(0.5, -0.02),
               frameon=True, framealpha=0.9, edgecolor="#cccccc")

    plt.tight_layout(rect=[0, 0.06, 1, 1])
    plt.savefig(args.outfile, bbox_inches="tight")
    plt.close()
    print(f"Saved: {args.outfile}")


if __name__ == "__main__":
    main()
