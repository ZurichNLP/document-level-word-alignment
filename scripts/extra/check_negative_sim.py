"""
Check whether saved similarity matrices contain negative values,
scanning only the best layer per (model, lang_pair) at document level,
as defined by best_layers_per_lp_and_model_docs in get_predictions.py.

For (model, lang_pair) combinations not in the dict, the modal best layer
across known language pairs for that model is used as a fallback.

Usage:
    python scripts/check_negative_sim.py
    python scripts/check_negative_sim.py --sim_matrices_path wmt/similarity_matrices
"""

import argparse
import os
from collections import Counter

import numpy as np
import pandas as pd

# Mirrors best_layers_per_lp_and_model_docs in get_predictions.py
BEST_LAYERS = {
    "en-fr": {"mmBERT-base": 15, "LaBSE": 11, "Qwen3-Embedding-4B": 19},
    "en-ro": {"mmBERT-base": 17, "LaBSE":  8, "Qwen3-Embedding-4B": 20},
    "en-ja": {"mmBERT-base": 15, "LaBSE":  8, "Qwen3-Embedding-4B": 20},
    "en-zh": {"mmBERT-base": 15, "LaBSE":  8, "Qwen3-Embedding-4B": 20},
    "la-gr": {"mmBERT-base": 14, "LaBSE":  8, "Qwen3-Embedding-4B": 21},
}


def modal_best_layer(model):
    """Return the most common best layer for this model across all known lang pairs."""
    counts = Counter(
        layers[model]
        for layers in BEST_LAYERS.values()
        if model in layers
    )
    return counts.most_common(1)[0][0] if counts else None


def best_layer_for(model, lang_pair):
    lp_dict = BEST_LAYERS.get(lang_pair, {})
    if model in lp_dict:
        return lp_dict[model]
    return modal_best_layer(model)


def check_file(path):
    """Return list of (sent_id, min_value) for records with any negative similarity."""
    hits = []
    df = pd.read_json(path, lines=True)
    if "similarity_matrices" not in df.columns:
        return hits
    for _, row in df.iterrows():
        mat = np.array(row["similarity_matrices"], dtype=float)
        mn = mat.min()
        if mn < 0:
            hits.append((row.get("sent_id", "?"), float(mn)))
    return hits


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--sim_matrices_path", default="similarity_matrices")
    args = parser.parse_args()
    root = args.sim_matrices_path

    total_files = 0
    total_records = 0
    files_with_negatives = 0
    records_with_negatives = 0

    for model in sorted(os.listdir(root)):
        model_path = os.path.join(root, model)
        if not os.path.isdir(model_path):
            continue

        doc_path = os.path.join(model_path, "documents")  # won't exist in layer-first layout

        # Layout: {root}/{model}/{layer}/documents/{lang_pair}/
        for layer_str in sorted(os.listdir(model_path)):
            layer_path = os.path.join(model_path, layer_str)
            if not os.path.isdir(layer_path):
                continue
            gran_path = os.path.join(layer_path, "documents")
            if not os.path.isdir(gran_path):
                continue

            try:
                layer_int = int(layer_str)
            except ValueError:
                continue

            for lp in sorted(os.listdir(gran_path)):
                lp_path = os.path.join(gran_path, lp)
                if not os.path.isdir(lp_path):
                    continue

                target = best_layer_for(model, lp)
                if target is None or layer_int != target:
                    continue

                for fname in sorted(os.listdir(lp_path)):
                    if not fname.endswith(".json"):
                        continue
                    fpath = os.path.join(lp_path, fname)
                    total_files += 1
                    df = pd.read_json(fpath, lines=True)
                    total_records += len(df)
                    hits = check_file(fpath)
                    if hits:
                        files_with_negatives += 1
                        records_with_negatives += len(hits)
                        print(f"  ⚠  {model}/{layer_str}/documents/{lp}/{fname}")
                        for sent_id, mn in hits:
                            print(f"       sent_id={sent_id}  min={mn:.6f}")

    print(f"\nSummary: {total_files} files, {total_records} records scanned "
          f"(best layer per model/lang pair, documents only).")
    if files_with_negatives:
        print(f"⚠  {files_with_negatives} files / {records_with_negatives} records contain negative values.")
    else:
        print("✅ No negative values found.")


if __name__ == "__main__":
    main()
