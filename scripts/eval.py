import json
import pandas as pd
import numpy as np
import argparse
import os 
import xml.etree.ElementTree as ET
from collections import defaultdict
import sys
import csv



def parse_gold_labels(elem):
    gold_labels = []
    for sure_elem in elem.iter('sure'):
        if sure_elem.text:
            for a in sure_elem.text.split():
                i, j = map(int, a.split("-"))
                gold_labels.append((i - 1, j - 1))
    return gold_labels


def _align_to_set(align):
    """Normalize alignment to set of 'i-j' strings. Handles list of (i,j), [i,j], or 'i-j' strings."""
    if align is None or (isinstance(align, float) and np.isnan(align)):
        return set()
    result = set()
    for a in align:
        if isinstance(a, str):
            for b in align.split():
                result.add(b)  # already in 'i-j' format
        else:
            result.add(f"{a[0]}-{a[1]}")  # tuple/list format
    return result



def get_distance(pred_alignment, gold_alignment):
    if not pred_alignment or not gold_alignment:
        return [], []

    # map gold targets per source index
    gold_by_src = defaultdict(list)
    for i, j in gold_alignment:
        gold_by_src[i].append(j)

    rel_distances = []
    abs_distances = []

    for i, j_pred in pred_alignment:
        if i not in gold_by_src:
            continue  # no reference for this source word

        # nearest gold target
        j_gold = min(gold_by_src[i], key=lambda x: abs(x - j_pred))
        delta = j_pred - j_gold

        rel_distances.append(delta)
        abs_distances.append(abs(delta))

    return rel_distances, abs_distances

def get_f1_simalign(merged):
    # copied from SimAlign and adjusted for our case https://github.com/cisnlp/simalign/blob/ca1932a3655e54880f6f92b73c59100c171c31da/scripts/calc_align_score.py#L26
    total_hit = 0.
    p_hit = 0.
    s_hit = 0.
    surs_count = 0

    for _, row in merged.iterrows():
        sure_set = _align_to_set(row["sure_align"])
        prob_set = _align_to_set(row["sure_align"]) | _align_to_set(row["possible_align"])
        pred_set = _align_to_set(row["pred_align"])

        p_hit += len(pred_set & prob_set)
        s_hit += len(pred_set & sure_set)
        total_hit += len(pred_set)
        surs_count += len(sure_set)

    y_prec = round(p_hit / max(total_hit, 1.), 3)
    y_rec = round(s_hit / max(surs_count, 1.), 3)
    y_f1 = round(2. * y_prec * y_rec / max((y_prec + y_rec), 0.01), 3)
    aer = round(1 - (s_hit + p_hit) / (total_hit + surs_count), 3)

    return y_prec, y_rec, y_f1, aer


def get_f1(merged):
    # derived from SimAlign and adjusted for our case https://github.com/cisnlp/simalign/blob/ca1932a3655e54880f6f92b73c59100c171c31da/scripts/calc_align_score.py#L26
    total_hit = 0.0   # |gold ∩ pred| summed over all rows
    total_gold = 0.0  # |gold| summed
    total_pred = 0.0  # |pred| summed

    for _, row in merged.iterrows():
        gold_set = _align_to_set(row["sure_align"])
        pred_set = _align_to_set(row["pred_align"])
        total_gold += len(gold_set)
        total_pred += len(pred_set)
        total_hit += len(gold_set & pred_set)

    y_prec = round(total_hit / max(total_pred, 1.0), 3)
    y_rec = round(total_hit / max(total_gold, 1.0), 3)
    y_f1 = round(2.0 * y_prec * y_rec / max((y_prec + y_rec), 0.01), 3)
    aer = round(1.0 - (2.0 * total_hit) / max(total_gold + total_pred, 1.0), 3)

    return y_prec, y_rec, y_f1, aer


def save_google_sheets_summary(metrics, model_name, granularity, split, results_dir):
    """
    Save a summary CSV optimised for pasting into Google Sheets.

    Layout (mirrors the paper table):
      - Rows: one per language pair
      - Columns: Best Layer | Precision | Recall | F1 | AER
      - Best layer is determined by highest F1 (ties broken by lowest AER)
    """

    if not metrics:
        return

    try:
        layers_sorted = sorted(metrics.keys(), key=lambda x: int(x))
    except ValueError:
        layers_sorted = sorted(metrics.keys())

    all_langs = sorted({lg for l in metrics for lg in metrics[l]})

    summary_rows = []
    for lang in all_langs:
        # Collect (layer, metrics) pairs for this language
        candidates = [
            (layer, metrics[layer][lang])
            for layer in layers_sorted
            if lang in metrics[layer]
        ]
        if not candidates:
            continue

        # Best layer = highest F1, tie-break on lowest AER
        best_layer, best_vals = max(
            candidates,
            key=lambda x: (x[1]['F1'], -x[1]['AER'])
        )

        summary_rows.append({
            'Language Pair': lang,
            'Best Layer': best_layer,
            'Precision': best_vals['Precision'],
            'Recall':    best_vals['Recall'],
            'F1':        best_vals['F1'],
            'AER':       best_vals['AER'],
        })

    os.makedirs(results_dir, exist_ok=True)
    # Use .tsv (tab-separated) so Google Sheets imports numbers correctly
    # without any locale-dependent comma/period confusion.
    summary_path = os.path.join(results_dir, f"summary_best_{split}.tsv")

    fieldnames = ['Language Pair', 'Best Layer', 'Precision', 'Recall', 'F1', 'AER']
    with open(summary_path, 'w', newline='', encoding='utf-8') as f:
        # Write metadata header rows (easily skippable in Sheets)
        f.write(f"# Model: {model_name}\n")
        f.write(f"# Granularity: {granularity}\n")
        f.write(f"# Split: {split}\n")
        f.write(f"# Selection criterion: best F1 (tie-break: lowest AER)\n")
        writer = csv.DictWriter(f, fieldnames=fieldnames, delimiter='\t')
        writer.writeheader()
        # Explicitly format floats to 3 d.p. strings so Sheets always
        # parses them as decimals regardless of system locale.
        for row in summary_rows:
            writer.writerow({
                'Language Pair': row['Language Pair'],
                'Best Layer':    row['Best Layer'],
                'Precision':     f"{row['Precision']:.3f}".replace('.', ','),
                'Recall':        f"{row['Recall']:.3f}".replace('.', ','),
                'F1':            f"{row['F1']:.3f}".replace('.', ','),
                'AER':           f"{row['AER']:.3f}".replace('.', ','),
            })

    print(f"\nGoogle Sheets summary saved to: {summary_path}")
    # Also print it to console for quick inspection
    print(f"\n{'Language Pair':<16} {'Best Layer':>10} {'Precision':>10} {'Recall':>10} {'F1':>10} {'AER':>10}")
    print("-" * 68)
    for row in summary_rows:
        print(
            f"{row['Language Pair']:<16}"
            f"{str(row['Best Layer']):>10}"
            f"{row['Precision']:>10.3f}"
            f"{row['Recall']:>10.3f}"
            f"{row['F1']:>10.3f}"
            f"{row['AER']:>10.3f}"
        )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--path_to_preds_folder", type=str, default="preds/simalign-argmax/")
    parser.add_argument("--path_to_gold_folder", type=str, default="data/")
    parser.add_argument("--model_name", type=str, required=True)
    parser.add_argument("--granularity", type=str, required=True)
    parser.add_argument("--lang_pair", type=str)
    parser.add_argument("--layer", type=str,) # this should be required once we know the best layer of a model
    parser.add_argument("--split", type=str, default="dev")
    args = parser.parse_args()

    layer = args.layer
    path_to_preds_folder = args.path_to_preds_folder
    path_to_gold_folder = args.path_to_gold_folder
    model_name = args.model_name
    granularity = args.granularity
    lang_pair = args.lang_pair
    split = args.split

    # path to gold structure: data/{granularity}/{langpair}/{split}.json
    df_gold = pd.DataFrame()
    gran_path = os.path.join(path_to_gold_folder, granularity)
    for lang_pair_folder in os.listdir(gran_path):
        if lang_pair and lang_pair not in lang_pair_folder:
            continue
        split_path = os.path.join(gran_path, lang_pair_folder, f"{split}.json")
        if not os.path.exists(split_path):
            continue
        df_gold_single = pd.read_json(split_path, lines=True)
        df_gold = pd.concat([df_gold, df_gold_single])


    # For each layer, maintain a separate df in the same shape as df_layer
    df_layers = {}  # Maps layer name to its dataframe
    counts_per_layer = {}
    counts_per_lang_pair = {}

    # path to preds structure: preds/{model_name}/{layer}/{granularity}/{langpair}/{split}.json
    layer_root = os.path.join(path_to_preds_folder, model_name) # model name must be given in the command line
    for layer_folder in os.listdir(layer_root):

        layer_name = str(layer_folder).strip('/')
        if layer and layer_name != layer:
            continue
        layer_path = os.path.join(layer_root, layer_folder, granularity) # granularity must be given in the command line
        if not os.path.exists(layer_path):
            continue
        layer_sample_count = 0
        layer_df = pd.DataFrame()
        for lang_pair_folder in os.listdir(layer_path):
            if lang_pair and lang_pair not in lang_pair_folder:
                continue
            lang_pair_key = str(lang_pair_folder)
            if lang_pair_key not in counts_per_lang_pair:
                counts_per_lang_pair[lang_pair_key] = 0
            lang_path = os.path.join(layer_path, lang_pair_folder)
            split_path = os.path.join(lang_path, f"{split}.json")

            if not os.path.exists(split_path):
                continue
            df = pd.read_json(split_path, lines=True)
            df['layer'] = layer_name
            
            layer_df = pd.concat([layer_df, df])

            count = len(df)
            layer_sample_count += count
            counts_per_lang_pair[lang_pair_key] += count
        # Save the dataframe for this layer
        df_layers[layer_name] = layer_df
        counts_per_layer[layer_name] = layer_sample_count

    # After populating df_layers, assert that all layers have the same number of samples
    if counts_per_layer:
        sample_counts = list(counts_per_layer.values())
        """
        assert all(x == sample_counts[0] for x in sample_counts), (
            f"Not all layers have the same number of samples: {counts_per_layer}"
        )"""
        print("Samples per layer:")
        for layer, count in counts_per_layer.items():
            print(f"  Layer {layer}: {count} samples")
        print("\nSamples per language pair:")
        for lang_pair, count in counts_per_lang_pair.items():
            print(f"  Language pair {lang_pair}: {count} samples")

    metrics = {}
    for layer in df_layers:
        if df_layers[layer].empty:
            continue

        merged = pd.merge(
            df_layers[layer][['sent_id', 'doc_id', 'lang', 'pred_align']],
            df_gold[['sent_id', 'doc_id', 'lang', 'sure_align', 'possible_align']],
            on=['doc_id', 'sent_id', 'lang']
        )

        langs = pd.unique(merged['lang']).tolist()

        for lang in langs:
            
            merged_subset_by_lang = merged[merged['lang'] == lang]

            y_prec, y_rec, y_f1, aer = get_f1_simalign(merged_subset_by_lang)

            if layer not in metrics:
                metrics[layer] = {}

            metrics[layer][lang] = {
                'Precision': y_prec,
                'Recall': y_rec,
                'F1': y_f1,
                'AER': aer,
                }

    # Determine results_dir (based on first lang processed — same root for summary)
    results_dir = os.path.join('results/', layer_root.split('/')[1], layer_root.split('/')[2], granularity)

    # Print results as pretty table and save per-language txt files
    if metrics:
        try:
            layers_sorted = sorted(metrics.keys(), key=lambda x: int(x))
        except ValueError:
            layers_sorted = sorted(metrics.keys(), key=lambda x: str(x))

        all_langs = sorted({lg for l in metrics for lg in metrics[l]})

        for lang in all_langs:

            # Find best values per metric for this language across all layers
            lang_values = [metrics[l][lang] for l in metrics if lang in metrics[l]]
            best = {
                'Precision': max(v['Precision'] for v in lang_values),
                'Recall':    max(v['Recall']    for v in lang_values),
                'F1':        max(v['F1']        for v in lang_values),
                'AER':       min(v['AER']       for v in lang_values),
            }

            def fmt(val, metric):
                if val == best[metric]:
                    return f"{'*' + f'{val:.3f}' + '*':>10}"
                return f"{val:>10.3f}"

            header = (
                f"{'Layer':<10}"
                f"{'Precision':>10}"
                f"{'Recall':>10}"
                f"{'F1':>10}"
                f"{'AER':>10}"
            )
            lines = [header, "-" * len(header)]

            for layer in layers_sorted:
                if lang not in metrics[layer]:
                    continue
                v = metrics[layer][lang]
                row = (
                    f"{str(layer):<10}"
                    f"{fmt(v['Precision'], 'Precision')}"
                    f"{fmt(v['Recall'],    'Recall')}"
                    f"{fmt(v['F1'],        'F1')}"
                    f"{fmt(v['AER'],       'AER')}"
                )
                lines.append(row)

            # Prepare summary details
            summary_lines = [
                f"Model: {model_name}",
                f"Granularity: {granularity}",
                f"Language Pair: {lang}",
                "",
            ]
            summary_lines.extend(lines)

            # Print to console
            print(f"\nAlignment Evaluation Results — {lang}:")
            for l in summary_lines:
                print(l)

            # Save per-language txt file
            os.makedirs(results_dir, exist_ok=True)
            result_file = os.path.join(
                results_dir,
                f"{lang}_{split}.txt"
            )
            with open(result_file, "w", encoding="utf-8") as f:
                for l in summary_lines:
                    f.write(l + "\n")
            print(f"Results saved to: {result_file}")

        # ---------------------------------------------------------------
        # NEW: Save Google Sheets-friendly summary CSV with best per lang
        # ---------------------------------------------------------------
        save_google_sheets_summary(metrics, model_name, granularity, split, results_dir)


if __name__ == "__main__":
    main()
