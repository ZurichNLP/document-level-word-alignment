import os
import argparse
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.metrics import roc_auc_score


def compute_metrics(gold_labels_list, pred_labels_list):
    """
    Compute token-level and sentence-level F1 given lists of per-record label arrays.
    Punctuation tokens (gold == -1) are excluded from token-level evaluation.
    A record is sentence-level hallucinated if any non-punct token has gold/pred == 1.
    Returns a dict of metrics.
    """
    tp = fp = fn = 0
    sent_tp = sent_fp = sent_fn = 0
    gold_strengths, pred_strengths = [], []

    for gold, pred in zip(gold_labels_list, pred_labels_list):
        gold = np.array(gold, dtype=float)
        pred = np.array(pred, dtype=float)

        # exclude punctuation
        keep = gold != -1.0
        gold_k = gold[keep]
        pred_k = pred[keep]

        tp += int(((pred_k == 1) & (gold_k == 1)).sum())
        fp += int(((pred_k == 1) & (gold_k == 0)).sum())
        fn += int(((pred_k == 0) & (gold_k == 1)).sum())

        gold_hal = int((gold_k == 1).any())
        pred_hal = int((pred_k == 1).any())
        if gold_hal == 1:
            if pred_hal == 1:
                sent_tp += 1
            else:
                sent_fn += 1
        else:
            if pred_hal == 1:
                sent_fp += 1

        n = len(gold_k)
        gold_strengths.append(float((gold_k == 1).sum()) / n if n > 0 else 0.0)
        pred_strengths.append(float(pred_k.mean()) if n > 0 else 0.0)

    def prf(tp, fp, fn):
        p = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        r = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f = 2 * p * r / (p + r) if (p + r) > 0 else 0.0
        return p, r, f

    tok_p, tok_r, tok_f1 = prf(tp, fp, fn)
    sent_p, sent_r, sent_f1 = prf(sent_tp, sent_fp, sent_fn)
    spearman, spearman_p = stats.spearmanr(gold_strengths, pred_strengths)

    # Token-level ROC AUC (requires binary gold; skip if only one class present)
    all_gold = np.concatenate([
        np.array(g, dtype=float)[np.array(g, dtype=float) != -1.0]
        for g in gold_labels_list
    ])
    all_pred = np.concatenate([
        np.array(p, dtype=float)[np.array(g, dtype=float) != -1.0]
        for g, p in zip(gold_labels_list, pred_labels_list)
    ])
    try:
        tok_auc = roc_auc_score((all_gold == 1).astype(int), all_pred)
    except ValueError:
        tok_auc = float('nan')

    # Document/sentence-level ROC AUC: max pred score per record vs binary gold
    doc_gold = np.array([(np.array(g, dtype=float)[np.array(g, dtype=float) != -1.0] == 1).any()
                          for g in gold_labels_list], dtype=int)
    doc_pred = np.array([np.array(p, dtype=float)[np.array(g, dtype=float) != -1.0].max()
                          if len(np.array(p, dtype=float)[np.array(g, dtype=float) != -1.0]) > 0
                          else 0.0
                          for g, p in zip(gold_labels_list, pred_labels_list)])
    try:
        doc_auc = roc_auc_score(doc_gold, doc_pred) if doc_gold.sum() > 0 and (1 - doc_gold).sum() > 0 else float('nan')
    except ValueError:
        doc_auc = float('nan')

    return {
        'token_precision': tok_p, 'token_recall': tok_r, 'token_f1': tok_f1,
        'sent_precision':  sent_p, 'sent_recall':  sent_r, 'sent_f1':  sent_f1,
        'token_roc_auc':   tok_auc,
        'doc_roc_auc':     doc_auc,
        'spearman': spearman, 'spearman_p': spearman_p,
        'n_records': len(gold_labels_list),
        'pct_hal_tokens_gold': sum((np.array(g, dtype=float) == 1).sum() for g in gold_labels_list) /
                               max(sum((np.array(g, dtype=float) != -1).sum() for g in gold_labels_list), 1),
        'pct_hal_tokens_pred': sum((np.array(p, dtype=float) == 1).sum() for p in pred_labels_list) /
                               max(sum((np.array(g, dtype=float) != -1).sum() for g in gold_labels_list), 1),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--hallucination_preds_folder", type=str, required=True,
                        help="e.g. wmt/continuous_preds_full/ctfalign_argmax_width=8/")
    parser.add_argument("--gold_folder",  type=str, required=True,
                        help="e.g. wmt/ or wmt/processed/")
    parser.add_argument("--model_name",   type=str, required=True)
    parser.add_argument("--granularity",  type=str, required=True)
    parser.add_argument("--split",        type=str, default="test")
    parser.add_argument("--lang_pair",    type=str)
    parser.add_argument("--side",         type=str, default="both", choices=["source", "target", "both"],
                        help="Which side to evaluate: source (omissions), target (additions), or both")
    args = parser.parse_args()

    model_root = os.path.join(args.hallucination_preds_folder, args.model_name)

    results = []

    for layer_folder in sorted(os.listdir(model_root)):
        layer_path = os.path.join(model_root, layer_folder)
        for gran_folder in os.listdir(layer_path):
            if gran_folder != args.granularity:
                continue
            gran_path = os.path.join(layer_path, gran_folder)
            for lp_folder in os.listdir(gran_path):
                if args.lang_pair and lp_folder != args.lang_pair:
                    continue

                pred_file = os.path.join(gran_path, lp_folder, f"{args.split}.json")
                gold_file = os.path.join(args.gold_folder, args.granularity, lp_folder, f"{args.split}.json")

                if not os.path.exists(pred_file):
                    continue
                if not os.path.exists(gold_file):
                    print(f"  ⚠ Gold file not found: {gold_file}")
                    continue

                preds = pd.read_json(pred_file, lines=True)
                gold  = pd.read_json(gold_file,  lines=True)

                gold_index = gold.set_index("sent_id")

                sides = ["source", "target"] if args.side == "both" else [args.side]
                for side in sides:
                    label_col = "labels_a" if side == "source" else "labels_b"
                    pred_col  = "pred_labels_a" if side == "source" else "pred_labels_b"

                    gold_labels, pred_labels = [], []
                    for _, row in preds.iterrows():
                        if row["sent_id"] not in gold_index.index:
                            continue
                        g = gold_index.loc[row["sent_id"], label_col]
                        gold_labels.append(g)
                        pred_labels.append(row[pred_col])

                    if not gold_labels:
                        print(f"  ⚠ No matching records for {lp_folder} layer={layer_folder}")
                        continue

                    m = compute_metrics(gold_labels, pred_labels)
                    results.append({
                        'lang_pair': lp_folder, 'layer': layer_folder, 'side': side, **m
                    })
                    print(
                        f"{lp_folder} | layer={layer_folder} | {side} | "
                        f"tok F1={m['token_f1']:.4f} (P={m['token_precision']:.4f} R={m['token_recall']:.4f}) | "
                        f"sent F1={m['sent_f1']:.4f} | "
                        f"tok AUC={m['token_roc_auc']:.4f} | doc AUC={m['doc_roc_auc']:.4f} | "
                        f"spearman={m['spearman']:.4f} | "
                        f"n={m['n_records']} | %hal gold={m['pct_hal_tokens_gold']:.3f} pred={m['pct_hal_tokens_pred']:.3f}"
                    )

    if not results:
        print("No results computed — check paths and that gold files contain labels_a/labels_b.")


if __name__ == "__main__":
    main()
