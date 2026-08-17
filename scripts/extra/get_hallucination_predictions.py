import os
import argparse
import pandas as pd


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--path_to_preds_folder", type=str, default="preds/simalign-argmax/")
    parser.add_argument("--output_folder",        type=str, default="hallucination_preds/")
    parser.add_argument("--model_name",           type=str, required=True)
    parser.add_argument("--granularity",          type=str, required=True)
    parser.add_argument("--split",                type=str, default="test")
    parser.add_argument("--lang_pair",            type=str)
    args = parser.parse_args()

    method_label = os.path.basename(args.path_to_preds_folder.rstrip('/'))
    model_root = os.path.join(args.path_to_preds_folder, args.model_name)

    for layer_folder in os.listdir(model_root):
        layer_path = os.path.join(model_root, layer_folder)
        for gran_folder in os.listdir(layer_path):
            if gran_folder != args.granularity:
                continue
            gran_path = os.path.join(layer_path, gran_folder)
            for lp_folder in os.listdir(gran_path):
                if args.lang_pair and lp_folder != args.lang_pair:
                    continue
                lp_path = os.path.join(gran_path, lp_folder)
                for split_file in os.listdir(lp_path):
                    if args.split not in split_file:
                        continue

                    df = pd.read_json(os.path.join(lp_path, split_file), lines=True)

                    pred_labels_a, pred_labels_b = [], []
                    for _, row in df.iterrows():
                        src_words = row["text_a"].split()
                        tgt_words = row["text_b"].split()
                        aligned_src = {i for i, j in row["pred_align"]}
                        aligned_tgt = {j for i, j in row["pred_align"]}
                        pred_labels_a.append([0 if i in aligned_src else 1 for i in range(len(src_words))])
                        pred_labels_b.append([0 if j in aligned_tgt else 1 for j in range(len(tgt_words))])

                    df["pred_labels_a"] = pred_labels_a
                    df["pred_labels_b"] = pred_labels_b
                    df = df.drop(columns=["pred_align"])

                    out_dir = os.path.join(
                        args.output_folder, method_label,
                        args.model_name, layer_folder, gran_folder, lp_folder
                    )
                    os.makedirs(out_dir, exist_ok=True)
                    outpath = os.path.join(out_dir, split_file)
                    df.to_json(outpath, lines=True, orient="records", force_ascii=False)
                    print(f"✅ Saved hallucination predictions to: {outpath}")


if __name__ == "__main__":
    main()
