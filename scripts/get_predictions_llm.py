"""
Predict word alignments using an LLM via the OpenAI API.

Input:  same data as get_sim_matrices.py  (data/{gran}/{lang_pair}/{split}.json)
Output: same format as get_predictions.py (preds/llm-wordalign/{model}/{0}/{gran}/{lang_pair}/{split}.json)
        Each record keeps all input fields and adds pred_align: list of [i, j] pairs (0-indexed).

Layer is fixed to "0" (layers are irrelevant in this setup) so eval.py can consume the output unchanged.

The one-shot example is the first sentence of the dev split for each language pair.
If no dev split exists (en-cz), the few-shot turn is omitted.
Note: when --split dev is used, the first record appears in both the prompt and the evaluation set.

Usage:
    export OPENAI_API_KEY=...
    python scripts/get_predictions_llm.py --granularity sentences --split test
    python scripts/get_predictions_llm.py --granularity documents --lang_pair en-fr --split test
"""

import argparse
import json
import os
import time
from collections import defaultdict

import pandas as pd
from openai import OpenAI
from pydantic import BaseModel

MODEL_NAME = "gpt-5.4-mini-2026-03-17"
LAYER      = "0"
METHOD     = "llm-wordalign"
SKIP_PAIRS = {"en-gr", "pt-gr"}

SYSTEM_MSG = "You are a helpful AI assistant for word alignment."


# ── Pydantic schema for structured output ────────────────────────────────────

class AlignmentPair(BaseModel):
    source_idx: int
    target_idxs: list[int]


class AlignmentOutput(BaseModel):
    alignments: list[AlignmentPair]


# ── Prompt helpers ────────────────────────────────────────────────────────────

def format_sentence(text: str) -> str:
    return " ".join(f"{w}_{i}" for i, w in enumerate(text.split()))


def build_user_message(text_a: str, text_b: str) -> str:
    return (
        "Please give me the word alignment information between the following two texts. The parallel texts:\n"
        f"{format_sentence(text_a)}\n"
        f"{format_sentence(text_b)}"
    )


def sure_align_to_assistant_msg(sure_align) -> str:
    """Convert a sure_align string ('i-j i-j ...') to a structured output JSON string."""
    pairs: list[tuple[int, int]] = []
    if sure_align and isinstance(sure_align, str):
        for token in sure_align.strip().split():
            parts = token.split("-")
            if len(parts) == 2:
                try:
                    pairs.append((int(parts[0]), int(parts[1])))
                except ValueError:
                    continue

    grouped: dict[int, list[int]] = defaultdict(list)
    for i, j in sorted(pairs):
        grouped[i].append(j)

    return json.dumps({
        "alignments": [
            {"source_idx": i, "target_idxs": js}
            for i, js in sorted(grouped.items())
        ]
    })


def load_fewshot(lang_pair: str, data_path: str) -> tuple[str, str]:
    """Return (user_msg, assistant_msg) for the first dev sentence.
    Falls back to en-fr if no dev split exists for the given language pair."""
    for lp in (lang_pair, "en-fr"):
        dev_path = os.path.join(data_path, "sentences", lp, "dev.json")
        if not os.path.exists(dev_path):
            continue
        df = pd.read_json(dev_path, lines=True)
        if df.empty:
            continue
        row = df.iloc[0]
        return (
            build_user_message(row["text_a"], row["text_b"]),
            sure_align_to_assistant_msg(row.get("sure_align", "")),
        )
    raise FileNotFoundError(
        f"No dev split found for {lang_pair} or en-fr in {data_path}/sentences/"
    )


# ── Prediction ────────────────────────────────────────────────────────────────

def predict(client: OpenAI, text_a: str, text_b: str,
            fewshot: tuple[str, str],
            max_retries: int = 3,
            log: list | None = None) -> list[tuple[int, int]]:
    messages: list[dict] = [
        {"role": "system",    "content": SYSTEM_MSG},
        {"role": "user",      "content": fewshot[0]},
        {"role": "assistant", "content": fewshot[1]},
        {"role": "user",      "content": build_user_message(text_a, text_b)},
    ]

    for attempt in range(max_retries):
        try:
            resp = client.beta.chat.completions.parse(
                model=MODEL_NAME,
                messages=messages,
                response_format=AlignmentOutput,
                temperature=0.0,
            )
            output: AlignmentOutput = resp.choices[0].message.parsed
            pairs = set()
            for pair in output.alignments:
                for tgt in pair.target_idxs:
                    pairs.add((pair.source_idx, tgt))
            result = sorted(pairs)
            if log is not None:
                log.append({"messages": messages, "response": resp.choices[0].message.content, "result": result})
            return result
        except Exception as e:
            if attempt < max_retries - 1:
                time.sleep(2 ** attempt)
            else:
                print(f"    ⚠ Failed after {max_retries} attempts: {e}")
                if log is not None:
                    log.append({"messages": messages, "response": f"ERROR: {e}", "result": []})
                return []
    return []


# ── Main ──────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--granularity", type=str, required=True,
                        choices=["sentences", "documents"])
    parser.add_argument("--lang_pair",   type=str)
    parser.add_argument("--split",       type=str, default="dev")
    parser.add_argument("--data_path",   type=str, default="data")
    parser.add_argument("--preds_path",  type=str, default="preds")
    parser.add_argument("--n_examples",  type=int, default=None,
                        help="Process only the first N records per language pair (e.g. 3 for a sanity check)")
    args = parser.parse_args()

    client    = OpenAI()  # reads OPENAI_API_KEY from environment
    gran_path = os.path.join(args.data_path, args.granularity)

    for lang_pair in sorted(os.listdir(gran_path)):
        if not os.path.isdir(os.path.join(gran_path, lang_pair)):
            continue
        if lang_pair in SKIP_PAIRS:
            continue
        if args.lang_pair and lang_pair != args.lang_pair:
            continue
        if lang_pair == "en-cz" and args.split == "dev":
            continue

        split_path = os.path.join(gran_path, lang_pair, f"{args.split}.json")
        if not os.path.exists(split_path):
            continue

        fewshot = load_fewshot(lang_pair, args.data_path)
        fewshot_src = lang_pair if os.path.exists(
            os.path.join(args.data_path, "sentences", lang_pair, "dev.json")
        ) else "en-fr (fallback)"
        print(f"  [few-shot: {fewshot_src}/dev.json sentence 0]")

        df = pd.read_json(split_path, lines=True)
        if args.n_examples is not None:
            df = df.head(args.n_examples)
        print(f"{lang_pair} | {args.granularity} | {args.split} | {len(df)} records{' (sanity check)' if args.n_examples else ''}")

        sanity_log: list | None = [] if args.n_examples is not None else None

        pred_aligns = []
        for idx, row in df.iterrows():
            alignment = predict(client, row["text_a"], row["text_b"],
                                fewshot=fewshot, log=sanity_log)
            pred_aligns.append(alignment)
            if (idx + 1) % 10 == 0 or (idx + 1) == len(df):
                print(f"  {idx + 1}/{len(df)}")

        df_out = df.drop(columns=["similarity_matrices"], errors="ignore")
        df_out["pred_align"] = pred_aligns

        out_dir = os.path.join(
            args.preds_path, METHOD, MODEL_NAME, LAYER,
            args.granularity, lang_pair,
        )
        os.makedirs(out_dir, exist_ok=True)
        outpath = os.path.join(out_dir, f"{args.split}.json")
        df_out.to_json(outpath, lines=True, orient="records", force_ascii=False)
        print(f"✅ {outpath}")

        if sanity_log is not None:
            sanity_path = os.path.join(out_dir, "sanity_check.txt")
            with open(sanity_path, "w", encoding="utf-8") as f:
                f.write("=" * 72 + "\n")
                f.write("SANITY CHECK\n")
                f.write("=" * 72 + "\n")
                f.write(f"model:       {MODEL_NAME}\n")
                f.write(f"method:      {METHOD}\n")
                f.write(f"granularity: {args.granularity}\n")
                f.write(f"lang_pair:   {lang_pair}\n")
                f.write(f"split:       {args.split}\n")
                f.write(f"n_examples:  {args.n_examples}\n")
                f.write(f"data_path:   {args.data_path}\n")
                f.write(f"preds_path:  {args.preds_path}\n")
                f.write(f"fewshot src: {fewshot_src}\n")
                f.write("\n")
                for ex_idx, entry in enumerate(sanity_log):
                    f.write("-" * 72 + "\n")
                    f.write(f"EXAMPLE {ex_idx + 1}\n")
                    f.write("-" * 72 + "\n")
                    for msg in entry["messages"]:
                        f.write(f"[{msg['role'].upper()}]\n{msg['content']}\n\n")
                    f.write(f"[RESPONSE]\n{entry['response']}\n\n")
                    f.write(f"[PARSED ALIGNMENT]\n{entry['result']}\n\n")
            print(f"📋 sanity check → {sanity_path}")


if __name__ == "__main__":
    main()
