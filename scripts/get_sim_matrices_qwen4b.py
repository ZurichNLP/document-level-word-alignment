import json
import numpy as np
import pandas as pd
from transformers import AutoTokenizer, AutoModel
import torch
import torch.nn.functional as F
import os
import argparse
import sys
import time
from tqdm import tqdm
import logging
import pyarrow as pa
import pyarrow.parquet as pq

# accumulators for embedding-time measurement (reset per split)
EMBED_TIME = 0.0   # seconds spent in the model forward pass
EMBED_ITEMS = 0    # number of texts embedded


def sync_all_gpus():
    """Wait for all kernels on every visible CUDA device to finish.

    device_map="auto" shards the model across all visible GPUs, so a bare
    torch.cuda.synchronize() (current device only) is not enough — we must
    synchronize each device for an accurate forward-pass timing.
    """
    if torch.cuda.is_available():
        for d in range(torch.cuda.device_count()):
            torch.cuda.synchronize(d)

TRUNCATION_LOG_PATH = os.path.join(os.path.dirname(__file__), 'truncation.log')
logging.basicConfig(
    filename=TRUNCATION_LOG_PATH,
    level=logging.WARNING,
    format='%(asctime)s - %(levelname)s - %(message)s'
)
logging.warning(f"Logging truncation warnings to: {TRUNCATION_LOG_PATH}")


def get_embeddings(texts, layer, tokenizer, model, lang, split, model_name):
    
    global MAX_LENGTH
    MAX_LENGTH = model.config.max_position_embeddings
    #inputs = tokenizer(texts, padding=True, truncation=True, max_length=MAX_LENGTH,
                   #return_tensors="pt", return_special_tokens_mask=True).to(device)
    # this is to enable multi gpu usage for qwen 4b; remove if it causes errors
    inputs = tokenizer(texts, padding=True, truncation=True, max_length=MAX_LENGTH,
                   return_tensors="pt", return_special_tokens_mask=True).to(model.device)

    inputs = dict(inputs)  # make a shallow copy
    if 'gte' in model_name:
        special_tokens_mask = inputs.pop("special_tokens_mask")

    # warn if any sequence was truncated
    if inputs['input_ids'].shape[1] == MAX_LENGTH:
        original_lengths = [len(tokenizer.encode(t)) for t in texts]
        truncated = [t for t, l in zip(texts, original_lengths) if l > MAX_LENGTH]
        if truncated:
            logging.warning(f"{len(truncated)} sequence(s) truncated to {MAX_LENGTH} tokens | Max original length: {max(original_lengths)} | LANG: {lang}; SPLIT: {split}")

    global EMBED_TIME, EMBED_ITEMS
    sync_all_gpus()
    _t0 = time.perf_counter()

    with torch.no_grad():
        outputs = model(**inputs, output_hidden_states=True)
        if outputs.get('hidden_states') is None:
            raise ValueError("Model did not return hidden states. It may be a sentence-transformer wrapper.")
        embeddings = outputs['hidden_states'][layer]

        attn = inputs["attention_mask"].bool()
        special = inputs["special_tokens_mask"].bool() if not "gte" in model_name else special_tokens_mask

        keep = attn & ~special

        embeddings_no_pad = [h[k] for h, k in zip(embeddings, keep)]

    sync_all_gpus()
    EMBED_TIME += time.perf_counter() - _t0
    EMBED_ITEMS += len(texts)
    return embeddings_no_pad, inputs




def get_sim_matrix(embeddings1, embeddings2):
    E1 = F.normalize(embeddings1, dim=-1)
    E2 = F.normalize(embeddings2, dim=-1)

    return E1 @ E2.T


def append_timing(timing_file, model_name, layer, granularity, lang, split,
                  embed_time, embed_items, wall_time):
    """Append one timing block for a processed split to the timing txt file."""
    os.makedirs(os.path.dirname(timing_file) or ".", exist_ok=True)
    per_item = embed_time / embed_items if embed_items else float("nan")
    with open(timing_file, 'a', encoding='utf-8') as tf:
        tf.write(
            f"\n=== {model_name} | layer {layer} | {granularity} | {lang} | {split} ===\n"
            f"date:               {time.strftime('%Y-%m-%d %H:%M:%S')}\n"
            f"items embedded:     {embed_items}\n"
            f"embedding time (s): {embed_time:.4f}\n"
            f"per-item (s):       {per_item:.6f}\n"
            f"wall time (s):      {wall_time:.4f}\n"
        )



def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_name",     type=str, required=True)
    parser.add_argument("--layer",          type=int, required=True)
    parser.add_argument("--granularity",    type=str)
    parser.add_argument("--lang_pair",      type=str)
    parser.add_argument("--split",          type=str, help="Only process this split (e.g. 'dev' or 'test')")
    parser.add_argument("--best_layer_only", action="store_true")
    parser.add_argument("--data_path",        type=str, default="data")
    parser.add_argument("--sim_matrices_path", type=str, default="similarity_matrices")
    parser.add_argument("--embeddings_path",   type=str, default="embeddings")
    parser.add_argument("--timing_file",       type=str, default="results/embedding_timing.txt",
                        help="Append embedding-time measurements to this txt file")
    args = parser.parse_args()

    model_name       = args.model_name
    layer            = args.layer
    granularity_given = args.granularity
    lang_pair_given  = args.lang_pair

    best_layers_per_lp_and_model_sents = {
        "en-fr": {"mmBERT-base": None, "EuroBERT-610m": None, "LaBSE": None, "Qwen3-Embedding-4B": 7, "Qwen3-Embedding-0.6B": None},
        "en-ro": {"mmBERT-base": None, "EuroBERT-610m": None, "LaBSE": None, "Qwen3-Embedding-4B": 8, "Qwen3-Embedding-0.6B": None},
        "en-ja": {"mmBERT-base": None, "EuroBERT-610m": None, "LaBSE": None, "Qwen3-Embedding-4B": 23, "Qwen3-Embedding-0.6B": None},
        "en-zh": {"mmBERT-base": None, "EuroBERT-610m": None, "LaBSE": None, "Qwen3-Embedding-4B": 8, "Qwen3-Embedding-0.6B": None},
        "la-gr": {"mmBERT-base": None, "EuroBERT-610m": None, "LaBSE": None, "Qwen3-Embedding-4B": 15, "Qwen3-Embedding-0.6B": None},
    }

    best_layers_per_lp_and_model_docs = {
        "en-fr": {"mmBERT-base": 15, "EuroBERT-610m": 9,  "LaBSE": 11, "Qwen3-Embedding-4B": 19, "Qwen3-Embedding-0.6B": 16},
        "en-ro": {"mmBERT-base": 17, "EuroBERT-610m": 9,  "LaBSE": 8,  "Qwen3-Embedding-4B": 20, "Qwen3-Embedding-0.6B": 18},
        "en-ja": {"mmBERT-base": 15, "EuroBERT-610m": 11, "LaBSE": 8,  "Qwen3-Embedding-4B": 20, "Qwen3-Embedding-0.6B": 16},
        "en-zh": {"mmBERT-base": 15, "EuroBERT-610m": 11, "LaBSE": 8,  "Qwen3-Embedding-4B": 20, "Qwen3-Embedding-0.6B": 16},
        "la-gr": {"mmBERT-base": 14, "EuroBERT-610m": 9,  "LaBSE": 8,  "Qwen3-Embedding-4B": 21, "Qwen3-Embedding-0.6B": 18},
    }

    with open(".keys/hf.txt") as f:
        access_token = f.read().strip()

    if "simcse" in model_name:
        base_model = "jhu-clsp/mmBERT-base" # watch out that this is still the case once we update the simcse project
    else:
        base_model = model_name
    
    tokenizer = AutoTokenizer.from_pretrained(base_model, token=access_token)
    #model = AutoModel.from_pretrained(model_name, token=access_token, trust_remote_code=True)
    # this is to enable multi gpu usage for qwen 4b; remove if it causes errors
    model = AutoModel.from_pretrained(model_name, token=access_token, trust_remote_code=True, device_map="auto")
    
    """ comment back in if the multi gpu approach does not work
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = model.to(device)
    print(f"\nDevice: {device}\n")
    """

    data_path = args.data_path
    sim_matrices_path = args.sim_matrices_path
    embeddings_path = args.embeddings_path

    for granularity in tqdm(os.listdir(data_path), desc="Granularity"):
        if granularity_given and granularity != granularity_given:
            continue
        g_path = os.path.join(data_path, granularity)
        print(f"Gran: {granularity_given}")
        for lang in tqdm(os.listdir(g_path), desc="Language", leave=False):
            if lang_pair_given and lang != lang_pair_given or lang in ["en-gr", "pt-gr"]:
                continue
            if args.best_layer_only:
                model_short = model_name.split('/')[-1]
                best_layers_dict = best_layers_per_lp_and_model_sents if granularity == "sentences" else best_layers_per_lp_and_model_docs
                if lang in best_layers_dict and \
                        model_short in best_layers_dict[lang] and \
                        best_layers_dict[lang][model_short] is not None:
                    best_layer = best_layers_dict[lang][model_short]
                else:
                    counts = {}
                    for lp_dict in best_layers_dict.values():
                        if model_short in lp_dict and lp_dict[model_short] is not None:
                            counts[lp_dict[model_short]] = counts.get(lp_dict[model_short], 0) + 1
                    if not counts:
                        continue
                    best_layer = max(counts, key=counts.get)
                if layer != best_layer:
                    continue
            l_path = os.path.join(g_path, lang)
            for split in tqdm(os.listdir(l_path), desc="Split", leave=False):

                if "full" in split:
                    continue
                if args.split and args.split not in split:
                    continue

                s_path = os.path.join(l_path, split)

                o_string = s_path.replace(data_path, sim_matrices_path)
                o_split = o_string.split("/")
                o_split.insert(1, f"{model_name.split('/')[-1]}")
                o_split.insert(2, f"{layer}")
                
                outfile = "/".join(o_split)
                outpath = "/".join(o_split[:-1])

                os.makedirs(outpath, exist_ok=True)

                df = pd.read_json(s_path, lines=True)

                texts1 = df['text_a'].to_list()
                texts2 = df['text_b'].to_list()

                emb_outpath = outpath.replace(sim_matrices_path, embeddings_path)
                emb_outfile = outfile.replace(sim_matrices_path, embeddings_path).replace(".json", ".parquet")
                os.makedirs(emb_outpath, exist_ok=True)
                os.makedirs(outpath, exist_ok=True)

                # reset embedding-time accumulators for this split
                global EMBED_TIME, EMBED_ITEMS
                EMBED_TIME = 0.0
                EMBED_ITEMS = 0
                split_wall_start = time.perf_counter()

                # documents: stream one at a time to avoid accumulating all
                # embeddings and sim matrices in memory
                if granularity == "documents":
                    parquet_writer = None
                    with open(outfile, 'w', encoding='utf-8') as sim_f:
                        for i, row in df.iterrows():
                            e1, inputs1 = get_embeddings([texts1[i]], layer, tokenizer, model, lang, split, model_name)
                            e2, inputs2 = get_embeddings([texts2[i]], layer, tokenizer, model, lang, split, model_name)
                            tok1, tok2 = inputs1['input_ids'].shape[1], inputs2['input_ids'].shape[1]
                            emb1, emb2 = len(e1[0]), len(e2[0])
                            print(f"doc {i} | tokenized: {tok1} / {tok2} | after keep mask: {emb1} / {emb2} | dropped: {tok1 - emb1} / {tok2 - emb2}")

                            sim_mat = get_sim_matrix(e1[0], e2[0])
                            print(f"doc {i} | sim matrix: {sim_mat.shape[0]} x {sim_mat.shape[1]}")

                            row_out = row.to_dict()
                            row_out['similarity_matrices'] = sim_mat.tolist()
                            sim_f.write(json.dumps(row_out, default=lambda x: x.tolist() if hasattr(x, 'tolist') else x) + '\n')

                            chunk = pd.DataFrame([row.to_dict()])
                            chunk['embeddings_a'] = [e1[0].tolist()]
                            chunk['embeddings_b'] = [e2[0].tolist()]
                            table = pa.Table.from_pandas(chunk)
                            if parquet_writer is None:
                                parquet_writer = pq.ParquetWriter(emb_outfile, table.schema)
                            parquet_writer.write_table(table)
                            del e1, e2, inputs1, inputs2, sim_mat, chunk, table

                # sentences: process in small batches, write immediately, clear cache
                else:
                    batch_size = 20
                    parquet_writer = None
                    with open(outfile, 'w', encoding='utf-8') as sim_f:
                        for batch_idx, i in enumerate(range(0, len(texts1), batch_size)):
                            batch_rows = df.iloc[i:i+batch_size]
                            e1, _ = get_embeddings(texts1[i:i+batch_size], layer, tokenizer, model, lang, split, model_name)
                            e2, _ = get_embeddings(texts2[i:i+batch_size], layer, tokenizer, model, lang, split, model_name)

                            chunk = batch_rows.copy()
                            chunk['embeddings_a'] = [e.tolist() for e in e1]
                            chunk['embeddings_b'] = [e.tolist() for e in e2]
                            table = pa.Table.from_pandas(chunk)
                            if parquet_writer is None:
                                parquet_writer = pq.ParquetWriter(emb_outfile, table.schema)
                            parquet_writer.write_table(table)

                            for j, (E1, E2) in enumerate(zip(e1, e2)):
                                row_out = batch_rows.iloc[j].to_dict()
                                row_out['similarity_matrices'] = get_sim_matrix(E1, E2).tolist()
                                sim_f.write(json.dumps(row_out, default=lambda x: x.tolist() if hasattr(x, 'tolist') else x) + '\n')

                            del e1, e2, chunk, table
                            if torch.cuda.is_available():
                                torch.cuda.empty_cache()

                    if parquet_writer:
                        parquet_writer.close()
                    del df
                    if torch.cuda.is_available():
                        torch.cuda.empty_cache()

                # record embedding-time measurement for this split
                split_wall = time.perf_counter() - split_wall_start
                append_timing(args.timing_file, model_name.split('/')[-1], layer,
                              granularity, lang, split, EMBED_TIME, EMBED_ITEMS, split_wall)
                print(f"[timing] {granularity} {lang} {split} | "
                      f"embed {EMBED_TIME:.2f}s over {EMBED_ITEMS} items | "
                      f"wall {split_wall:.2f}s -> {args.timing_file}")

if __name__ == "__main__":
    main()

