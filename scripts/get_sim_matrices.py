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
from contextlib import contextmanager
from tqdm import tqdm
import logging


# EuroBERT-610M's remote modelling code is written for transformers 4.x and
# looks up ROPE_INIT_FUNCTIONS["default"]; transformers 5.x removed both the
# key and the function it pointed at. Reinstate the 4.x implementation so the
# model can be loaded under the pinned transformers version. No-op elsewhere.
try:
    from transformers.modeling_rope_utils import ROPE_INIT_FUNCTIONS

    if "default" not in ROPE_INIT_FUNCTIONS:
        def _compute_default_rope_parameters(config, device=None, seq_len=None, **kwargs):
            base = config.rope_theta
            partial = getattr(config, "partial_rotary_factor", 1.0)
            head_dim = getattr(config, "head_dim", None) or (
                config.hidden_size // config.num_attention_heads)
            dim = int(head_dim * partial)
            inv_freq = 1.0 / (base ** (
                torch.arange(0, dim, 2, dtype=torch.int64).to(device=device, dtype=torch.float) / dim))
            return inv_freq, 1.0

        ROPE_INIT_FUNCTIONS["default"] = _compute_default_rope_parameters
except ImportError:
    pass


TRUNCATION_LOG_PATH = os.path.join(os.path.dirname(__file__), 'truncation.log')
logging.basicConfig(
    filename=TRUNCATION_LOG_PATH,
    level=logging.WARNING,
    format='%(asctime)s - %(levelname)s - %(message)s'
)
logging.warning(f"Logging truncation warnings to: {TRUNCATION_LOG_PATH}")

# accumulators for embedding-time measurement (reset per split)
EMBED_TIME = 0.0   # seconds spent in the model forward pass
EMBED_ITEMS = 0    # number of texts embedded


def sync_all_gpus():
    """Wait for all kernels on every visible CUDA device to finish.

    Kept identical to the multi-GPU script so timings are comparable; harmless
    on the single-device case here (it just syncs the one device).
    """
    if torch.cuda.is_available():
        for d in range(torch.cuda.device_count()):
            torch.cuda.synchronize(d)


@contextmanager
def embed_timer():
    """Accumulate wall-time of the enclosed forward pass into EMBED_TIME."""
    global EMBED_TIME
    sync_all_gpus()
    _t0 = time.perf_counter()
    try:
        yield
    finally:
        sync_all_gpus()
        EMBED_TIME += time.perf_counter() - _t0


def _embed_single_chunked(text, layer, tokenizer, model, device, lang, split, warn=True):
    """
    Embed a single text that exceeds max_position_embeddings by splitting into
    non-overlapping chunks, embedding each with proper special tokens, and
    concatenating the non-special token embeddings. Analogous to the LaBSE
    sentence-concatenation strategy for long documents.
    """
    max_len   = model.config.max_position_embeddings
    chunk_size = max_len - 2   # reserve positions for [CLS] / [SEP]

    full_ids = tokenizer.encode(text, add_special_tokens=False)
    n_chunks = (len(full_ids) + chunk_size - 1) // chunk_size
    if warn:
        logging.warning(
            f"Sequence of {len(full_ids)} tokens exceeds {max_len}; "
            f"embedding in {n_chunks} chunks | LANG: {lang}; SPLIT: {split}"
        )

    chunk_embeddings = []
    for i in range(0, len(full_ids), chunk_size):
        chunk_ids = full_ids[i:i + chunk_size]

        # Decode to text and re-tokenize — works for any tokenizer backend
        chunk_text = tokenizer.decode(chunk_ids, skip_special_tokens=True)
        enc = tokenizer(
            chunk_text,
            return_tensors='pt',
            return_special_tokens_mask=True,
            truncation=True,
            max_length=max_len,
            add_special_tokens=True,
        ).to(device)
        enc = dict(enc)
        special_mask = enc.pop('special_tokens_mask').bool()

        with embed_timer(), torch.no_grad():
            out  = model(**enc, output_hidden_states=True)
            emb  = out['hidden_states'][layer][0]
            keep = enc['attention_mask'].bool()[0] & ~special_mask[0]
            chunk_embeddings.append(emb[keep])

    return torch.cat(chunk_embeddings, dim=0)   # (total_content_tokens, hidden)


def get_embeddings(texts, layer, tokenizer, model, device, lang, split, model_name):

    global MAX_LENGTH, EMBED_ITEMS
    MAX_LENGTH = model.config.max_position_embeddings
    chunk_size = MAX_LENGTH - 2
    EMBED_ITEMS += len(texts)

    # Check for sequences that exceed the context window
    lengths = [len(tokenizer.encode(t, add_special_tokens=False)) for t in texts]
    if any(l > chunk_size for l in lengths):
        # Embed each text individually; chunk those that exceed the limit
        embeddings_no_pad = []
        for text, length in zip(texts, lengths):
            if length > chunk_size:
                embeddings_no_pad.append(
                    _embed_single_chunked(text, layer, tokenizer, model, device, lang, split)
                )
            else:
                enc = tokenizer([text], padding=False, truncation=False,
                                return_tensors="pt",
                                return_special_tokens_mask=True).to(device)
                enc = dict(enc)
                special = enc.pop("special_tokens_mask").bool()
                with embed_timer(), torch.no_grad():
                    out  = model(**enc, output_hidden_states=True)
                    emb  = out['hidden_states'][layer][0]
                    keep = enc["attention_mask"].bool()[0] & ~special[0]
                    embeddings_no_pad.append(emb[keep])
        return embeddings_no_pad, None   # inputs=None; callers handle this

    inputs = tokenizer(texts, padding=True, truncation=True, max_length=MAX_LENGTH,
                   return_tensors="pt", return_special_tokens_mask=True).to(device)

    inputs = dict(inputs)  # make a shallow copy
    if 'gte' in model_name:
        special_tokens_mask = inputs.pop("special_tokens_mask")

    with embed_timer(), torch.no_grad():
        outputs = model(**inputs, output_hidden_states=True)
        if outputs.get('hidden_states') is None:
            raise ValueError("Model did not return hidden states. It may be a sentence-transformer wrapper.")
        embeddings = outputs['hidden_states'][layer]

        attn = inputs["attention_mask"].bool()
        special = inputs["special_tokens_mask"].bool() if not "gte" in model_name else special_tokens_mask

        keep = attn & ~special

        embeddings_no_pad = [h[k] for h, k in zip(embeddings, keep)]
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
    parser.add_argument("--model_name", type=str, required=True)
    parser.add_argument("--layer", type=int, required=True)
    parser.add_argument("--granularity", type=str)
    parser.add_argument("--lang_pair", type=str)
    parser.add_argument("--best_layer_only", action="store_true")
    parser.add_argument("--split", type=str, help="Only process this split (e.g. 'dev' or 'test')")
    parser.add_argument("--data_path", type=str, default="data")
    parser.add_argument("--sim_matrices_path", type=str, default="similarity_matrices")
    parser.add_argument("--embeddings_path", type=str, default="embeddings")
    parser.add_argument("--timing_file", type=str, default="results/embedding_timing.txt",
                        help="Append embedding-time measurements to this txt file")
    parser.add_argument("--labse_chunked", action="store_true",
                        help="For LaBSE documents: chunk the full document text and embed each "
                             "chunk, rather than concatenating sentence-level embeddings. "
                             "Outputs are stored under 'LaBSE-chunked' to avoid mixing with "
                             "the original approach.")
    args = parser.parse_args()

    model_name = args.model_name
    layer = args.layer
    granularity_given = args.granularity
    lang_pair_given = args.lang_pair

    with open(".keys/hf.txt") as f:
        access_token = f.read().strip()

    if "simcse" in model_name:
        base_model = "jhu-clsp/mmBERT-base" # watch out that this is still the case once we update the simcse project
    else:
        base_model = model_name

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"\nDevice: {device}\n")

    best_layers_per_lp_and_model_sents = {
        "en-fr": {
            "bert-base-multilingual-cased": 9,
            "mmBERT-base":                  17,
            "xlm-roberta-large":            9,
            "EuroBERT-610m":                6,
            "LaBSE":                        5
                    },
        "en-ro": {
            "bert-base-multilingual-cased": 9,
            "mmBERT-base":                  14,
            "xlm-roberta-large":            10,
            "EuroBERT-610m":                5,
            "LaBSE":                        5
                    },
        "en-ja": {
            "bert-base-multilingual-cased": 8,
            "mmBERT-base":                  14,
            "xlm-roberta-large":            19,
            "EuroBERT-610m":                9,
            "LaBSE":                        8
                    },
        "en-zh": {
            "bert-base-multilingual-cased": 8,
            "mmBERT-base":                  14,
            "xlm-roberta-large":            14,
            "EuroBERT-610m":                9,
            "LaBSE":                        5
                    },
        "la-gr": {
            "bert-base-multilingual-cased": 8,
            "mmBERT-base":                  15,
            "xlm-roberta-large":            16,
            "EuroBERT-610m":                10,
            "LaBSE":                        8
                    },
    }
    
    # best layers according to itermax=2
    best_layers_per_lp_and_model_docs = {
        "en-fr": {
            "mmBERT-base":                  15,
            "EuroBERT-610m":                9, 
            "LaBSE":                        11,
            "Qwen3-Embedding-4B":           19, 
            "Qwen3-Embedding-0.6B":         16, 
        },
        "en-ro": {
            "mmBERT-base":                  17,
            "EuroBERT-610m":                9,
            "LaBSE":                        8,
            "Qwen3-Embedding-4B":           20, 
            "Qwen3-Embedding-0.6B":         18, 
        },
        "en-ja": {
            "mmBERT-base":                  15,
            "EuroBERT-610m":                11,
            "LaBSE":                        8,
            "Qwen3-Embedding-4B":           20, 
            "Qwen3-Embedding-0.6B":         16, 
        },
        "en-zh": {
            "mmBERT-base":                  15,
            "EuroBERT-610m":                11,
            "LaBSE":                        8,
            "Qwen3-Embedding-4B":           20, 
            "Qwen3-Embedding-0.6B":         16, 
        },
        "la-gr": {
            "mmBERT-base":                  14,
            "EuroBERT-610m":                9,
            "LaBSE":                        8,
            "Qwen3-Embedding-4B":           21, 
            "Qwen3-Embedding-0.6B":         18, 
        },
    }
    
    # LaBSE-chunked always needs the model; the old sentence-concatenation path does not.
    if not ("LaBSE" in model_name and granularity_given == "documents" and not args.labse_chunked):
        tokenizer = AutoTokenizer.from_pretrained(base_model, token=access_token)
        model = AutoModel.from_pretrained(model_name, token=access_token, trust_remote_code=True)
        model = model.to(device)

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
                best_layers_dict = (best_layers_per_lp_and_model_sents
                                    if granularity == "sentences"
                                    else best_layers_per_lp_and_model_docs)
                model_short = model_name.split('/')[-1]
                if lang in best_layers_dict and model_short in best_layers_dict[lang]:
                    best_layer = best_layers_dict[lang][model_short]
                else:
                    counts = {}
                    for lp_dict in best_layers_dict.values():
                        if model_short in lp_dict:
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
                folder_name = "LaBSE-chunked" if args.labse_chunked else model_name.split('/')[-1]
                o_split.insert(1, folder_name)
                o_split.insert(2, f"{layer}")
                
                outfile = "/".join(o_split)
                outpath = "/".join(o_split[:-1])

                os.makedirs(outpath, exist_ok=True)

                df = pd.read_json(s_path, lines=True)

                texts1 = df['text_a'].to_list()
                texts2 = df['text_b'].to_list()

                # reset embedding-time accumulators for this split
                global EMBED_TIME, EMBED_ITEMS
                EMBED_TIME = 0.0
                EMBED_ITEMS = 0
                split_wall_start = time.perf_counter()

                # LaBSE-chunked: embed the full document text in context-window-sized chunks
                if "LaBSE" in model_name and granularity_given == "documents" and args.labse_chunked:
                    embeddings1, embeddings2 = [], []
                    for text_a, text_b in zip(texts1, texts2):
                        embeddings1.append(
                            _embed_single_chunked(text_a, layer, tokenizer, model, device, lang, split, warn=False)
                        )
                        embeddings2.append(
                            _embed_single_chunked(text_b, layer, tokenizer, model, device, lang, split, warn=False)
                        )
                    # this path bypasses get_embeddings, so count items here
                    EMBED_ITEMS += len(texts1) + len(texts2)

                # for LaBSE concatenate the existing token embeddings of sentences to documents
                elif "LaBSE" in model_name and granularity_given == "documents":
                    # load file that contains token embeddings for sentences
                    infile = (outfile
                              .replace(sim_matrices_path, embeddings_path)
                              .replace("documents", "sentences")
                              .replace(".json", ".parquet"))

                    if not os.path.exists(infile):
                        logging.warning(f"Sentence embeddings not found: {infile}; skipping.")
                        continue

                    df_sents = pd.read_parquet(infile)

                    # concatenate the ones that have the same doc_id
                    embeddings1, embeddings2 = [], []
                    for _, doc_row in df.iterrows():
                        sents = df_sents[df_sents['doc_id'] == doc_row['doc_id']].copy()
                        sents['_sent_num'] = sents['sent_id'].str.extract(r'(\d+)$')[0].astype(int)
                        sents = sents.sort_values('_sent_num').drop(columns=['_sent_num'])
                        file_order = df_sents[df_sents['doc_id'] == doc_row['doc_id']]['sent_id'].tolist()
                        assert sents['sent_id'].tolist() == file_order, \
                            f"Sentence order mismatch for doc_id={doc_row['doc_id']}: " \
                            f"file order {file_order} != numeric sent_id order {sents['sent_id'].tolist()}"
                        emb_a = torch.tensor(
                            np.vstack([np.stack(r['embeddings_a']) for _, r in sents.iterrows()])
                        ).to(device)
                        emb_b = torch.tensor(
                            np.vstack([np.stack(r['embeddings_b']) for _, r in sents.iterrows()])
                        ).to(device)
                        embeddings1.append(emb_a)
                        embeddings2.append(emb_b)

                # documents should have a batch size of 1 
                elif granularity_given == "documents" and not "LaBSE" in model_name:
                    
                    embeddings1 = []
                    embeddings2 = []

                    for i in range(0, len(texts1)):
                        texts1_batch = [texts1[i]]
                        texts2_batch = [texts2[i]]
                        embeddings1_batch, inputs1_batch = get_embeddings(texts1_batch, layer, tokenizer, model, device, lang, split, model_name)
                        embeddings2_batch, inputs2_batch = get_embeddings(texts2_batch, layer, tokenizer, model, device, lang, split, model_name)
                        embeddings1.extend(embeddings1_batch)
                        embeddings2.extend(embeddings2_batch)

                
                elif len(texts1) > 100:

                    embeddings1, embeddings2 = [], []
                    batch_size = 100

                    for i in range(0, len(texts1), batch_size):
                        texts1_batch = texts1[i:i + batch_size]
                        texts2_batch = texts2[i:i + batch_size]
                        embeddings1_batch, _ = get_embeddings(texts1_batch, layer, tokenizer, model, device, lang, split, model_name)
                        embeddings2_batch, _ = get_embeddings(texts2_batch, layer, tokenizer, model, device, lang, split, model_name)
                        embeddings1.extend(embeddings1_batch)
                        embeddings2.extend(embeddings2_batch)
                
                else:
                    embeddings1, _ = get_embeddings(texts1, layer, tokenizer, model, device, lang, split, model_name)
                    embeddings2, _ = get_embeddings(texts2, layer, tokenizer, model, device, lang, split, model_name)

                assert len(embeddings1) == len(embeddings2), "Embeddings must have the same shape"

                # stream similarity matrices to disk one record at a time to avoid
                # building the entire JSON string in memory — doc-level matrices are
                # quadratic in token count and the whole-frame to_json OOMs on long docs
                with open(outfile, 'w', encoding='utf-8') as sim_f:
                    for idx, (E1, E2) in enumerate(zip(embeddings1, embeddings2)):
                        row_out = df.iloc[idx].to_dict()
                        row_out.pop('similarity_matrices', None)
                        header = json.dumps(
                            row_out,
                            default=lambda x: x.tolist() if hasattr(x, 'tolist') else x,
                            ensure_ascii=False)
                        # write the (possibly huge) matrix row-by-row instead of
                        # materializing the whole nested list + one giant JSON
                        # string in memory — long documents can OOM otherwise.
                        sim_f.write(header[:-1] + ', "similarity_matrices": [')
                        matrix = get_sim_matrix(E1, E2)
                        for r in range(matrix.shape[0]):
                            if r:
                                sim_f.write(',')
                            sim_f.write(json.dumps(matrix[r].tolist(), ensure_ascii=False))
                        sim_f.write(']}\n')
                        del matrix

                df['embeddings_a'] = [e.tolist() for e in embeddings1]
                df['embeddings_b'] = [e.tolist() for e in embeddings2]
                
                outpath = outpath.replace(sim_matrices_path, embeddings_path)
                outfile = outfile.replace(sim_matrices_path, embeddings_path).replace(".json", ".parquet")
                os.makedirs(outpath, exist_ok=True)
                df.to_parquet(outfile)

                # record embedding-time measurement for this split
                split_wall = time.perf_counter() - split_wall_start
                append_timing(args.timing_file, folder_name, layer,
                              granularity, lang, split, EMBED_TIME, EMBED_ITEMS, split_wall)
                print(f"[timing] {granularity} {lang} {split} | "
                      f"embed {EMBED_TIME:.2f}s over {EMBED_ITEMS} items | "
                      f"wall {split_wall:.2f}s -> {args.timing_file}")


if __name__ == "__main__":
    main()
