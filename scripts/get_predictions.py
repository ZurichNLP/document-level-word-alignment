import json
import numpy as np
import pandas as pd
import os
import argparse
import torch
from transformers import AutoTokenizer
import torch.nn.functional as F


# Language pairs where the target has no natural whitespace; use original (manually segmented) whitespace for word boundaries.
WHITESPACE_SEGMENTED_LANG_PAIRS = ("en-ja", "en-zh")


def get_word_boundaries(text: str):
    """Return (start, end) character offsets for each space-separated word in text."""
    boundaries = []
    pos = 0
    for w in text.split():
        while pos < len(text) and text[pos].isspace():
            pos += 1
        if pos < len(text):
            start = pos
            end = pos + len(w)
            boundaries.append((start, end))
            pos = end
    return boundaries


def offset_mapping_to_word_ids(offset_mapping, word_boundaries):
    """
    Map each token to a word index using character offset overlap.

    A token at [tok_start, tok_end) belongs to word i if the token overlaps
    with word_boundaries[i] = (word_start, word_end).  This is robust to
    tokenisers that split across Unicode codepoints or produce offsets that
    don't sit exactly on word boundaries.
    """
    result = []
    for tok_start, tok_end in offset_mapping:
        if tok_start == 0 and tok_end == 0:          # special / padding token
            result.append(None)
            continue
        assigned = None
        for word_idx, (w_start, w_end) in enumerate(word_boundaries):
            if tok_start < w_end and tok_end > w_start:   # overlap test
                assigned = word_idx
                break
        result.append(assigned)
    return result


# SimAlign argmax (Jalili-Sabet et al., 2020)
def argmax_align(similarity_matrix, drop_negative=False):
    en_cz = similarity_matrix.argmax(dim=1)
    cz_en = similarity_matrix.argmax(dim=0)

    intersection = []
    for i, j in enumerate(en_cz):
        j = j.item()
        if cz_en[j] == i:
            value = float(similarity_matrix[i, j])
            if drop_negative and value <= 0:
                continue
            intersection.append((i, j))
    return intersection

def _keep_positive(pairs, matrix, drop_negative):
    """Drop pairs whose similarity is not strictly positive (see argmax_align)."""
    kept = []
    for i, j in pairs:
        value = float(matrix[i, j])
        if drop_negative and value <= 0:
            continue
        kept.append((i, j))
    return kept

# SimAlign itermax (Jalili-Sabet et al., 2020): https://github.com/cisnlp/simalign/blob/ca1932a3655e54880f6f92b73c59100c171c31da/simalign/simalign.py#L160
# SimAlign itermax (Jalili-Sabet et al., 2020): https://github.com/cisnlp/simalign/blob/ca1932a3655e54880f6f92b73c59100c171c31da/simalign/simalign.py#L160
def _onehot_rows(idx: np.ndarray, n: int) -> np.ndarray:
    """Row-wise one-hot matrix, i.e. np.eye(n)[idx] without building the n x n identity."""
    out = np.zeros((idx.shape[0], n))
    out[np.arange(idx.shape[0]), idx] = 1.0
    return out


def iter_max(sim_matrix: np.ndarray, max_count: int=2, drop_negative: bool=False) -> np.ndarray:
    alpha_ratio = 0.9
    m, n = sim_matrix.shape
    forward = _onehot_rows(sim_matrix.argmax(axis=1), n)   # m x n
    backward = _onehot_rows(sim_matrix.argmax(axis=0), m)  # n x m
    inter = forward * backward.transpose()

    if min(m, n) <= 2:
        rows, cols = np.where(inter > 0)
        return _keep_positive(list(zip(rows.tolist(), cols.tolist())),
                              sim_matrix, drop_negative)

    count = 1
    while count < max_count:
        # mask_x / mask_y are constant along one axis, so keep them as a column
        # and a row vector and let broadcasting expand them.
        mask_x = 1.0 - inter.sum(1)[:, np.newaxis].clip(0.0, 1.0)  # m x 1
        mask_y = 1.0 - inter.sum(0)[np.newaxis, :].clip(0.0, 1.0)  # 1 x n
        if mask_x.sum() < 1.0 or mask_y.sum() < 1.0:
            # Every row (or every column) is already aligned: the original
            # zeroed both masks here, which yields an empty new_inter and
            # breaks on the next equality check.
            break

        mask = ((alpha_ratio * mask_x) + (alpha_ratio * mask_y)).clip(0.0, 1.0)
        mask_zeros = 1.0 - ((1.0 - mask_x) * (1.0 - mask_y))

        new_sim = sim_matrix * mask
        fwd = _onehot_rows(new_sim.argmax(axis=1), n) * mask_zeros
        bac = _onehot_rows(new_sim.argmax(axis=0), m).transpose() * mask_zeros
        new_inter = fwd * bac

        if np.array_equal(inter + new_inter, inter):
            break
        inter = inter + new_inter
        count += 1
    rows, cols = np.where(inter > 0)
    return _keep_positive(list(zip(rows.tolist(), cols.tolist())),
                          sim_matrix, drop_negative)

def build_b2w_map(tokenizer, sentence: str) -> list[int]:
    """
    Build a BPE-to-word map using full-sentence tokenization + character offset mapping.
    This is consistent with how embeddings were computed (full sentence tokenization).
    """
    word_boundaries = get_word_boundaries(sentence)

    encoding = tokenizer(
        sentence,
        return_offsets_mapping=True,
        return_special_tokens_mask=True,
        add_special_tokens=True,
        truncation=False,
    )
    
    offset_mapping = encoding["offset_mapping"]
    special_tokens_mask = encoding["special_tokens_mask"]
    
    word_ids = offset_mapping_to_word_ids(offset_mapping, word_boundaries)
    
    # Filter out special tokens (same tokens excluded when building similarity matrix)
    b2w_map = [
        wid for wid, is_special in zip(word_ids, special_tokens_mask)
        if not is_special
    ]
    
    # Replace None (unmapped tokens) with nearest valid word index
    for i, wid in enumerate(b2w_map):
        if wid is None:
            # find nearest non-None neighbour
            for delta in range(1, len(b2w_map)):
                if i - delta >= 0 and b2w_map[i - delta] is not None:
                    b2w_map[i] = b2w_map[i - delta]
                    break
                if i + delta < len(b2w_map) and b2w_map[i + delta] is not None:
                    b2w_map[i] = b2w_map[i + delta]
                    break
    
    return b2w_map


def get_word_align_from_tok_align(
    tokenizer,
    token_alignment: list[tuple[int, int]],
    b2w_map_1: list[int],
    b2w_map_2: list[int],
    n_words_1: int,
    n_words_2: int,
) -> list[tuple[int, int]]:
    """
    Project a token-level alignment to word-level using pre-built b2w maps.

    token_alignment  : list of (tok_idx_src, tok_idx_tgt) pairs where indices
                       are 0-based over the *non-special* token sequence.
    b2w_map_1/2      : output of build_b2w_map() for each side.
    n_words_1/2      : number of whitespace-split words on each side.

    Returns a deduplicated list of (word_idx_src, word_idx_tgt) pairs.
    """
    word_alignment = set()
    for tok_i, tok_j in token_alignment:
        if tok_i < len(b2w_map_1) and tok_j < len(b2w_map_2):
            word_alignment.add((b2w_map_1[tok_i], b2w_map_2[tok_j]))
    return sorted(word_alignment)


# Structural constraints applied to the similarity matrix before alignment.
#
# The three methods evaluated in the paper. --k is an absolute token count for
# the MDPAlign variants and the half-width w in coarse blocks for CTFAlign.
PAPER_MASKS = [
    "mdpalign_strict",   # MDPAlign strict: hard diagonal band
    "mdpalign_fuzzy",    # MDPAlign fuzzy:  Gaussian decay away from the diagonal
    "ctfalign",          # CTFAlign:        coarse-to-fine, with lenient recovery
]


VALID_MASKS = ["none"] + PAPER_MASKS


def apply_mdpalign_strict(similarity_matrix, token_count):
    """
    token_count means: tolerate ±N tokens on the longer side.
    The shorter side scales proportionally by (shorter / longer) length ratio.
    """
    m, n = similarity_matrix.shape
    i_idx = np.arange(m)[:, None] / m
    j_idx = np.arange(n)[None, :] / n
    dist = i_idx - j_idx
    mask = torch.tensor(np.abs(dist) <= token_count / max(m, n))
    return similarity_matrix * mask


def apply_mdpalign_fuzzy(similarity_matrix, token_count):
    """
    token_count means: tolerate ±N tokens on the longer side.
    The shorter side scales proportionally by (shorter / longer) length ratio.
    """
    m, n = similarity_matrix.shape
    i_idx = np.arange(m)[:, None] / m
    j_idx = np.arange(n)[None, :] / n
    dist = i_idx - j_idx
    sigma = token_count / max(m, n)
    weights = torch.tensor(np.exp(-0.5 * (dist / sigma) ** 2))
    return similarity_matrix * weights



def ctfalign(similarity_matrix, method, width=0, drop_negative=True):
    """
    Like pyramid_hard_lenient but recovered cells also get a ±width buffer,
    matching the treatment of normally-aligned blocks.
    """
    m, n = similarity_matrix.shape
    block_h = max(m // 2, 1)
    block_w = max(n // 2, 1)

    while block_h >= 1 and block_w >= 1:
        n_blocks_h = (m + block_h - 1) // block_h
        n_blocks_w = (n + block_w - 1) // block_w

        if block_h == 1 and block_w == 1:
            # Pooling is the identity here; score token pairs on raw similarities.
            coarse = similarity_matrix
        else:
            coarse = F.avg_pool2d(
                similarity_matrix[None, None].clamp(min=0),
                kernel_size=(block_h, block_w),
                stride=(block_h, block_w),
                ceil_mode=True,
                count_include_pad=False,
            ).squeeze(0, 1)

        if method == 'simalign-argmax':
            coarse_alignment = argmax_align(coarse, drop_negative=drop_negative)
        elif method == 'simalign-itermax':
            coarse_alignment = iter_max(coarse.cpu().numpy(),
                                        drop_negative=drop_negative)
        else:
            raise NotImplementedError("Method not implemented for ctfalign.")

        if block_h == 1 and block_w == 1:
            return coarse_alignment

        coarse_mask = torch.zeros(n_blocks_h, n_blocks_w, device=similarity_matrix.device)
        for ci, cj in coarse_alignment:
            r0 = max(ci - width, 0);  r1 = min(ci + width + 1, n_blocks_h)
            c0 = max(cj - width, 0);  c1 = min(cj + width + 1, n_blocks_w)
            coarse_mask[r0:r1, c0:c1] = 1.0

        # Lenient recovery: for each (r, c) at the intersection of an empty row
        # and an empty column, apply the same ±width buffer as normal blocks.
        empty_rows = coarse_mask.sum(dim=1) == 0
        empty_cols = coarse_mask.sum(dim=0) == 0
        for ci, cj in (empty_rows[:, None] & empty_cols[None, :]).nonzero(as_tuple=False).tolist():
            r0 = max(ci - width, 0);  r1 = min(ci + width + 1, n_blocks_h)
            c0 = max(cj - width, 0);  c1 = min(cj + width + 1, n_blocks_w)
            coarse_mask[r0:r1, c0:c1] = 1.0

        mask = F.interpolate(
            coarse_mask[None, None],
            size=(n_blocks_h * block_h, n_blocks_w * block_w),
            mode='nearest'
        ).squeeze(0, 1)[:m, :n]
        similarity_matrix = similarity_matrix * mask

        block_h = max(block_h // 2, 1)
        block_w = max(block_w // 2, 1)




def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_name",    type=str, required=True)
    parser.add_argument("--layer",         type=str)
    parser.add_argument("--granularity",   type=str, required=True)
    parser.add_argument("--split",         type=str, default="dev")
    parser.add_argument("--lang_pair",     type=str)
    parser.add_argument("--method",        type=str, required=True,
                        choices=["simalign-argmax", "simalign-itermax"],
                        help="Base SimAlign algorithm applied to the (optionally "
                             "constrained) similarity matrix.")
    parser.add_argument("--best_layer_only", action="store_true")
    parser.add_argument("--max_count", type=int, default=2, help="Number of iterations for iter_max algorithm; the higher the more recall")
    parser.add_argument("--mask", type=str, default="none",
                        help="Structural constraint applied to the similarity matrix before "
                             "alignment. Paper methods: mdpalign_strict, mdpalign_fuzzy, ctfalign. "
                             "See VALID_MASKS for the legacy variants.")
    parser.add_argument("--k", type=float, default=150, help="Window size for masks in number of tokens for MDPAlign and number of blocks in the grid for CTFAlign")
    parser.add_argument("--sim_matrices_path", type=str, default="similarity_matrices")
    parser.add_argument("--preds_path",        type=str, default="preds")
    parser.add_argument("--backend_model", type=str, default=None,
                         help="HF ID or local path of the tokenizer to use for this model "
                              "(e.g. a finetune's backbone). Overrides the hf_model_name lookup.")
    args = parser.parse_args()

    model_name   = args.model_name
    layer        = args.layer
    input_folder = args.sim_matrices_path
    granularity  = args.granularity
    split        = args.split
    lang_pair    = args.lang_pair
    method       = args.method
    mask         = args.mask
    k            = args.k
    backend_model = args.backend_model
    assert mask in VALID_MASKS, (
        f"Invalid mask type {mask!r}. Choose one of: {', '.join(VALID_MASKS)}"
    )


    print("Device: cpu")
    
    best_layers_per_lp_and_model_sents = {
        "en-fr": {
            "bert-base-multilingual-cased": 9,
            "mmBERT-base":                  17,
            "xlm-roberta-large":            9,
            "EuroBERT-610m":                6,
            "LaBSE":                        5,
            "Qwen3-Embedding-4B":           7,
                    },
        "en-ro": {
            "bert-base-multilingual-cased": 9,
            "mmBERT-base":                  14,
            "xlm-roberta-large":            10,
            "EuroBERT-610m":                5,
            "LaBSE":                        5,
            "Qwen3-Embedding-4B":           8,
                    },
        "en-ja": {
            "bert-base-multilingual-cased": 8,
            "mmBERT-base":                  14,
            "xlm-roberta-large":            19,
            "EuroBERT-610m":                9,
            "LaBSE":                        8,
            "Qwen3-Embedding-4B":           23,
                    },
        "en-zh": {
            "bert-base-multilingual-cased": 8,
            "mmBERT-base":                  14,
            "xlm-roberta-large":            14,
            "EuroBERT-610m":                9,
            "LaBSE":                        5,
            "Qwen3-Embedding-4B":           8,
                    },
        "la-gr": {
            "bert-base-multilingual-cased": 8,
            "mmBERT-base":                  15,
            "xlm-roberta-large":            16,
            "EuroBERT-610m":                10,
            "LaBSE":                        8,
            "Qwen3-Embedding-4B":           15,
                    },
    }
    
    # best layers according to itermax=2
    best_layers_per_lp_and_model_docs = {
        "en-fr": {
            "mmBERT-base":                  15,
            "EuroBERT-610m":                9, 
            "LaBSE":                        11,
            "LaBSE-chunked":                9,
            "Qwen3-Embedding-4B":           19, 
            "Qwen3-Embedding-0.6B":         16, 
        },
        "en-ro": {
            "mmBERT-base":                  17,
            "EuroBERT-610m":                9,
            "LaBSE":                        8,
            "LaBSE-chunked":                5,
            "Qwen3-Embedding-4B":           20, 
            "Qwen3-Embedding-0.6B":         18, 
        },
        "en-ja": {
            "mmBERT-base":                  15,
            "EuroBERT-610m":                11,
            "LaBSE":                        8,
            "LaBSE-chunked":                12,
            "Qwen3-Embedding-4B":           20, 
            "Qwen3-Embedding-0.6B":         16, 
        },
        "en-zh": {
            "mmBERT-base":                  15,
            "EuroBERT-610m":                11,
            "LaBSE":                        8,
            "LaBSE-chunked":                9,
            "Qwen3-Embedding-4B":           20, 
            "Qwen3-Embedding-0.6B":         16, 
        },
        "la-gr": {
            "mmBERT-base":                  14,
            "EuroBERT-610m":                9,
            "LaBSE":                        8,
            "LaBSE-chunked":                11,
            "Qwen3-Embedding-4B":           21, 
            "Qwen3-Embedding-0.6B":         18, 
        },
    }


    if args.best_layer_only and granularity == "sentences":
        if lang_pair in best_layers_per_lp_and_model_sents:
            best_layer_dict = best_layers_per_lp_and_model_sents[lang_pair]
        else:
            # take the layer that was best most often across all language pairs
            all_models = {m for lp in best_layers_per_lp_and_model_sents.values() for m in lp}
            best_layer_dict = {}
            for m in all_models:
                counts = {}
                for lp in best_layers_per_lp_and_model_sents.values():
                    if m in lp:
                        counts[lp[m]] = counts.get(lp[m], 0) + 1
                best_layer_dict[m] = max(counts, key=counts.get)
    elif args.best_layer_only and granularity == "documents":
        if lang_pair in best_layers_per_lp_and_model_docs:
            best_layer_dict = best_layers_per_lp_and_model_docs[lang_pair]
        else:
            # take the layer that was best most often across all language pairs
            all_models = {m for lp in best_layers_per_lp_and_model_docs.values() for m in lp}
            best_layer_dict = {}
            for m in all_models:
                counts = {}
                for lp in best_layers_per_lp_and_model_docs.values():
                    if m in lp:
                        counts[lp[m]] = counts.get(lp[m], 0) + 1
                best_layer_dict[m] = max(counts, key=counts.get)

    hf_model_name = {
        "bert-base-multilingual-cased": "google-bert/bert-base-multilingual-cased",
        "embeddinggemma-300m":          "google/embeddinggemma-300m",
        "gte-multilingual-base":        "Alibaba-NLP/gte-multilingual-base",
        "LaBSE":                        "sentence-transformers/LaBSE",
        "LaBSE-chunked":                "sentence-transformers/LaBSE",
        "mmBERT-base":                  "jhu-clsp/mmBERT-base",
        "Qwen3-Embedding-0.6B":         "Qwen/Qwen3-Embedding-0.6B",
        "Qwen3-Embedding-4B":           "Qwen/Qwen3-Embedding-4B",
        "xlm-roberta-large":            "FacebookAI/xlm-roberta-large",
        "EuroBERT-610m":                "EuroBERT/EuroBERT-610M",
        "parallel-doc-simcse-mmbert-base-en-fr": "jhu-clsp/mmBERT-base",
        "parallel-doc-simcse-mmbert-base-en-de-fr-it": "jhu-clsp/mmBERT-base",
    }

    with open(".keys/hf.txt") as f:
        access_token = f.read().strip()

    for model_folder in os.listdir(input_folder):
        if model_name and str(model_folder).strip("/") != model_name:
            continue

        tokenizer_source = backend_model if backend_model else hf_model_name[str(model_folder).strip("/")]
        tokenizer = AutoTokenizer.from_pretrained(
            tokenizer_source, token=access_token
        )

        model_path = os.path.join(input_folder, model_folder)
        for layer_folder in os.listdir(model_path):
            if layer and str(layer) != str(layer_folder):
                continue
            if lang_pair and args.best_layer_only:
                if str(best_layer_dict[model_name]) != str(layer_folder):
                    continue
            layer_path = os.path.join(model_path, layer_folder)
            for gran_folder in os.listdir(layer_path):
                if granularity and granularity not in str(gran_folder):
                    continue
                gran_path = os.path.join(layer_path, gran_folder)
                for lang_pair_folder in os.listdir(gran_path):
                    if "en-gr" in str(lang_pair_folder) or "pt-gr" in str(lang_pair_folder) or ("en-cz" in str(lang_pair_folder) and split == "dev"):
                        continue
                    if lang_pair and lang_pair not in str(lang_pair_folder):
                        continue
                    if args.best_layer_only:
                        full_dict = best_layers_per_lp_and_model_sents if granularity == "sentences" else best_layers_per_lp_and_model_docs
                        lp_key = str(lang_pair_folder).strip("/")
                        if lp_key in full_dict and model_name in full_dict[lp_key]:
                            target_layer = full_dict[lp_key][model_name]
                        elif model_name in best_layer_dict:
                            target_layer = best_layer_dict[model_name]
                        else:
                            continue
                        if str(target_layer) != str(layer_folder):
                            continue
                    lang_pair_path = os.path.join(gran_path, lang_pair_folder)
                    for split_file in os.listdir(lang_pair_path):
                        if split not in str(split_file):
                            continue
                        split_file_path = os.path.join(lang_pair_path, split_file)
                        # Parse line-by-line rather than pd.read_json(..., lines=True):
                        # that combines every line into one JSON array and parses it in a
                        # single ujson call, which can fail to reserve memory for the
                        # combined structure even when each individual document is fine.
                        rows = []
                        raw_matrices = []
                        with open(split_file_path, 'r', encoding='utf-8') as f:
                            for line in f:
                                line = line.strip()
                                if not line:
                                    continue
                                record = json.loads(line)
                                raw_matrices.append(torch.tensor(record.pop("similarity_matrices")))
                                rows.append(record)
                        df = pd.DataFrame(rows)

                        if mask == "mdpalign_strict":
                            similarity_matrices = [
                                apply_mdpalign_strict(sm, k) for sm in raw_matrices
                            ]
                        elif mask == "mdpalign_fuzzy":
                            similarity_matrices = [
                                apply_mdpalign_fuzzy(sm, k) for sm in raw_matrices
                            ]
                        else:
                            similarity_matrices = raw_matrices

                        import time as _time
                        _t0 = _time.perf_counter()

                        if method == "simalign-argmax":
                            if mask == "ctfalign":
                                token_alignments = [
                                ctfalign(sm, "simalign-argmax", width=int(k),
                                         drop_negative=True)
                                for sm in similarity_matrices
                                ]
                            else:
                                token_alignments = [
                                    argmax_align(sm, drop_negative=True)
                                    for sm in similarity_matrices
                                ]

                        elif method == "simalign-itermax":
                            max_count = args.max_count
                            if mask == "ctfalign":
                                token_alignments = [
                                ctfalign(sm, "simalign-itermax", width=int(k),
                                         drop_negative=True)
                                for sm in similarity_matrices
                                ]
                            else:
                                token_alignments = [
                                    iter_max(sm.numpy(), max_count=max_count,
                                             drop_negative=True)
                                    for sm in similarity_matrices
                                ]

                        _elapsed = _time.perf_counter() - _t0
                        _n = len(similarity_matrices)
                        print(f"  ⏱  {method} mask={mask}: {_n} matrices in "
                              f"{_elapsed:.2f}s ({_elapsed / max(_n, 1):.3f}s/matrix)")

                        # Build b2w maps from the raw sentences (simalign-style:
                        # tokenize each whitespace word individually).
                        b2w_maps_1 = [build_b2w_map(tokenizer, s) for s in df["text_a"]]
                        b2w_maps_2 = [build_b2w_map(tokenizer, s) for s in df["text_b"]]

                        n_words_1 = [len(s.split()) for s in df["text_a"]]
                        n_words_2 = [len(s.split()) for s in df["text_b"]]

                        word_alignments = [
                            get_word_align_from_tok_align(
                                tokenizer,
                                tok_align,
                                b2w_1, b2w_2,
                                nw1, nw2,
                            )
                            for tok_align, b2w_1, b2w_2, nw1, nw2
                            in zip(token_alignments, b2w_maps_1, b2w_maps_2, n_words_1, n_words_2)
                        ]

                        df_out = df.copy()
                        if "similarity_matrices" in df_out.columns:
                            df_out = df_out.drop(columns=["similarity_matrices"])
                        df_out["pred_align"] = word_alignments

                        if method == "simalign-itermax":
                            method_label = method + f"_max_count={max_count}"
                        else:
                            method_label = method
                        if mask and mask != "none":
                            method_label += f"_mask={mask}_k={k}"
                        preds_folder = str(lang_pair_path).replace(args.sim_matrices_path, f"{args.preds_path}/{method_label}")
                        os.makedirs(preds_folder, exist_ok=True)
                        outpath = os.path.join(preds_folder, split_file)
                        df_out.to_json(outpath, lines=True, orient="records", force_ascii=False)
                        print(f"✅ Saved predictions to: {outpath}")


if __name__ == "__main__":
    main()
