"""
Compute continuous hallucination scores from similarity matrices.

For each word, the score is 1 - max_similarity to any counterpart in the
other language (within the unmasked region). This mirrors the DiffAlign
approach in the SwissGov pipeline: a word with a close counterpart scores
near 0 (not a hallucination); a word with no similar counterpart scores
near 1 (likely hallucination/omission).

Supports the same masks as get_predictions.py:
  none                   plain 1 - max_sim (DiffAlign)
  mdpalign_fuzzy  Gaussian-weighted similarity matrix
  pyramid_hard           coarse-to-fine hard masking
"""
import os
import argparse
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from transformers import AutoTokenizer


# ── token → word utilities (shared with get_predictions.py) ─────────────────

def get_word_boundaries(text):
    boundaries, pos = [], 0
    for w in text.split():
        while pos < len(text) and text[pos].isspace():
            pos += 1
        if pos < len(text):
            boundaries.append((pos, pos + len(w)))
            pos += len(w)
    return boundaries


def build_b2w_map(tokenizer, sentence):
    word_boundaries = get_word_boundaries(sentence)
    enc = tokenizer(sentence, return_offsets_mapping=True,
                    return_special_tokens_mask=True,
                    add_special_tokens=True, truncation=False)
    b2w = []
    for (ts, te), is_special in zip(enc['offset_mapping'], enc['special_tokens_mask']):
        if is_special:
            continue
        assigned = None
        if not (ts == 0 and te == 0):
            for wi, (ws, we) in enumerate(word_boundaries):
                if ts < we and te > ws:
                    assigned = wi
                    break
        b2w.append(assigned)
    # fill None with nearest neighbour
    for i, wid in enumerate(b2w):
        if wid is None:
            for delta in range(1, len(b2w)):
                if i - delta >= 0 and b2w[i - delta] is not None:
                    b2w[i] = b2w[i - delta]; break
                if i + delta < len(b2w) and b2w[i + delta] is not None:
                    b2w[i] = b2w[i + delta]; break
    return b2w


def token_scores_to_word_scores(token_scores, b2w_map, n_words):
    """Average subword scores → one score per whitespace word."""
    buckets = [[] for _ in range(n_words)]
    for tok_idx, word_idx in enumerate(b2w_map):
        if word_idx is not None and tok_idx < len(token_scores):
            buckets[word_idx].append(token_scores[tok_idx])
    return [float(np.mean(b)) if b else 0.0 for b in buckets]


# ── mask functions ───────────────────────────────────────────────────────────

def apply_mdpalign_fuzzy(sim, k):
    """Gaussian soft belt; k = token-count tolerance on longer side."""
    m, n = sim.shape
    i_idx = torch.arange(m, dtype=torch.float32)[:, None] / max(m - 1, 1)
    j_idx = torch.arange(n, dtype=torch.float32)[None, :] / max(n - 1, 1)
    sigma = k / max(m, n)
    weights = torch.exp(-0.5 * ((i_idx - j_idx) / sigma) ** 2)
    return sim * weights


def _iter_max(sim_np, max_count=2):
    alpha = 0.9
    m, n = sim_np.shape
    fwd  = np.eye(n)[sim_np.argmax(axis=1)]
    bwd  = np.eye(m)[sim_np.argmax(axis=0)]
    inter = fwd * bwd.T
    if min(m, n) <= 2:
        rows, cols = np.where(inter > 0)
        return list(zip(rows.tolist(), cols.tolist()))
    count = 1
    while count < max_count:
        mx = 1.0 - np.tile(inter.sum(1)[:, None], (1, n)).clip(0, 1)
        my = 1.0 - np.tile(inter.sum(0)[None, :], (m, 1)).clip(0, 1)
        mask  = ((alpha * mx) + (alpha * my)).clip(0, 1)
        mz    = 1.0 - ((1.0 - mx) * (1.0 - my))
        if mx.sum() < 1.0 or my.sum() < 1.0:
            mask *= 0.0; mz *= 0.0
        new_sim = sim_np * mask
        new_inter = np.eye(n)[new_sim.argmax(axis=1)] * mz * \
                    (np.eye(m)[new_sim.argmax(axis=0)].T * mz)
        if np.array_equal(inter + new_inter, inter):
            break
        inter = inter + new_inter
        count += 1
    rows, cols = np.where(inter > 0)
    return list(zip(rows.tolist(), cols.tolist()))


def apply_pyramid_hard(sim, width=0, coarse_method='argmax'):
    """Coarse-to-fine hard masking; returns masked similarity matrix.
    coarse_method: 'argmax' or 'itermax' for the coarse-level alignment.
    """
    m, n = sim.shape
    block_h = max(m // (2 * width + 2), 1)
    block_w = max(n // (2 * width + 2), 1)
    while block_h >= 1 and block_w >= 1:
        n_blocks_h = (m + block_h - 1) // block_h
        n_blocks_w = (n + block_w - 1) // block_w
        coarse = F.avg_pool2d(
            sim[None, None].float(),
            kernel_size=(block_h, block_w),
            stride=(block_h, block_w),
            ceil_mode=True,
            count_include_pad=False,
        ).squeeze(0, 1)
        if coarse_method == 'itermax':
            alignment = _iter_max(coarse.cpu().numpy())
        else:
            src_to_tgt = coarse.argmax(dim=1)
            tgt_to_src = coarse.argmax(dim=0)
            alignment = [(i, src_to_tgt[i].item())
                         for i in range(n_blocks_h)
                         if tgt_to_src[src_to_tgt[i]] == i]
        if block_h == 1 and block_w == 1:
            return sim
        coarse_mask = torch.zeros(n_blocks_h, n_blocks_w, device=sim.device)
        for ci, cj in alignment:
            coarse_mask[max(ci-width,0):min(ci+width+1,n_blocks_h),
                        max(cj-width,0):min(cj+width+1,n_blocks_w)] = 1.0
        mask = F.interpolate(
            coarse_mask[None, None],
            size=(n_blocks_h * block_h, n_blocks_w * block_w),
            mode='nearest',
        ).squeeze(0, 1)[:m, :n]
        sim = sim * mask
        block_h = max(block_h // 2, 1)
        block_w = max(block_w // 2, 1)
    return sim


def apply_ctfalign(sim, width=0, coarse_method='argmax'):
    """Like apply_pyramid_hard but adds recovery+buffer: rescued cells (intersections
    of empty rows and empty columns) also receive a ±width buffer."""
    m, n = sim.shape
    block_h = max(m // 2, 1)
    block_w = max(n // 2, 1)
    while block_h >= 1 and block_w >= 1:
        n_blocks_h = (m + block_h - 1) // block_h
        n_blocks_w = (n + block_w - 1) // block_w
        coarse = F.avg_pool2d(
            sim[None, None].float(),
            kernel_size=(block_h, block_w),
            stride=(block_h, block_w),
            ceil_mode=True,
            count_include_pad=False,
        ).squeeze(0, 1)
        if coarse_method == 'itermax':
            alignment = _iter_max(coarse.cpu().numpy())
        else:
            src_to_tgt = coarse.argmax(dim=1)
            tgt_to_src = coarse.argmax(dim=0)
            alignment = [(i, src_to_tgt[i].item())
                         for i in range(n_blocks_h)
                         if tgt_to_src[src_to_tgt[i]] == i]
        if block_h == 1 and block_w == 1:
            return sim
        coarse_mask = torch.zeros(n_blocks_h, n_blocks_w, device=sim.device)
        for ci, cj in alignment:
            coarse_mask[max(ci-width,0):min(ci+width+1,n_blocks_h),
                        max(cj-width,0):min(cj+width+1,n_blocks_w)] = 1.0
        # Recovery: rescue intersections of empty rows and empty columns with buffer
        empty_rows = coarse_mask.sum(dim=1) == 0
        empty_cols = coarse_mask.sum(dim=0) == 0
        for ci, cj in (empty_rows[:, None] & empty_cols[None, :]).nonzero(as_tuple=False).tolist():
            coarse_mask[max(ci-width,0):min(ci+width+1,n_blocks_h),
                        max(cj-width,0):min(cj+width+1,n_blocks_w)] = 1.0
        mask = F.interpolate(
            coarse_mask[None, None],
            size=(n_blocks_h * block_h, n_blocks_w * block_w),
            mode='nearest',
        ).squeeze(0, 1)[:m, :n]
        sim = sim * mask
        block_h = max(block_h // 2, 1)
        block_w = max(block_w // 2, 1)
    return sim


# ── main ─────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--model_name',       type=str, required=True)
    parser.add_argument('--granularity',      type=str, required=True)
    parser.add_argument('--split',            type=str, default='test')
    parser.add_argument('--lang_pair',        type=str)
    parser.add_argument('--mask',             type=str, default='none',
                        choices=['none', 'mdpalign_fuzzy', 'pyramid_hard', 'ctfalign'])
    parser.add_argument('--k',                type=float, default=150.0)
    parser.add_argument('--width',            type=int,   default=0,
                        help='Pyramid block neighbourhood (pyramid_hard only)')
    parser.add_argument('--coarse_method',    type=str, default='argmax',
                        choices=['argmax', 'itermax'],
                        help='Coarse alignment method inside pyramid masking')
    parser.add_argument('--sim_matrices_path', type=str, default='similarity_matrices')
    parser.add_argument('--output_folder',    type=str, default='wmt/continuous_preds/')
    args = parser.parse_args()

    hf_model_name = {
        'bert-base-multilingual-cased': 'google-bert/bert-base-multilingual-cased',
        'mmBERT-base':                  'jhu-clsp/mmBERT-base',
        'xlm-roberta-large':            'FacebookAI/xlm-roberta-large',
        'LaBSE':                        'sentence-transformers/LaBSE',
        'EuroBERT-610m':                'EuroBERT/EuroBERT-610M',
        'Qwen3-Embedding-0.6B':         'Qwen/Qwen3-Embedding-0.6B',
        'Qwen3-Embedding-4B':           'Qwen/Qwen3-Embedding-4B',
        'gte-multilingual-base':        'Alibaba-NLP/gte-multilingual-base',
    }
    with open('.keys/hf.txt') as f:
        token = f.read().strip()
    tokenizer = AutoTokenizer.from_pretrained(
        hf_model_name[args.model_name], token=token)

    mask_label = args.mask if args.mask != 'none' else 'none'
    if args.mask == 'mdpalign_fuzzy':
        mask_label = f'mdpalign_fuzzy_k={args.k}'
    elif args.mask == 'pyramid_hard':
        mask_label = f'pyramid_hard_{args.coarse_method}_width={args.width}'
    elif args.mask == 'ctfalign':
        mask_label = f'ctfalign_{args.coarse_method}_width={args.width}'

    model_root = os.path.join(args.sim_matrices_path, args.model_name)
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
                    pred_scores_a, pred_scores_b = [], []

                    for _, row in df.iterrows():
                        sim = torch.tensor(row['similarity_matrices'], dtype=torch.float32).clamp(min=0)

                        if args.mask == 'mdpalign_fuzzy':
                            sim = apply_mdpalign_fuzzy(sim, args.k)
                        elif args.mask == 'pyramid_hard':
                            sim = apply_pyramid_hard(sim, args.width, args.coarse_method)
                        elif args.mask == 'ctfalign':
                            sim = apply_ctfalign(sim, args.width, args.coarse_method)

                        # 1 - max_sim per token: high score = no similar counterpart
                        tok_scores_a = (1 - sim.max(dim=1).values).clamp(0, 1).numpy()
                        tok_scores_b = (1 - sim.max(dim=0).values).clamp(0, 1).numpy()

                        n_words_a = len(row['text_a'].split())
                        n_words_b = len(row['text_b'].split())
                        b2w_a = build_b2w_map(tokenizer, row['text_a'])
                        b2w_b = build_b2w_map(tokenizer, row['text_b'])

                        pred_scores_a.append(token_scores_to_word_scores(tok_scores_a, b2w_a, n_words_a))
                        pred_scores_b.append(token_scores_to_word_scores(tok_scores_b, b2w_b, n_words_b))

                    df_out = df.drop(columns=['similarity_matrices'], errors='ignore')
                    df_out['pred_labels_a'] = pred_scores_a
                    df_out['pred_labels_b'] = pred_scores_b

                    out_dir = os.path.join(
                        args.output_folder, mask_label,
                        args.model_name, layer_folder, gran_folder, lp_folder)
                    os.makedirs(out_dir, exist_ok=True)
                    outpath = os.path.join(out_dir, split_file)
                    df_out.to_json(outpath, lines=True, orient='records', force_ascii=False)
                    print(f'✅ {outpath}')


if __name__ == '__main__':
    main()
