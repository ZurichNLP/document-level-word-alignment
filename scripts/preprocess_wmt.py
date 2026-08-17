import re
import json
import os
import argparse
import pandas as pd
from collections import defaultdict

SPAN_RE  = re.compile(r'<v>(.*?)</v>', re.DOTALL)
PUNCT_RE = re.compile(r'^[^\w\s]+$')

KEEP_CATEGORIES = {'omission', 'addition'}
SKIP_FILES      = {'mqm_generalMT2024_enes'}

LANG_PAIR_MAP = {
    'ende': 'en-de',
    'jazh': 'ja-zh',
}


def category_matches(category):
    cat = category.lower()
    return any(k in cat for k in KEEP_CATEGORIES)


def strip_tags(text):
    return SPAN_RE.sub(r'\1', text)


def tokenize_with_offsets(text):
    """Split text into tokens (punctuation separated) with char offsets into text."""
    tokens, offsets = [], []
    for m in re.finditer(r'\S+', text):
        chunk, chunk_start = m.group(), m.start()
        for sm in re.finditer(r'(\w+|[^\w\s])', chunk):
            tokens.append(sm.group())
            offsets.append((chunk_start + sm.start(), chunk_start + sm.end()))
    return tokens, offsets


def label_tokens(tokens, offsets, spans):
    """
    Return per-token binary labels:
      1.0  = token overlaps at least one addition/omission span (union across raters)
      0.0  = no error
     -1.0  = punctuation token (excluded from evaluation)
    """
    labels, categories = [], []
    for token, (start, end) in zip(tokens, offsets):
        matching = [
            s for s in spans
            if s['char_start'] is not None and start < s['char_end'] and end > s['char_start']
        ]
        if matching:
            labels.append(1.0)
            categories.append(matching[0]['category'])
        elif PUNCT_RE.match(token):
            labels.append(-1.0)
            categories.append(None)
        else:
            labels.append(0.0)
            categories.append(None)
    return labels, categories


def extract_spans(tagged_text, rater, category, severity, side):
    """Extract <v>...</v> spans with char offsets into the clean (untagged) text."""
    spans = []
    for m in SPAN_RE.finditer(tagged_text):
        if not m.group(1).strip():
            continue
        preceding_clean = strip_tags(tagged_text[:m.start()])
        start = len(preceding_clean)
        end   = start + len(m.group(1))
        spans.append({
            'rater':      rater,
            'category':   category,
            'severity':   severity,
            'side':       side,
            'span':       m.group(1),
            'char_start': start,
            'char_end':   end,
        })
    return spans


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--full', action='store_true',
                        help='Include all documents, not just those with addition/omission errors')
    args = parser.parse_args()

    input_dir  = 'wmt'
    output_dir = 'wmt/processed_full' if args.full else 'wmt/processed'

    for fname in sorted(os.listdir(input_dir)):
        if not (fname.endswith('.tsv') or fname.endswith('.tsv.1')):
            continue

        stem_check = re.sub(r'\.tsv(\.1)?$', '', fname)
        if stem_check in SKIP_FILES:
            continue

        fpath = os.path.join(input_dir, fname)
        df = pd.read_csv(fpath, sep='\t', dtype=str, quoting=3)
        df = df[df['doc'] != 'canary']
        df = df.dropna(subset=['source', 'target'])

        # Group all annotation rows by segment key.
        # Each row is one annotation from one rater; multiple errors per rater
        # per segment produce multiple rows with the same key.
        groups = defaultdict(list)
        for _, row in df.iterrows():
            key = (row['system'], row['doc'], row['docSegId'], row['globalSegId'])
            groups[key].append(row)

        # Build one record per segment. All segments are included regardless of
        # whether they have errors — clean segments get all-zero labels.
        # Rater annotations are aggregated as union: any rater marking a token
        # as an addition/omission → label = 1.
        records = []
        for (system, doc, docSegId, globalSegId), rows in groups.items():
            clean_source = strip_tags(rows[0]['source'])
            clean_target = strip_tags(rows[0]['target'])

            annotations = []
            for row in rows:
                if pd.isna(row.get('category')) or pd.isna(row.get('severity')):
                    continue
                if not category_matches(str(row['category'])):
                    continue
                # Omissions are marked in the source (content missing from target).
                # Additions are marked in the target (hallucinated content).
                is_omission = 'omission' in str(row['category']).lower()
                tagged_text = str(row['source']) if is_omission else str(row['target'])
                side        = 'source'           if is_omission else 'target'
                annotations.extend(
                    extract_spans(tagged_text, row['rater'], row['category'],
                                  row['severity'], side)
                )

            src_tokens, src_offsets = tokenize_with_offsets(clean_source)
            tgt_tokens, tgt_offsets = tokenize_with_offsets(clean_target)

            src_spans = [a for a in annotations if a['side'] == 'source']
            tgt_spans = [a for a in annotations if a['side'] == 'target']

            src_labels, src_cats = label_tokens(src_tokens, src_offsets, src_spans)
            tgt_labels, tgt_cats = label_tokens(tgt_tokens, tgt_offsets, tgt_spans)

            records.append({
                'text_a':              ' '.join(src_tokens),
                'text_b':              ' '.join(tgt_tokens),
                'labels_a':            src_labels,
                'labels_b':            tgt_labels,
                'token_categories_a':  src_cats,
                'token_categories_b':  tgt_cats,
                'system':              system,
                'doc':                 doc,
                'docSegId':            int(docSegId),
                'globalSegId':         int(globalSegId),
                'annotations':         annotations,
            })

        records.sort(key=lambda r: (r['system'], r['doc'], r['docSegId']))

        # Assemble segments into documents
        doc_groups = defaultdict(list)
        for rec in records:
            doc_groups[(rec['system'], rec['doc'])].append(rec)

        doc_records = []
        for (system, doc), segs in doc_groups.items():
            annotations = []
            for seg in segs:
                for ann in seg['annotations']:
                    annotations.append(dict(ann, docSegId=seg['docSegId']))

            doc_records.append({
                'text_a':             ' '.join(seg['text_a'] for seg in segs),
                'text_b':             ' '.join(seg['text_b'] for seg in segs),
                'labels_a':           sum((seg['labels_a'] for seg in segs), []),
                'labels_b':           sum((seg['labels_b'] for seg in segs), []),
                'token_categories_a': sum((seg['token_categories_a'] for seg in segs), []),
                'token_categories_b': sum((seg['token_categories_b'] for seg in segs), []),
                'system':             system,
                'doc':                doc,
                'annotations':        annotations,
            })

        doc_records.sort(key=lambda r: (r['system'], r['doc']))

        # Filter to error-containing documents unless --full is set
        if not args.full:
            doc_records = [r for r in doc_records if r['annotations']]
        error_doc_keys = {(r['system'], r['doc']) for r in doc_records}

        # Sentence-level: all segments from included documents
        sent_records = [r for r in records if (r['system'], r['doc']) in error_doc_keys]

        print(f"{fname}: {len(doc_records)} docs, {len(sent_records)} sentences "
              f"({'all' if args.full else 'errors only'}, "
              f"{len(records)} total segments)")

        stem = re.sub(r'\.tsv(\.1)?$', '', fname)
        lang_code = re.sub(r'mqm_generalMT2024_', '', stem)
        lang_pair = LANG_PAIR_MAP.get(lang_code)
        if not lang_pair:
            continue

        # Document-level
        doc_outdir = os.path.join(output_dir, 'documents', lang_pair)
        os.makedirs(doc_outdir, exist_ok=True)
        doc_outfile = os.path.join(doc_outdir, 'test.json')
        with open(doc_outfile, 'w', encoding='utf-8') as f:
            for rec in doc_records:
                doc_id = f"{rec['system']}_{rec['doc']}"
                f.write(json.dumps({
                    'sent_id':  doc_id,
                    'doc_id':   doc_id,
                    'system':   rec['system'],
                    'lang':     lang_pair,
                    'text_a':   rec['text_a'],
                    'text_b':   rec['text_b'],
                    'labels_a': rec['labels_a'],
                    'labels_b': rec['labels_b'],
                }, ensure_ascii=False) + '\n')
        print(f"  → documents: {doc_outfile} ({len(doc_records)} docs)")

        # Sentence-level
        sent_outdir = os.path.join(output_dir, 'sentences', lang_pair)
        os.makedirs(sent_outdir, exist_ok=True)
        sent_outfile = os.path.join(sent_outdir, 'test.json')
        with open(sent_outfile, 'w', encoding='utf-8') as f:
            for rec in sent_records:
                doc_id  = f"{rec['system']}_{rec['doc']}"
                sent_id = f"{doc_id}-s{rec['docSegId']}"
                f.write(json.dumps({
                    'sent_id':  sent_id,
                    'doc_id':   doc_id,
                    'system':   rec['system'],
                    'lang':     lang_pair,
                    'text_a':   rec['text_a'],
                    'text_b':   rec['text_b'],
                    'labels_a': rec['labels_a'],
                    'labels_b': rec['labels_b'],
                }, ensure_ascii=False) + '\n')
        print(f"  → sentences: {sent_outfile} ({len(sent_records)} sentences)")


if __name__ == '__main__':
    main()
