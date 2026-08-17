import json
import os
from collections import defaultdict

RAW_DIR    = 'wmt'
LANG_PAIRS = ['en-de', 'ja-zh']
TSV_STEM   = {'en-de': 'mqm_generalMT2024_ende', 'ja-zh': 'mqm_generalMT2024_jazh'}
CATS = ['addition', 'omission']   # addition → labels_b, omission → labels_a
LABEL_KEY = {'addition': 'labels_b', 'omission': 'labels_a'}
TEXT_KEY  = {'addition': 'text_b',   'omission': 'text_a'}


def token_stats(labels):
    err   = sum(1 for l in labels if l == 1.0)
    total = sum(1 for l in labels if l != -1.0)
    return err, total


def char_stats(text, labels):
    tokens = text.split()
    err   = sum(len(t) for t, l in zip(tokens, labels) if l == 1.0)
    total = sum(len(t) for t, l in zip(tokens, labels) if l != -1.0)
    return err, total


def load_total_docs(lang_pair):
    """Return (total_docs, docs_per_sys) from the raw TSV (unfiltered)."""
    import pandas as pd
    stem = TSV_STEM[lang_pair]
    for ext in ('.tsv.1', '.tsv'):
        path = os.path.join(RAW_DIR, stem + ext)
        if os.path.exists(path):
            df = pd.read_csv(path, sep='\t', dtype=str, quoting=3)
            df = df[df['doc'] != 'canary'].dropna(subset=['source', 'target'])
            pairs = df.groupby(['system', 'doc']).size()
            total = len(pairs)
            per_sys = pairs.groupby(level='system').size().to_dict()
            return total, per_sys
    return 0, {}


def collect(base, granularity, lang_pair):
    """Load stats for one (granularity, lang_pair). Returns dict or None."""
    path = os.path.join(base, granularity, lang_pair, 'test.json')
    if not os.path.exists(path):
        return None
    with open(path, encoding='utf-8') as f:
        records = [json.loads(line) for line in f if line.strip()]

    docs_with     = defaultdict(int)
    err_chars     = defaultdict(int)
    total_chars   = defaultdict(int)
    lengths_b     = []
    with_any      = 0

    sys_docs_with    = defaultdict(lambda: defaultdict(int))
    # Per-system breakdowns are still aggregated here but no longer printed:
    # the per-system tables were dropped from the paper. Kept so the numbers
    # can be recovered without re-deriving the counting logic.
    sys_err_chars    = defaultdict(lambda: defaultdict(int))
    sys_total_chars  = defaultdict(lambda: defaultdict(int))
    sys_with_any     = defaultdict(int)

    for d in records:
        sys = d['system']
        lengths_b.append(len(d['text_b']))
        has_error = False
        for cat in CATS:
            labels = d[LABEL_KEY[cat]]
            text   = d[TEXT_KEY[cat]]
            _, _   = token_stats(labels)   # unused here
            ec, tc = char_stats(text, labels)
            err_chars[cat]   += ec
            total_chars[cat] += tc
            if any(l == 1.0 for l in labels):
                docs_with[cat]          += 1
                sys_docs_with[sys][cat] += 1
                has_error = True
            sys_err_chars[sys][cat]   += ec
            sys_total_chars[sys][cat] += tc
        if has_error:
            with_any += 1
            sys_with_any[sys] += 1

    return {
        'total':          len(records),
        'with_any':       with_any,
        'docs_with':      docs_with,
        'err_chars':      err_chars,
        'total_chars':    total_chars,
        'len_min':        min(lengths_b),
        'len_mean':       sum(lengths_b) / len(lengths_b),
        'len_max':        max(lengths_b),
        'systems':        sorted({d['system'] for d in records}),
        'sys_with_any':   sys_with_any,
        'sys_docs_with':  sys_docs_with,
        'sys_err_chars':  sys_err_chars,
        'sys_total_chars':sys_total_chars,
    }


def main():
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('--full', action='store_true',
                        help='Use wmt/processed_full/ instead of wmt/processed/')
    args = parser.parse_args()

    base = 'wmt/processed_full' if args.full else 'wmt/processed'

    rows = []
    for lang_pair in LANG_PAIRS:
        d = collect(base, 'documents', lang_pair)
        s = collect(base, 'sentences', lang_pair)
        if d is None or s is None:
            continue
        total_all, total_per_sys = load_total_docs(lang_pair)
        rows.append({
            'lang_pair':     lang_pair,
            'total_docs_all':total_all,
            'total_per_sys': total_per_sys,
            'd': d,
            's': s,
        })

    # ── Overview table (paper: tab:wmt-overview) ─────────────────────────────
    # Cols: lang | docs (tot., err.) | sents (tot., err.) | mean len (doc, sent)
    #            | err % (add., omi.)
    # Only means are reported; min/max are collected but omitted for space.
    # The document- and sentence-level error percentages are computed over the
    # same characters and so are identical; one figure per error type is shown.
    print(r'\begin{table}[h]')
    print(r'  \centering\small')
    print(r'  \setlength{\tabcolsep}{4pt}')
    print(r'  \begin{tabular}{l rr rr rr rr}')
    print(r'    \toprule')
    print(r'    \textbf{Lang}'
          r' & \multicolumn{2}{c}{\textbf{Docs}}'
          r' & \multicolumn{2}{c}{\textbf{Sents}}'
          r' & \multicolumn{2}{c}{\textbf{Mean len}}'
          r' & \multicolumn{2}{c}{\textbf{Err \%}} \\')
    print(r'    \cmidrule(lr){2-3}\cmidrule(lr){4-5}'
          r'\cmidrule(lr){6-7}\cmidrule(lr){8-9}')
    print(r'    & tot. & err. & tot. & err. & doc & sent & add. & omi. \\')
    print(r'    \midrule')
    for r in rows:
        d, s = r['d'], r['s']
        add = 100 * d['err_chars']['addition'] / max(d['total_chars']['addition'], 1)
        omi = 100 * d['err_chars']['omission'] / max(d['total_chars']['omission'], 1)
        print(f"    {r['lang_pair']}"
              f" & {r['total_docs_all']} & {d['with_any']}"
              f" & {s['total']} & {s['with_any']}"
              f" & {d['len_mean']:.0f} & {s['len_mean']:.0f}"
              f" & {add:.1f} & {omi:.1f} \\\\")
    print(r'    \bottomrule')
    print(r'  \end{tabular}')
    print(r'  \caption{WMT 2024 MQM dataset statistics. '
          r'Doc/sent lengths are target-side character counts; only means shown. '
          r'\textit{err.} columns count documents/sentences containing at least '
          r'one omission or addition. \textit{add.} and \textit{omi.} report the '
          r'fraction (\%) of non-punctuation characters labeled as additions or '
          r'omissions.}')
    print(r'  \label{tab:wmt-overview}')
    print(r'\end{table}')


if __name__ == '__main__':
    main()
