"""
Print LaTeX statistics table for the word alignment data in data/.
Outputs one combined table: lang pair × (doc counts, sent counts, doc len, sent len).
"""
import json
import os

DATA_DIR = 'data'
SPLITS   = ['dev', 'test']


def collect(granularity, lang_pair):
    """
    Load dev+test records for (granularity, lang_pair).
    Returns dict with per-split counts and text_b character-length stats, or None.
    """
    lp_dir = os.path.join(DATA_DIR, granularity, lang_pair)
    if not os.path.isdir(lp_dir):
        return None

    split_counts = {}
    lengths = []
    for split in SPLITS:
        path = os.path.join(lp_dir, f'{split}.json')
        if not os.path.exists(path):
            continue
        cnt = 0
        with open(path, encoding='utf-8') as f:
            for line in f:
                if line.strip():
                    rec = json.loads(line)
                    lengths.append(len(rec['text_b']))
                    cnt += 1
        split_counts[split] = cnt

    if not lengths:
        return None
    return {
        'split_counts': split_counts,
        'total':    sum(split_counts.values()),
        'len_min':  min(lengths),
        'len_mean': sum(lengths) / len(lengths),
        'len_max':  max(lengths),
    }


def fmt_count(split_counts, split):
    n = split_counts.get(split)
    return str(n) if n is not None else '--'


def fmt_len(stats, field):
    return f'{stats[field]:.0f}' if stats else '--'


def main():
    # Collect all lang pairs present in either granularity
    lang_pairs = set()
    for gran in ('documents', 'sentences'):
        gran_dir = os.path.join(DATA_DIR, gran)
        if os.path.isdir(gran_dir):
            lang_pairs.update(
                lp for lp in os.listdir(gran_dir)
                if os.path.isdir(os.path.join(gran_dir, lp))
            )
    SKIP = {'en-gr', 'pt-gr'}
    order = ['en-fr', 'en-ro', 'en-ja', 'en-zh', 'la-gr', 'en-cz']
    lang_pairs = [lp for lp in order if lp in lang_pairs] + \
                 sorted(lp for lp in lang_pairs if lp not in order and lp not in SKIP)

    rows = []
    for lp in lang_pairs:
        d = collect('documents', lp)
        s = collect('sentences', lp)
        if d is None and s is None:
            continue
        rows.append({'lang_pair': lp, 'd': d, 's': s})

    # ── Table (paper: tab:alignment-data) ────────────────────────────────────
    # Cols: lang | docs (dev, test) | sents (dev, test) | mean len (doc, sent)
    # Only means are reported; min/max are collected but omitted for space.
    print(r'\begin{table}[ht]')
    print(r'  \centering\small')
    print(r'  \setlength{\tabcolsep}{3pt}')
    print(r'  \begin{tabular}{l rr rr rr}')
    print(r'    \toprule')
    print(r'    \textbf{Lang}'
          r' & \multicolumn{2}{c}{\textbf{Docs}}'
          r' & \multicolumn{2}{c}{\textbf{Sents}}'
          r' & \multicolumn{2}{c}{\textbf{Mean len}} \\')
    print(r'    \cmidrule(lr){2-3}\cmidrule(lr){4-5}\cmidrule(lr){6-7}')
    print(r'    & dev & test & dev & test & doc & sent \\')
    print(r'    \midrule')
    for r in rows:
        d, s = r['d'], r['s']
        doc_dev  = fmt_count(d['split_counts'], 'dev')  if d else '--'
        doc_test = fmt_count(d['split_counts'], 'test') if d else '--'
        sen_dev  = fmt_count(s['split_counts'], 'dev')  if s else '--'
        sen_test = fmt_count(s['split_counts'], 'test') if s else '--'
        print(f"    {r['lang_pair']}"
              f" & {doc_dev} & {doc_test}"
              f" & {sen_dev} & {sen_test}"
              f" & {fmt_len(d, 'len_mean')} & {fmt_len(s, 'len_mean')}"
              r" \\")
    print(r'    \bottomrule')
    print(r'  \end{tabular}')
    print(r'  \caption{Word alignment dataset statistics. '
          r'Lengths are target-side (\textit{text\_b}) character counts; '
          r'only means shown for space. '
          r'\texttt{--} indicates no data for that split.}')
    print(r'  \label{tab:alignment-data}')
    print(r'\end{table}')


if __name__ == '__main__':
    main()
