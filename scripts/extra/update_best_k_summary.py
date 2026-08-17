import re
import os
import glob
from collections import defaultdict

RESULTS_DIR  = 'results'
SUMMARY_FILE = os.path.join(RESULTS_DIR, 'best_k_summary_dev.tsv')
SPLIT        = 'dev'


def parse_individual_summary(path):
    """Parse a per-method summary_best_{split}.tsv produced by eval.py."""
    rows = []
    with open(path, encoding='utf-8') as f:
        header_seen = False
        for line in f:
            line = line.rstrip('\n')
            if line.startswith('#'):
                continue
            if not header_seen:
                header_seen = True
                continue
            parts = line.split('\t')
            if len(parts) < 6:
                continue
            rows.append({
                'lang_pair':  parts[0],
                'best_layer': int(parts[1]),
                'Precision':  float(parts[2].replace(',', '.')),
                'Recall':     float(parts[3].replace(',', '.')),
                'F1':         float(parts[4].replace(',', '.')),
                'AER':        float(parts[5].replace(',', '.')),
            })
    return rows


def read_master_tsv(path):
    """Return (preamble_lines, header_line, data_rows) where data_rows are dicts."""
    preamble, header_line, rows = [], None, []
    with open(path, encoding='utf-8') as f:
        for line in f:
            raw = line.rstrip('\n')
            if raw.startswith('#'):
                preamble.append(raw)
                continue
            if header_line is None:
                header_line = raw
                continue
            if not raw:
                continue
            parts = raw.split('\t')
            if len(parts) < 11:
                continue
            def f(s): return float(s.replace(',', '.'))
            rows.append({
                'method':      parts[0],
                'mask':        parts[1],
                'model':       parts[2],
                'granularity': parts[3],
                'lang_pair':   parts[4],
                'best_k':      parts[5].replace(',', '.'),
                'best_layer':  parts[6],
                'Precision':   f(parts[7]),
                'Recall':      f(parts[8]),
                'F1':          f(parts[9]),
                'AER':         f(parts[10]),
            })
    return preamble, header_line, rows


def write_master_tsv(path, preamble, header_line, rows):
    with open(path, 'w', encoding='utf-8') as f:
        for line in preamble:
            f.write(line + '\n')
        f.write(header_line + '\n')
        for r in rows:
            star = '*' if r.get('best') else ''
            f.write(
                f"{r['method']}\t{r['mask']}\t{r['model']}\t{r['granularity']}\t"
                f"{r['lang_pair']}\t{r['best_k']}\t{r['best_layer']}\t"
                f"{r['Precision']:.3f}\t{r['Recall']:.3f}\t{r['F1']:.3f}\t{r['AER']:.3f}\t{star}\n"
            )


def mark_bests(rows):
    """Mark best F1 per (model, granularity, lang_pair) with *."""
    best_f1 = defaultdict(float)
    for r in rows:
        key = (r['model'], r['granularity'], r['lang_pair'])
        best_f1[key] = max(best_f1[key], r['F1'])
    for r in rows:
        key = (r['model'], r['granularity'], r['lang_pair'])
        r['best'] = (r['F1'] == best_f1[key])


def main():
    preamble, header_line, rows = read_master_tsv(SUMMARY_FILE)
    existing = {
        (r['method'], r['mask'], r['model'], r['granularity'], r['lang_pair'])
        for r in rows
    }

    # Scan result folders for new data
    data = defaultdict(list)
    for folder in sorted(glob.glob(os.path.join(RESULTS_DIR, '*_mask=*_k=*'))):
        folder_name = os.path.basename(folder)
        m = re.match(r'^(.+?)_mask=(.+?)_k=([\d.]+)$', folder_name)
        if not m:
            continue
        method, mask, k = m.group(1), m.group(2), float(m.group(3))

        for summary_path in glob.glob(
            os.path.join(folder, '*', '*', f'summary_best_{SPLIT}.tsv')
        ):
            path_parts = summary_path.replace('\\', '/').split('/')
            gran  = path_parts[-2]
            model = path_parts[-3]
            for row in parse_individual_summary(summary_path):
                key = (method, mask, model, gran, row['lang_pair'])
                data[key].append((k, row))

    # Build new rows for missing combinations
    added = 0
    for key in sorted(data):
        if key in existing:
            continue
        method, mask, model, gran, lp = key
        best_k, best = max(data[key], key=lambda x: x[1]['F1'])
        rows.append({
            'method':      method,
            'mask':        mask,
            'model':       model,
            'granularity': gran,
            'lang_pair':   lp,
            'best_k':      str(best_k),
            'best_layer':  str(best['best_layer']),
            'Precision':   best['Precision'],
            'Recall':      best['Recall'],
            'F1':          best['F1'],
            'AER':         best['AER'],
        })
        added += 1

    # Re-compute * markers across all rows
    mark_bests(rows)
    write_master_tsv(SUMMARY_FILE, preamble, header_line, rows)

    print(f"Added {added} new rows. * markers recomputed across {len(rows)} total rows.")


if __name__ == '__main__':
    main()
