"""
Re-writes best_k_summary_dev.tsv with * on the single best F1 per language pair
across all models and methods. AER is used as a tiebreaker (lower is better).
"""
import os

SUMMARY_FILE = os.path.join('results', 'best_k_summary_dev.tsv')


def main():
    preamble, header, rows = [], None, []

    with open(SUMMARY_FILE, encoding='utf-8') as f:
        for line in f:
            raw = line.rstrip('\n')
            if raw.startswith('#'):
                preamble.append(raw)
                continue
            if header is None:
                header = raw
                continue
            if not raw:
                continue
            parts = raw.split('\t')
            if len(parts) < 11:
                continue
            rows.append({
                'raw_parts': parts[:11],   # everything except the old star column
                'lang_pair': parts[4],
                'F1':        float(parts[9]),
                'AER':       float(parts[10]),
            })

    # Find best F1 (then lowest AER) per lang_pair
    best = {}
    for i, r in enumerate(rows):
        lp = r['lang_pair']
        if lp not in best or (r['F1'], -r['AER']) > (best[lp][1], -best[lp][2]):
            best[lp] = (i, r['F1'], r['AER'])

    best_indices = {idx for idx, _, _ in best.values()}

    # columns that contain decimal numbers (0-based within raw_parts)
    DECIMAL_COLS = {5, 7, 8, 9, 10}  # best_k, Precision, Recall, F1, AER

    with open(SUMMARY_FILE, 'w', encoding='utf-8') as f:
        for line in preamble:
            f.write(line + '\n')
        f.write(header + '\n')
        for i, r in enumerate(rows):
            parts = [
                p.replace('.', ',') if j in DECIMAL_COLS else p
                for j, p in enumerate(r['raw_parts'])
            ]
            star = '*' if i in best_indices else ''
            f.write('\t'.join(parts) + '\t' + star + '\n')

    print(f"Updated * markers for {len(best)} language pairs:")
    for lp, (idx, f1, aer) in sorted(best.items()):
        parts = rows[idx]['raw_parts']
        print(f"  {lp}: {parts[0]} / {parts[1]} / {parts[2]}  F1={f1:.3f}  AER={aer:.3f}")


if __name__ == '__main__':
    main()
