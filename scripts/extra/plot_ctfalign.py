"""
Visualise the CTFAlign (coarse-to-fine pyramid masking) at 4 grid levels:
  1st (coarsest 2×2), 2nd, 3rd, last (token-level).

A synthetic diagonal similarity matrix is used as the input.

Usage:
    python scripts/plot_ctfalign.py
    python scripts/plot_ctfalign.py --m 16 --n 16 --outfile results/ctfalign.pdf
"""

import argparse
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
import matplotlib.patches as patches

TEAL  = "#009E73"
WHITE = "#FFFFFF"


def make_cmap():
    return mcolors.LinearSegmentedColormap.from_list("white_teal", [WHITE, TEAL])


def synthetic_sim(m, n, noise=0.10):
    """
    Non-monotonic similarity matrix: the first two thirds of the source
    are swapped relative to the target, breaking the monotonicity assumption.
      src [0,  s1) → tgt [t1, t2)   (first block → second position)
      src [s1, s2) → tgt [0,  t1)   (second block → first position)
      src [s2,  m) → tgt [t2,  n)   (third block stays)

    Fully vectorised — works efficiently for large m, n.
    """
    rng = np.random.default_rng(42)
    ii  = np.arange(m, dtype=float)[:, None] / max(m - 1, 1)   # (m, 1)
    jj  = np.arange(n, dtype=float)[None, :] / max(n - 1, 1)   # (1, n)

    s1, s2 = m // 3, 2 * m // 3
    t1, t2 = n // 3, 2 * n // 3

    # Normalised centre positions for each block's alignment
    n_pts = 12  # control points per block
    sigma = 0.035

    sim = np.zeros((m, n))

    def add_stripe(src_lo, src_hi, tgt_lo, tgt_hi):
        src_pts = np.linspace(src_lo, src_hi - 1, n_pts) / max(m - 1, 1)
        tgt_pts = np.linspace(tgt_lo, tgt_hi - 1, n_pts) / max(n - 1, 1)
        for di, dj in zip(src_pts, tgt_pts):
            sim[:] += np.exp(-((ii - di) ** 2 + (jj - dj) ** 2) / (2 * sigma ** 2))

    add_stripe(0,  s1, t1, t2)   # swap block 1 → position 2
    add_stripe(s1, s2, 0,  t1)   # swap block 2 → position 1
    add_stripe(s2, m,  t2, n)    # block 3 stays

    sim += rng.uniform(0, noise, (m, n))
    return np.clip(sim / sim.max(), 0, 1)


def argmax_intersect(sim):
    """Bidirectional argmax intersection (SimAlign argmax)."""
    fwd = sim.argmax(axis=1)
    bwd = sim.argmax(axis=0)
    return [(i, fwd[i]) for i in range(sim.shape[0]) if bwd[fwd[i]] == i]


def avg_pool(sim, bh, bw):
    """Average-pool sim into blocks of size bh×bw. Vectorised — O(m·n)."""
    m, n  = sim.shape
    nh    = (m + bh - 1) // bh
    nw    = (n + bw - 1) // bw
    ph, pw = nh * bh, nw * bw
    # Pad to exact multiple; track which cells are real vs padding
    padded = np.zeros((ph, pw))
    padded[:m, :n] = sim
    counts = np.zeros((ph, pw))
    counts[:m, :n] = 1.0
    sums   = padded.reshape(nh, bh, nw, bw).sum(axis=(1, 3))
    cnts   = counts.reshape(nh, bh, nw, bw).sum(axis=(1, 3))
    return sums / np.maximum(cnts, 1)


def pyramid_step(sim, bh, bw, width=10):
    """One pyramid level: pool → align → return (coarse_alignment, buffered_mask)."""
    m, n = sim.shape
    nh = (m + bh - 1) // bh
    nw = (n + bw - 1) // bw
    coarse      = avg_pool(sim, bh, bw)
    alignment   = argmax_intersect(coarse)
    coarse_mask = np.zeros((nh, nw))
    for ci, cj in alignment:
        r0 = max(ci - width, 0);  r1 = min(ci + width + 1, nh)
        c0 = max(cj - width, 0);  c1 = min(cj + width + 1, nw)
        coarse_mask[r0:r1, c0:c1] = 1.0
    full_mask = np.kron(coarse_mask, np.ones((bh, bw)))[:m, :n]
    return alignment, coarse_mask, full_mask


def collect_levels(sim, width=10):
    """Run the full pyramid; store the cumulative mask (applied to original sim)."""
    m, n = sim.shape
    bh   = max(m // (2 * width + 2), 1)
    bw   = max(n // (2 * width + 2), 1)
    cur  = sim.copy()
    cumulative_mask = np.ones((m, n))
    levels = []
    while True:
        nh = (m + bh - 1) // bh
        nw = (n + bw - 1) // bw
        alignment, coarse_mask, full_mask = pyramid_step(cur, bh, bw, width)
        cumulative_mask = cumulative_mask * full_mask
        levels.append({
            "bh": bh, "bw": bw,
            "nh": nh, "nw": nw,
            "full_mask":      full_mask,
            "cumulative_mask": cumulative_mask.copy(),
            "coarse_mask":    coarse_mask,
            "alignment":      alignment,
            "width":          width,
            "display":        sim * cumulative_mask,   # original sim × all masks so far
        })
        if bh == 1 and bw == 1:
            break
        cur = cur * full_mask
        bh  = max(bh // 2, 1)
        bw  = max(bw // 2, 1)
    return levels


def draw_grid(ax, m, n, nh, nw, color="#444444", lw=0.6):
    """Draw block boundaries as thin lines."""
    bh = (m + nh - 1) // nh
    bw = (n + nw - 1) // nw
    for bi in range(1, nh):
        y = bi * bh - 0.5
        ax.axhline(y, color=color, linewidth=lw, alpha=0.6)
    for bj in range(1, nw):
        x = bj * bw - 0.5
        ax.axvline(x, color=color, linewidth=lw, alpha=0.6)


def draw_aligned_blocks(ax, alignment, bh, bw, m, n, nh, nw, width=10,
                        color="#185FA5", lw=1.5):
    """Outline exact aligned block (solid) and its buffer region (dashed)."""
    for ci, cj in alignment:
        # Exact aligned block — solid outline
        y0 = ci * bh - 0.5;  x0 = cj * bw - 0.5
        h  = min(bh, m - ci * bh)
        w  = min(bw, n - cj * bw)
        ax.add_patch(patches.Rectangle(
            (x0, y0), w, h, linewidth=lw,
            edgecolor=color, facecolor="none", linestyle="-"
        ))
        # Buffer region — dashed outer box
        if width > 0:
            r0 = max(ci - width, 0);  r1 = min(ci + width + 1, nh)
            c0 = max(cj - width, 0);  c1 = min(cj + width + 1, nw)
            y0b = r0 * bh - 0.5;  x0b = c0 * bw - 0.5
            hb  = min((r1 - r0) * bh, m - r0 * bh)
            wb  = min((c1 - c0) * bw, n - c0 * bw)
            ax.add_patch(patches.Rectangle(
                (x0b, y0b), wb, hb, linewidth=lw * 0.8,
                edgecolor=color, facecolor="none",
                linestyle="--", alpha=0.6
            ))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--m",        type=int,  default=64)
    parser.add_argument("--n",        type=int,  default=64)
    parser.add_argument("--width",    type=int,  default=10,
                        help="Buffer width w around each aligned block")
    parser.add_argument("--sim_file", type=str,  default=None,
                        help="JSONL similarity-matrix file (overrides synthetic)")
    parser.add_argument("--doc_idx",  type=int,  default=3,
                        help="Row index to use from --sim_file")
    parser.add_argument("--outfile",  type=str,  default="results/ctfalign.pdf")
    args = parser.parse_args()

    if args.sim_file:
        import pandas as pd
        df  = pd.read_json(args.sim_file, lines=True)
        row = df.iloc[args.doc_idx]
        sim = np.array(row["similarity_matrices"], dtype=float).clip(0, 1)
        args.m, args.n = sim.shape
        # Gold alignment: sure_align word indices scaled to token space
        n_words_a = len(row["text_a"].split())
        n_words_b = len(row["text_b"].split())
        gold_dots = []
        for pair in (row.get("sure_align") or "").split():
            wi, wj = map(int, pair.split("-"))
            gold_dots.append((
                round(wi * args.m / max(n_words_a - 1, 1)),
                round(wj * args.n / max(n_words_b - 1, 1)),
            ))
        use_gold_lines = False
    else:
        sim = synthetic_sim(args.m, args.n)
        gold_dots      = None
        use_gold_lines = True

    levels = collect_levels(sim, width=args.width)

    # Pick 4 evenly-distributed levels including first and last
    n_levels = len(levels)
    if n_levels >= 3:
        step = (n_levels - 1) / 2
        indices = [round(i * step) for i in range(3)]
    else:
        indices = list(range(n_levels))

    selected = [levels[i] for i in indices]
    level_labels = [
        f"Step {idx + 1} (${lv['nh']}\\times{lv['nw']}$ blocks)"
        for idx, lv in zip(indices, selected)
    ]

    cmap = make_cmap()
    fig, axes = plt.subplots(1, len(selected), figsize=(2.8 * len(selected), 2.8),
                             sharey=True)
    if len(selected) == 1:
        axes = [axes]
    plt.subplots_adjust(wspace=0.08)   # tight horizontal gap

    for col, (ax, lv, label, is_last) in enumerate(zip(
            axes, selected, level_labels,
            [False] * (len(selected) - 1) + [True])):
        im = ax.imshow(lv["display"], aspect="equal", cmap=cmap,
                       vmin=0, vmax=1, origin="upper", interpolation="nearest")
        if lv["nh"] <= 128:
            draw_grid(ax, args.m, args.n, lv["nh"], lv["nw"])
        if lv["bh"] > 1 and len(lv["alignment"]) <= 200:
            draw_aligned_blocks(ax, lv["alignment"], lv["bh"], lv["bw"],
                                args.m, args.n, lv["nh"], lv["nw"], width=lv["width"])
        if is_last and lv["alignment"]:
            src = [i for i, j in lv["alignment"]]
            tgt = [j for i, j in lv["alignment"]]
            ax.scatter(tgt, src, color="#185FA5", s=8, zorder=5, linewidths=0)
        ax.set_title(label, fontsize=9, pad=5)
        ax.set_xlabel("Target token position $j$", fontsize=8)
        if col == 0:
            ax.set_ylabel("Source token position $i$", fontsize=8)
        else:
            ax.tick_params(labelleft=False)   # hide tick labels, keep the space used by plots
        ax.tick_params(labelsize=7)
        for spine in ["top", "right"]:
            ax.spines[spine].set_visible(False)

    # Shared colourbar to the right
    fig.subplots_adjust(right=0.88)
    cbar_ax = fig.add_axes([0.91, 0.15, 0.02, 0.70])
    cbar = fig.colorbar(im, cax=cbar_ax)
    cbar.set_label("Similarity", fontsize=8)
    cbar.ax.tick_params(labelsize=7)
    cbar.set_ticks([0, 0.5, 1])

    plt.savefig(args.outfile, bbox_inches="tight")
    plt.close()
    print(f"Saved: {args.outfile}")


if __name__ == "__main__":
    main()
