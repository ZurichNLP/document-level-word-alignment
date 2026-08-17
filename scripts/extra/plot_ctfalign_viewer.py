"""
Alternative CTFAlign visualisation matching the alignment-viewer.html mask-view aesthetic:
  - Blue gradient colormap (identical to wToRgb in the viewer)
  - Gold alignment dots coloured green (inside active region) / red (pruned)
  - Schematic non-monotonic example

Usage:
    python scripts/plot_ctfalign_viewer.py
    python scripts/plot_ctfalign_viewer.py --m 64 --n 64 --outfile results/ctfalign_viewer.pdf
"""

import argparse
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
import matplotlib.patches as patches

# ── Viewer colormap (matches wToRgb in alignment-viewer.html, light mode) ────
def _viewer_cmap():
    def wToRgb(w):
        return (
            (230 - w * 180) / 255,
            (240 - w * 160) / 255,
            (255 - w *  80) / 255,
        )
    colors = [wToRgb(w) for w in np.linspace(0, 1, 256)]
    return mcolors.LinearSegmentedColormap.from_list("viewer", colors)

CMAP      = _viewer_cmap()
ORANGE    = "#D55E00"   # block outlines
GREEN_DOT = "#2CA02C"   # gold alignment inside active region
RED_DOT   = "#CC0000"   # gold alignment pruned


# ── Shared helpers (same as plot_ctfalign.py) ─────────────────────────────────

def synthetic_sim(m, n, noise=0.10):
    rng = np.random.default_rng(42)
    ii  = np.arange(m, dtype=float)[:, None] / max(m - 1, 1)
    jj  = np.arange(n, dtype=float)[None, :] / max(n - 1, 1)
    s1, s2 = m // 3, 2 * m // 3
    t1, t2 = n // 3, 2 * n // 3
    n_pts = max(12, max(m, n) // 5)
    sigma = 0.035
    sim = np.zeros((m, n))
    def add_stripe(si0, si1, ti0, ti1):
        sp = np.linspace(si0, si1-1, n_pts) / max(m-1, 1)
        tp = np.linspace(ti0, ti1-1, n_pts) / max(n-1, 1)
        for di, dj in zip(sp, tp):
            sim[:] += np.exp(-((ii-di)**2 + (jj-dj)**2) / (2*sigma**2))
    add_stripe(0, s1, t1, t2)
    add_stripe(s1, s2, 0, t1)
    add_stripe(s2, m, t2, n)
    sim += rng.uniform(0, noise, (m, n))
    return np.clip(sim / sim.max(), 0, 1)


def argmax_intersect(sim):
    fwd = sim.argmax(axis=1)
    bwd = sim.argmax(axis=0)
    return [(i, fwd[i]) for i in range(sim.shape[0]) if bwd[fwd[i]] == i]


def avg_pool(sim, bh, bw):
    m, n = sim.shape
    nh, nw = (m+bh-1)//bh, (n+bw-1)//bw
    ph, pw = nh*bh, nw*bw
    pad = np.zeros((ph, pw)); pad[:m, :n] = sim
    cnt = np.zeros((ph, pw)); cnt[:m, :n] = 1.
    return (pad.reshape(nh,bh,nw,bw).sum((1,3)) /
            np.maximum(cnt.reshape(nh,bh,nw,bw).sum((1,3)), 1))


def pyramid_step(sim, bh, bw, width):
    m, n = sim.shape
    nh, nw = (m+bh-1)//bh, (n+bw-1)//bw
    coarse = avg_pool(sim, bh, bw)
    alignment = argmax_intersect(coarse)
    cmask = np.zeros((nh, nw))
    for ci, cj in alignment:
        cmask[max(ci-width,0):min(ci+width+1,nh),
              max(cj-width,0):min(cj+width+1,nw)] = 1.
    return alignment, np.kron(cmask, np.ones((bh,bw)))[:m,:n]


def collect_levels(sim, width):
    m, n = sim.shape
    bh, bw = max(m//(2*width+2),1), max(n//(2*width+2),1)
    cur, cum = sim.copy(), np.ones((m,n))
    levels = []
    while True:
        nh, nw = (m+bh-1)//bh, (n+bw-1)//bw
        alignment, full_mask = pyramid_step(cur, bh, bw, width)
        cum = cum * full_mask
        levels.append(dict(bh=bh,bw=bw,nh=nh,nw=nw,alignment=alignment,
                           width=width,cumulative_mask=cum.copy(),
                           display=sim*cum))
        if bh==1 and bw==1: break
        cur = cur * full_mask
        bh, bw = max(bh//2,1), max(bw//2,1)
    return levels


def gold_dots(m, n, n_per_stripe=30):
    """Sample points along the three synthetic alignment stripes."""
    s1, s2 = m//3, 2*m//3
    t1, t2 = n//3, 2*n//3
    pts = []
    for k in np.linspace(0, 1, n_per_stripe):
        pts.append((int(k*(s1-1)),         int(t1+k*(t2-t1-1))))   # block 1→2
        pts.append((int(s1+k*(s2-s1-1)),   int(k*(t1-1))))          # block 2→1
        pts.append((int(s2+k*(m-s2-1)),    int(t2+k*(n-t2-1))))    # block 3→3
    return pts


def draw_aligned_blocks(ax, alignment, bh, bw, m, n, nh, nw, width):
    for ci, cj in alignment:
        y0 = ci*bh-0.5; x0 = cj*bw-0.5
        h = min(bh, m-ci*bh); w = min(bw, n-cj*bw)
        ax.add_patch(patches.Rectangle((x0,y0),w,h, lw=1.5,
            edgecolor=ORANGE, facecolor="none", linestyle="-"))
        if width > 0:
            r0=max(ci-width,0); r1=min(ci+width+1,nh)
            c0=max(cj-width,0); c1=min(cj+width+1,nw)
            ax.add_patch(patches.Rectangle((c0*bw-0.5, r0*bh-0.5),
                min((c1-c0)*bw,n-c0*bw), min((r1-r0)*bh,m-r0*bh),
                lw=1.2, edgecolor=ORANGE, facecolor="none",
                linestyle="--", alpha=0.6))


def draw_grid(ax, m, n, nh, nw):
    bh, bw = (m+nh-1)//nh, (n+nw-1)//nw
    for bi in range(1,nh): ax.axhline(bi*bh-0.5, color="#555", lw=0.5, alpha=0.5)
    for bj in range(1,nw): ax.axvline(bj*bw-0.5, color="#555", lw=0.5, alpha=0.5)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--m",      type=int, default=64)
    parser.add_argument("--n",      type=int, default=64)
    parser.add_argument("--width",  type=int, default=10)
    parser.add_argument("--outfile",type=str, default="results/ctfalign_viewer.pdf")
    args = parser.parse_args()

    sim    = synthetic_sim(args.m, args.n)
    levels = collect_levels(sim, args.width)
    gdots  = gold_dots(args.m, args.n)

    n_levels = len(levels)
    if n_levels >= 4:
        step = (n_levels-1)/3
        indices = [round(i*step) for i in range(4)]
    else:
        indices = list(range(n_levels))
    selected = [levels[i] for i in indices]
    labels   = [f"Step {idx+1} (${lv['nh']}\\times{lv['nw']}$ blocks)"
                for idx, lv in zip(indices, selected)]

    fig, axes = plt.subplots(1, len(selected),
                             figsize=(4.0*len(selected), 4.0))
    if len(selected)==1: axes=[axes]

    for ax, lv, label in zip(axes, selected, labels):
        im = ax.imshow(lv["display"], aspect="equal", cmap=CMAP,
                       vmin=0, vmax=1, origin="upper", interpolation="nearest")
        if lv["nh"] <= 128:
            draw_grid(ax, args.m, args.n, lv["nh"], lv["nw"])
        if lv["bh"] > 1 and len(lv["alignment"]) <= 200:
            draw_aligned_blocks(ax, lv["alignment"], lv["bh"], lv["bw"],
                                args.m, args.n, lv["nh"], lv["nw"], lv["width"])

        # Gold alignment dots: green if active, red if pruned
        for (i, j) in gdots:
            i = min(max(i, 0), args.m-1)
            j = min(max(j, 0), args.n-1)
            inside = lv["cumulative_mask"][i, j] > 0.5
            ax.scatter(j, i, color=GREEN_DOT if inside else RED_DOT,
                       s=6, zorder=5, linewidths=0)

        ax.set_title(label, fontsize=11, pad=6)
        ax.set_xlabel("Target token $j$", fontsize=10)
        ax.set_ylabel("Source token $i$", fontsize=10)
        ax.tick_params(labelsize=9)
        for spine in ["top","right"]: ax.spines[spine].set_visible(False)

    # Legend: green / red dot meaning + colorbar
    from matplotlib.lines import Line2D
    handles = [
        Line2D([0],[0], marker='o', color='w', markerfacecolor=GREEN_DOT,
               markersize=6, label='gold align. (active)'),
        Line2D([0],[0], marker='o', color='w', markerfacecolor=RED_DOT,
               markersize=6, label='gold align. (pruned)'),
    ]
    axes[-1].legend(handles=handles, fontsize=8, loc="lower right",
                    framealpha=0.9, edgecolor="#ccc")

    fig.subplots_adjust(right=0.88, wspace=0.4)
    cbar_ax = fig.add_axes([0.91, 0.15, 0.02, 0.70])
    cbar = fig.colorbar(im, cax=cbar_ax)
    cbar.set_label("Similarity", fontsize=10)
    cbar.ax.tick_params(labelsize=9)
    cbar.set_ticks([0, 0.5, 1])

    plt.savefig(args.outfile, bbox_inches="tight")
    plt.close()
    print(f"Saved: {args.outfile}")


if __name__ == "__main__":
    main()
