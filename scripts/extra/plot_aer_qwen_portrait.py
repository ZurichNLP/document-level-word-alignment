"""
Generate AER_qwen_langpair_portrait_clean.pdf for the ACL paper.
Single-column portrait figure (3.3 x 4.0 inches).
"""
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.lines import Line2D
import numpy as np

lang_pairs = ['la–gr', 'en–ja', 'en–fr', 'en–ro', 'en–zh', 'en–cz']
sent_data  = [0.297, 0.542, 0.117, 0.366, 0.253, 0.197]
doc_sim    = [0.443, 0.602, 0.252, 0.366, 0.282, 0.208]
ours       = [0.301, 0.523, 0.218, 0.343, 0.259, 0.192]

# Wong color-blind-friendly palette
colors = ['#E69F00', '#56B4E9', '#009E73', '#F0E442', '#0072B2', '#D55E00']

n = len(lang_pairs)
y = np.arange(n)
bar_h = 0.32
gap   = 0.06

fig, ax = plt.subplots(figsize=(3.3, 4.0))
fig.patch.set_facecolor('white')

for i in range(n):
    col   = colors[i]
    y_top = y[i] + gap / 2 + bar_h / 2
    y_bot = y[i] - gap / 2 - bar_h / 2

    # document-level SimAlign (transparent + thin outline)
    ax.barh(y_top, doc_sim[i], bar_h, color=col, alpha=0.2,
            edgecolor=col, linewidth=0.8)
    # document-level Ours (dark, no border)
    ax.barh(y_bot, ours[i], bar_h, color=col, alpha=0.85, edgecolor='none')

    # sentence-level: fine dashed vertical line, matching HTML dash pattern (4,3)
    ax.plot([sent_data[i]] * 2,
            [y_bot - bar_h / 2, y_top + bar_h / 2],
            color=col, linewidth=1.0, linestyle=(0, (4, 3)), zorder=5)

    # value labels
    ax.text(doc_sim[i] + 0.008, y_top, f'{doc_sim[i]:.3f}',
            va='center', ha='left', fontsize=6.5, color=col)
    ax.text(ours[i] + 0.008, y_bot, f'{ours[i]:.3f}',
            va='center', ha='left', fontsize=6.5, color=col, fontweight='semibold')

ax.set_yticks(y)
ax.set_yticklabels(lang_pairs, fontsize=8.5, color='#444444')
ax.set_xlabel('Alignment Error Rate (AER)\n← lower is better',
              fontsize=7.5, color='#888888', labelpad=6)
ax.tick_params(axis='x', colors='#888888', labelsize=7.5, length=0)
ax.tick_params(axis='y', length=0)
ax.set_xlim(0, max(doc_sim) * 1.3)

# Remove all spines
for spine in ax.spines.values():
    spine.set_visible(False)

# Subtle grid lines only on x-axis
ax.xaxis.grid(True, color='#888888', alpha=0.15, linewidth=0.5)
ax.set_axisbelow(True)

legend_elements = [
    Line2D([0], [0], color='#888888', linewidth=1.0, linestyle=(0, (4, 3)),
           label='sentence-level SimAlign'),
    mpatches.Patch(facecolor='#888888', alpha=0.2, edgecolor='#888888',
                   linewidth=0.8, label='document-level SimAlign'),
    mpatches.Patch(facecolor='#888888', alpha=0.85, edgecolor='none',
                   label='document-level Ours'),
]
ax.legend(handles=legend_elements, fontsize=6.5, loc='upper right',
          frameon=True, framealpha=0.9, edgecolor='#dddddd',
          handlelength=1.8, handletextpad=0.5, borderpad=0.6,
          labelcolor='#444444')

plt.tight_layout(pad=0.4)
out = 'AER_qwen_langpair_portrait_clean.pdf'
plt.savefig(out, format='pdf', bbox_inches='tight')
print(f'Saved {out}')
