"""Plot PPG-DaLiA S1's complete observation score and the two one-minute details."""
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.patheffects as effects
from matplotlib.colors import Normalize
from matplotlib.patches import Rectangle, ConnectionPatch
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / 'results/score_rivals'
STEM = 'PPG-DaLiA__S1'
RATE_LIMITS = (40, 210)


def trajectories(ax, times, reference, estimate):
    for values, name, style, width, shade in [
            (reference, 'Reference', '-', 1.25, 'black'),
            (estimate, 'Our estimate', '--', 1.32, '.24')]:
        line, = ax.plot(times, values, ls=style, lw=width, c=shade, label=name)
        line.set_path_effects([effects.Stroke(linewidth=width + 1.15, foreground='white'),
                               effects.Normal()])


def draw():
    with np.load(SOURCE / 'figure1_session.npz') as archive:
        score = archive['score']
        quality = archive['weight']
        estimate = archive['output']
    n = len(score)
    t = np.arange(1, n + 1)
    data = pd.read_csv(ROOT / 'results/classical/events.csv.gz',
                       usecols=['stem', 'end_s', 'reference', 'classic'])
    data = data[data.stem.eq(STEM)].set_index('end_s')
    ref = data.reference.reindex(t).to_numpy()
    np.testing.assert_allclose(estimate[data.index.to_numpy() - 1], data.classic,
                               atol=.01, rtol=0, equal_nan=True)
    shade = np.clip(score - score.max(axis=1, keepdims=True), -2.5, 0)
    shade[quality <= 0] = np.nan
    cases = pd.read_csv(SOURCE / 'figure1_readings.csv')
    # Five-second means of the displayed score keep dense overview bands legible.
    edges = np.arange(0, n, 5)
    counts = np.add.reduceat(np.isfinite(shade), edges, axis=0, dtype=np.int64)
    total = np.add.reduceat(np.nan_to_num(shade), edges, axis=0)
    mean = np.divide(total, counts, out=np.full_like(total, np.nan), where=counts > 0)

    plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 8,
                         'axes.spines.top': False, 'axes.spines.right': False,
                         'pdf.fonttype': 42})
    fig = plt.figure(figsize=(7.15, 4.28))
    gs = fig.add_gridspec(2, 2, left=.085, right=.982, top=.916, bottom=.166,
                          hspace=.68, wspace=.25, height_ratios=[1.08, 1])
    ax = fig.add_subplot(gs[0, :])
    norm = Normalize(-2.5, 0)
    yedges = np.arange(39, 212, 2)
    ax.pcolormesh((np.r_[edges, n] + .5) / 60, yedges, mean.T,
                  cmap='Greys', norm=norm, shading='flat', rasterized=True)
    ax.set(xlim=(0, n / 60), xticks=[0, 30, 60, 90, 120, 150], xlabel='Session time (min)')
    ax.set_title('A   PPG-DaLiA S1   Full recording', loc='left', fontweight='bold',
                 fontsize=9, pad=2)
    axes = [ax]
    detail_axes = {}
    interval_spans = {}
    # Place the left detail panel under the earlier interval so connectors don't cross.
    layout = []
    for key, title in [('clear', 'One band follows the pulse'),
                       ('mixed', 'A competing upper band')]:
        g = cases[cases['case'].eq(key)].set_index('end_s')
        start = int(g.block.iloc[0])
        layout.append((start, key, title))
    layout.sort(key=lambda row: row[0])
    for col, (_, key, title) in enumerate(layout):
        letter = 'B' if col == 0 else 'C'
        g = cases[cases['case'].eq(key)].set_index('end_s')
        start = int(g.block.iloc[0])
        last = start + 59
        interval_spans[key] = (start, last)
        detail = fig.add_subplot(gs[1, col], sharey=ax)
        axes.append(detail)
        detail_axes[key] = detail
        im = detail.imshow(shade[start - 1:last].T,
                           extent=[start - .5, last + .5, 39, 211],
                           origin='lower', aspect='auto', interpolation='nearest',
                           cmap='Greys', norm=norm)
        trajectories(detail, t[start - 1:last], ref[start - 1:last],
                     estimate[start - 1:last])
        detail.legend(loc='upper left', frameon=False, fontsize=7.4,
                      handlelength=2.3, ncol=1, borderaxespad=.35)
        detail.set(xlim=(start - .5, last + .5),
                   xticks=([7981, 8000, 8020, 8040] if key == 'clear' else [61, 80, 100, 120]),
                   xlabel='Session time (s)')
        detail.set_title(letter + '   ' + title, loc='left', weight='bold',
                         fontsize=8.8, pad=3)
        if key == 'mixed':
            for sec, tx, ty, label in [(82, 86, 185, 'Unknown'),
                                       (85, 87, 132, '2 × motion'),
                                       (110, 100, 163, '2 × reference')]:
                rate = g.loc[sec, 'rival_rate']
                detail.annotate(label, xy=(sec, rate), xytext=(tx, ty), ha='left', va='center',
                                fontsize=7.4,
                                arrowprops=dict(arrowstyle='-|>', color='.23', lw=.65, shrinkB=2),
                                bbox=dict(facecolor='white', edgecolor='none', pad=.4, alpha=.85))
    for panel in axes:
        panel.set(ylim=RATE_LIMITS, yticks=[40, 80, 120, 160, 200], ylabel='Rate (bpm)')
        panel.tick_params(labelsize=7.5, pad=2)

    # Magnifier shading on Panel A and connectors to the detail panels.
    for key in ('clear', 'mixed'):
        start, last = interval_spans[key]
        x0 = start / 60.0
        x1 = (last + 1) / 60.0
        rect = Rectangle((x0, 40), x1 - x0, 170, fill=True,
                         fc='0.55', ec='0.35', lw=0.6, alpha=0.32, zorder=5)
        ax.add_patch(rect)
        detail = detail_axes[key]
        con = ConnectionPatch(xyA=((x0 + x1) / 2, 40), coordsA=ax.transData,
                              xyB=((start + last) / 2, 211), coordsB=detail.transData,
                              arrowstyle='-', color='0.45', lw=0.75, ls=(0, (2, 2)),
                              alpha=0.85, zorder=4)
        fig.add_artist(con)

    bar = fig.colorbar(im, cax=fig.add_axes([.35, .057, .30, .016]),
                       orientation='horizontal', ticks=[-2.5, 0])
    bar.ax.set_xticklabels(['−2.5 or lower', '0 (highest)'])
    out = ROOT / 'figures/temporal_context'
    for ext in ['pdf', 'png']:
        fig.savefig(out / f'Figure_1.{ext}', dpi=360, facecolor='white')
    plt.close(fig)


if __name__ == '__main__':
    draw()
