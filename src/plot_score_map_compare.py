"""Figure 2 — paired score maps from our tracker vs reconstructed JOSS on PPG-DaLiA S1.

Two 60 s rows:
  A: 7,091–7,150 s — our map holds the pulse band; JOSS joint power is fragmented.
  B: 61–120 s — JOSS joint power holds a single band near the reference; our map
     spreads across a competing upper band.

Each panel is internally normalized by subtracting its own maximum so shading
is comparable within a panel but not across panels.
"""
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.patheffects as effects
from matplotlib.colors import Normalize
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / 'results/score_rivals'
STEM = 'PPG-DaLiA__S1'
RATE_LIMITS = (40, 210)

INTERVALS = [('A', 7091, 7150, 'Our map holds the pulse band'),
             ('B',   61,  120, 'JOSS joint power holds the pulse band')]


def _overlay(ax, times, reference, estimate, est_label):
    for values, name, style, lw, color in [
            (reference, 'Reference', '-', 1.3, 'black'),
            (estimate, est_label, '--', 1.3, '.24')]:
        line, = ax.plot(times, values, ls=style, lw=lw, c=color, label=name)
        line.set_path_effects([effects.Stroke(linewidth=lw + 1.15, foreground='white'),
                               effects.Normal()])


def draw():
    # --- our score map (per-second) and classical output ---
    with np.load(SOURCE / 'figure1_session.npz') as archive:
        score = archive['score']            # (n_sec, 86)
        quality = archive['weight']
        our_estimate = archive['output']
    bpm_our = np.arange(40, 212, 2)

    events = pd.read_csv(ROOT / 'results/classical/events.csv.gz',
                         usecols=['stem', 'end_s', 'reference', 'classic', 'joss'])
    events = events[events.stem.eq(STEM)].set_index('end_s').sort_index()

    # --- JOSS joint power at every 2 s end ---
    with np.load(SOURCE / 'joss_map_S1.npz') as archive:
        joss_ends = archive['ends']
        bpm_joss = archive['band_bpm']
        joss_power = archive['power']
    joss_lookup = {int(e): row for e, row in zip(joss_ends, joss_power)}

    plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 8,
                         'axes.spines.top': False, 'axes.spines.right': False,
                         'pdf.fonttype': 42})
    fig, axes = plt.subplots(2, 2, figsize=(7.15, 4.92),
                             gridspec_kw=dict(wspace=.22, hspace=.52,
                                              left=.085, right=.982,
                                              top=.951, bottom=.175))
    for row, (letter, start, last, title) in enumerate(INTERVALS):
        times = np.arange(start, last + 1)
        ref_seg = events.reference.reindex(times).to_numpy()
        our_out = our_estimate[start - 1:last]
        shade_ours = np.clip(score[start - 1:last] - score[start - 1:last].max(axis=1, keepdims=True), -2.5, 0)
        # Mask low-quality seconds
        q = quality[start - 1:last]
        shade_ours = np.where(q[:, None] > 0, shade_ours, np.nan)

        # Build JOSS map aligned to 2 s grid, converted to log-scale deficit per panel
        ends_in = [e for e in joss_ends if start <= e <= last]
        joss_pow = np.stack([joss_lookup[int(e)] for e in ends_in])
        # log power and clip to deficit in [-2.5, 0]
        pos = joss_pow.copy()
        pos[pos <= 0] = np.nan
        log_pow = np.log10(pos + 1e-12)
        log_pow[np.isnan(log_pow)] = -np.inf
        deficit = np.clip(log_pow - np.nanmax(log_pow), -2.5, 0)
        deficit = np.where(np.isfinite(deficit), deficit, np.nan)

        joss_output = events.joss.reindex(ends_in).to_numpy()
        joss_ref = events.reference.reindex(ends_in).to_numpy()

        # --- Left: our tracker ---
        ax_l = axes[row, 0]
        norm = Normalize(-2.5, 0)
        ax_l.imshow(shade_ours.T, extent=[start - .5, last + .5, 39, 211],
                    origin='lower', aspect='auto', interpolation='nearest',
                    cmap='Greys', norm=norm)
        _overlay(ax_l, times, ref_seg, our_out, 'Our estimate')
        ax_l.set_title(f'{letter}1   Our score map   {start}–{last} s',
                       loc='left', weight='bold', fontsize=8.8, pad=3)
        ax_l.set(xlim=(start - .5, last + .5), ylim=RATE_LIMITS,
                 yticks=[40, 80, 120, 160, 200], xlabel='Session time (s)',
                 ylabel='Rate (bpm)')
        ax_l.legend(loc='upper left', frameon=False, fontsize=7.4,
                    handlelength=2.3, borderaxespad=.35)

        # --- Right: JOSS joint power ---
        ax_r = axes[row, 1]
        bpm_edges = np.r_[bpm_joss[0] - (bpm_joss[1] - bpm_joss[0]) / 2,
                          (bpm_joss[:-1] + bpm_joss[1:]) / 2,
                          bpm_joss[-1] + (bpm_joss[-1] - bpm_joss[-2]) / 2]
        t_edges = np.r_[ends_in[0] - 1, (np.array(ends_in[:-1]) + np.array(ends_in[1:])) / 2,
                        ends_in[-1] + 1]
        ax_r.pcolormesh(t_edges, bpm_edges, deficit.T, cmap='Greys', norm=norm,
                        shading='flat', rasterized=True)
        _overlay(ax_r, np.array(ends_in), joss_ref, joss_output, 'JOSS estimate')
        ax_r.set_title(f'{letter}2   JOSS joint power   {start}–{last} s',
                       loc='left', weight='bold', fontsize=8.8, pad=3)
        ax_r.set(xlim=(start - .5, last + .5), ylim=RATE_LIMITS,
                 yticks=[40, 80, 120, 160, 200], xlabel='Session time (s)',
                 ylabel='Rate (bpm)')
        ax_r.legend(loc='upper left', frameon=False, fontsize=7.4,
                    handlelength=2.3, borderaxespad=.35)

    cbar_ax = fig.add_axes([.35, .082, .30, .013])
    cbar = fig.colorbar(plt.cm.ScalarMappable(norm=Normalize(-2.5, 0), cmap='Greys'),
                        cax=cbar_ax, orientation='horizontal', ticks=[-2.5, 0])
    cbar.ax.set_xticklabels(['−2.5 or lower', '0 (highest)'])
    cbar.set_label('Within-panel log deficit (not comparable across panels)',
                   fontsize=7.4, labelpad=2)

    out = ROOT / 'figures/temporal_context'
    out.mkdir(parents=True, exist_ok=True)
    for ext in ['pdf', 'png']:
        fig.savefig(out / f'Figure_2.{ext}', dpi=360, facecolor='white')
    plt.close(fig)


if __name__ == '__main__':
    draw()
