"""Exploratory regularities behind the case studies.

Four questions, each tested on the released per-window tables only (no new
inference):

  L1  Does the score deficit of the near-reference candidate predict mis-lock?
  L2  Does sustained accuracy lower the hazard of a new onset, and does a longer
      stable lock lengthen or shorten the episode that follows?
  L3  Does the frequency gap between the reference rate and a motion harmonic
      explain the classical-vs-GRU difference, once motion load is held fixed?
  L4  At severe readings, how often is there no near-reference peak anywhere we
      can look (processed top three and raw optical top five)?

These are descriptive and retrospective. Nothing here is a prospective
prediction, and the score map in L1 is the same map the decoder consumes, so L1
is a calibration curve rather than an independent test.
"""
import numpy as np
import pandas as pd

R = 'results'
pd.set_option('display.width', 200)


def load():
    ev = pd.read_csv(f'{R}/classical/events.csv.gz', low_memory=False)
    rd = pd.read_csv(f'{R}/score_rivals/readings.csv.gz', low_memory=False)
    ep = pd.read_csv(f'{R}/classical/episodes.csv')
    ev['err_classic'] = (ev.classic - ev.reference).abs()
    ev['err_gru'] = (ev.gru - ev.reference).abs()
    return ev, rd, ep


def l1_calibration(ev, rd):
    d = rd[rd.near_deficit.notna() & rd.near_strong.notna()].merge(
        ev[['stem', 'end_s', 'err_classic', 'err_gru']], on=['stem', 'end_s'], how='inner')
    d['bin'] = pd.cut(d.near_deficit, [-.001, .001, .05, .15, .45, 1.2, 2.6],
                      labels=['0 (near is max)', '0-0.05', '0.05-0.15',
                              '0.15-0.45', '0.45-1.2', '>1.2'])
    g = d.groupby('bin', observed=True).agg(
        n=('err_classic', 'size'),
        severe_classic=('err_classic', lambda s: (s > 20).mean()),
        mae_classic=('err_classic', 'mean'),
        severe_gru=('err_gru', lambda s: (s > 20).mean()),
        mae_gru=('err_gru', 'mean'))
    d['rival'] = np.where(d.strong_rival, 'rival present', 'no rival')
    by_rival = d.pivot_table(index='bin', columns='rival', values='err_classic',
                             aggfunc=lambda s: (s > 20).mean(), observed=True)
    return g, by_rival


def l2_history(ev, ep):
    ev = ev.sort_values(['stem', 'end_s'])
    ev['accurate'] = (ev.err_classic <= 10).astype(np.int32)
    ev['severe'] = (ev.err_classic > 20).astype(np.int32)
    runs = {}
    for stem, g in ev.groupby('stem', sort=False):
        sev = g.severe.to_numpy()
        run = np.zeros(len(sev), dtype=np.int32)
        for i in range(len(sev)):
            run[i] = 0 if sev[i] else (run[i - 1] + 1 if i else 1)
        for t, r in zip(g.end_s.to_numpy(), run):
            runs[(stem, t)] = r

    c = ep[ep.method == 'classic'].copy()
    c['lock_before'] = [runs.get((s, t - 1), np.nan) for s, t in zip(c.stem, c.start)]
    c = c[c.lock_before.notna()]
    c['bin'] = pd.cut(c.lock_before, [0, 10, 30, 60, 180, 600, 1e9],
                      labels=['<=10 s', '10-30', '30-60', '60-180', '180-600', '>600'])
    by_lock = c[c.recovered].groupby('bin', observed=True).agg(
        episodes=('duration', 'size'), median=('duration', 'median'),
        mean=('duration', 'mean'))

    acc = ev[['stem', 'end_s', 'accurate']].copy()
    keys = set(zip(ep[ep.method == 'classic'].stem, ep[ep.method == 'classic'].start))
    acc['onset'] = [1 if (s, t) in keys else 0 for s, t in zip(acc.stem, acc.end_s)]
    acc['roll'] = acc.groupby('stem').accurate.transform(
        lambda s: s.rolling(60, min_periods=30).mean().shift(1))
    sub = acc[acc.roll.notna()].copy()
    sub['bin'] = pd.cut(sub.roll, [0, .5, .9, .999, 1.0],
                        labels=['<50%', '50-90%', '90-99.9%', '~100%'])
    hazard = sub.groupby('bin', observed=True).agg(
        seconds=('onset', 'size'), per_hour=('onset', lambda s: s.mean() * 3600))
    return by_lock, hazard, c


def l3_gap(ev):
    e = ev[ev.motion.notna() & (ev.motion > 0) & ev.reference.notna()].copy()
    ks = np.array([0.5, 1.0, 1.5, 2.0, 2.5, 3.0])
    e['gap'] = np.min(np.abs(e.reference.to_numpy()[:, None]
                             - ks[None, :] * e.motion.to_numpy()[:, None]), axis=1)
    e['gapbin'] = pd.cut(e.gap, [0, 5, 20, 200], labels=['<5', '5-20', '>20'])
    e['loadbin'] = pd.qcut(e.acc_rms, [0, .25, .5, .75, 1.0],
                           labels=['Q1 low', 'Q2', 'Q3', 'Q4 high'])
    by_load = e.groupby(['loadbin', 'gapbin'], observed=True).agg(
        n=('gap', 'size'), classic=('err_classic', 'mean'), gru=('err_gru', 'mean'))
    corr = {
        'gap_error': round(e[['gap', 'err_classic']].corr('spearman').iloc[0, 1], 3),
        'load_error': round(e[['acc_rms', 'err_classic']].corr('spearman').iloc[0, 1], 3),
    }
    return by_load, corr


def l4_evidence(ev, ce):
    opts = ev[['stem', 'end_s', 'opt1', 'opt2', 'opt3', 'opt4', 'opt5', 'reference', 'cohort']]
    ce = pd.read_csv(f'{R}/classical/observations/candidate_events.csv.gz',
                     usecols=['stem', 'end_s', 'method', 'err', 'pattern'])
    m = ce.merge(opts, on=['stem', 'end_s'], how='left')
    o = m[['opt1', 'opt2', 'opt3', 'opt4', 'opt5']].to_numpy()
    m['raw_near'] = (np.abs(o - m.reference.to_numpy()[:, None]) <= 5).any(axis=1)
    m = m[m.method == 'classic']
    sev = m[m.err > 20]
    return {
        'no_near_in_top3_or_raw5': round(((sev.pattern == 'no_near_in_top3') & ~sev.raw_near).mean(), 3),
        'raw5_absent_at_severe': round((~sev.raw_near).mean(), 3),
        'raw5_absent_overall': round((~m.raw_near).mean(), 3),
        'severe_n': int(len(sev)),
    }


if __name__ == '__main__':
    ev, rd, ep = load()
    ce = None
    g1, r1 = l1_calibration(ev, rd)
    print('L1  calibration by near-candidate deficit'); print(g1.round(3).to_string())
    print('\nL1  split by strong rival'); print(r1.round(3).to_string())
    by_lock, hazard, _ = l2_history(ev, ep)
    print('\nL2  episode duration by pre-onset non-severe run'); print(by_lock.round(1).to_string())
    print('\nL2  onset hazard by previous-60-s accuracy'); print(hazard.round(2).to_string())
    by_load, corr = l3_gap(ev)
    print('\nL3  error by motion load x frequency gap'); print(by_load.round(2).to_string())
    print('L3  rank correlations:', corr)
    print('\nL4  evidence availability'); print(l4_evidence(ev, ce))
