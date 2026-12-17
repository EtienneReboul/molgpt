"""Normality, variance and one-sided significance tests over replicate runs.

Reads the <csv_name>_metrics.json sidecars written by generate.py (or by
evaluate/exact_metrics.py for samples generated before generate.py wrote them)
and runs, for each of validity / uniqueness / novelty:

  1. Shapiro-Wilk per condition, plus a Q-Q plot, to check normality.
  2. An F-test of variance equality per pair, plus Levene's test.
  3. One-sided two-sample t-tests for the three pre-specified hypotheses:
         randomized > canonical
         selected   > canonical
         selected   > randomized
     reported BOTH as Student's t (equal variances assumed) and Welch's t
     (not assumed), with Hedges' g and a one-sided confidence bound.
  4. Holm correction across the three comparisons within each metric.

ON USING THE F-TEST TO CHOOSE BETWEEN STUDENT AND WELCH. This script reports the
F-test because it was asked for, but it deliberately does not *branch* on it, and
the write-up should not either. Choosing the final test by the outcome of a
variance pretest inflates the Type I error rate of the procedure as a whole: the
pretest is itself underpowered, the two stages are not independent, and the
F-test is highly sensitive to non-normality, which is exactly the assumption
under question. The methodological literature is consistent on this
(Zimmerman 2004; Ruxton 2006; Delacre, Lakens & Leys 2017) and the recommendation
is to report Welch unconditionally, since it costs almost no power when variances
really are equal. In a balanced design at n = 20 the two tests agree to about
three decimals unless the variance ratio is extreme, so reporting both and noting
that they agree is both easier to defend than a pretest and more informative than
either alone. If they disagree, Welch is the one to believe.

A non-significant result is not evidence of equivalence. If the claim to be made
is that two conditions are the same rather than that one exceeds the other, that
needs an equivalence test (TOST) against a pre-specified margin, which --tost
will run.

Usage
-----
python evaluate/replicate_stats.py
python evaluate/replicate_stats.py --glob 'gen_rep_*_metrics.json' --figure figures/qq.png
python evaluate/replicate_stats.py --tost 0.002
"""

from __future__ import annotations

import argparse
import glob
import json
import os
import re

import numpy as np
import pandas as pd
from scipy import stats

NAME = re.compile(r'^gen_rep_(?P<condition>.+?)_s(?P<seed>\d+)(?:_metrics)?$')

METRICS = [('validity', 'validity'), ('unique', 'uniqueness'), ('novelty', 'novelty')]

# The three pre-specified one-sided hypotheses, as (greater, lesser).
COMPARISONS = [
    ('randomized', 'canonical'),
    ('selected', 'canonical'),
    ('selected', 'randomized'),
]

ORDER = ['canonical', 'randomized', 'selected']


def load(pattern):
    rows = []
    for path in sorted(glob.glob(pattern)):
        with open(path) as handle:
            payload = json.load(handle)
        stem = os.path.splitext(os.path.basename(path))[0]

        # Newer runs record condition and seed explicitly; older ones only encode
        # them in the filename, so fall back to parsing that.
        condition, seed = payload.get('condition'), payload.get('seed')
        if condition is None or seed is None:
            match = NAME.match(payload.get('csv_name') or stem) or NAME.match(stem)
            if match is None:
                print(f'  skipping {path}: cannot read condition/seed from the name')
                continue
            condition, seed = match['condition'], int(match['seed'])

        rows.append({
            'condition': condition,
            'seed': int(seed),
            'gpu': payload.get('gpu', 'unrecorded'),
            **{k: payload[k] for k in
               ('validity', 'unique', 'novelty', 'n_valid', 'n_unique', 'n_novel', 'n_requested')
               if k in payload},
        })
    if not rows:
        raise SystemExit(f'no metrics sidecars matched {pattern!r}')
    return pd.DataFrame(rows).sort_values(['condition', 'seed']).reset_index(drop=True)


def hedges_g(x, y):
    """Standardised mean difference x - y, bias-corrected for small samples."""
    nx, ny = len(x), len(y)
    pooled = np.sqrt(((nx - 1) * x.var(ddof=1) + (ny - 1) * y.var(ddof=1)) / (nx + ny - 2))
    if pooled == 0:
        return np.nan
    d = (x.mean() - y.mean()) / pooled
    return d * (1 - 3 / (4 * (nx + ny) - 9))


def f_test(x, y):
    """Two-sided F-test of equal variances. Sensitive to non-normality."""
    vx, vy = x.var(ddof=1), y.var(ddof=1)
    if vy == 0 or vx == 0:
        return np.nan, np.nan
    f = vx / vy
    dfx, dfy = len(x) - 1, len(y) - 1
    p = 2 * min(stats.f.cdf(f, dfx, dfy), stats.f.sf(f, dfx, dfy))
    return f, min(p, 1.0)


def holm(pvalues):
    """Holm-Bonferroni adjusted p-values, order preserved."""
    p = np.asarray(pvalues, dtype=float)
    order = np.argsort(p)
    m = len(p)
    adjusted = np.empty(m)
    running = 0.0
    for rank, idx in enumerate(order):
        running = max(running, (m - rank) * p[idx])
        adjusted[idx] = min(running, 1.0)
    return adjusted


def mde(sd, n, alpha=0.05, power=0.80):
    """Smallest one-sided difference detectable at the given power, two-sample."""
    z = stats.norm.ppf(1 - alpha) + stats.norm.ppf(power)
    return z * sd * np.sqrt(2.0 / n)


def describe(data):
    print('\n' + '=' * 78)
    print('RUNS PER CONDITION')
    print('=' * 78)
    counts = data.groupby('condition').size()
    print(counts.to_string())
    summary = data.groupby('condition')[[m for m, _ in METRICS]].agg(['mean', 'std', 'min', 'max'])
    print('\nDESCRIPTIVES (full precision)\n')
    print(summary.to_string(float_format=lambda v: f'{v:.6f}'))

    # SLURM assigns GPU models arbitrarily across an array, and different
    # architectures can differ in the last bits of a floating-point reduction.
    # An imbalance here would be a confound with condition, so it gets looked at
    # rather than assumed away.
    if data['gpu'].nunique() > 1:
        print('\nGPU MODEL BY CONDITION (a confound if badly unbalanced)\n')
        print(pd.crosstab(data['condition'], data['gpu']).to_string())
    else:
        print(f"\nall runs on one GPU model: {data['gpu'].iloc[0]}")
    return counts


def normality(data, metric, label):
    print('\n' + '-' * 78)
    print(f'NORMALITY — {label}   (Shapiro-Wilk; H0 = normal, so p > 0.05 is reassuring)')
    print('-' * 78)
    for condition in ORDER:
        x = data.loc[data.condition == condition, metric].to_numpy()
        if len(x) < 3:
            print(f'  {condition:12s} n={len(x)}  too few runs to test')
            continue
        ties = len(x) - len(np.unique(x))
        w, p = stats.shapiro(x)
        flag = '' if p > 0.05 else '   <-- rejects normality'
        print(f'  {condition:12s} n={len(x):3d}  W={w:.4f}  p={p:.4f}'
              f'  distinct={len(np.unique(x)):3d}  ties={ties:3d}{flag}')
        if ties > len(x) // 4:
            print('               NOTE: many tied values; Shapiro-Wilk is unreliable on '
                  'heavily tied data (check the metrics are not rounded)')


def variances(data, metric, label):
    print('\n' + '-' * 78)
    print(f'EQUALITY OF VARIANCES — {label}')
    print('-' * 78)
    print(f'  {"comparison":26s} {"F":>8s} {"p(F)":>8s} {"p(Levene)":>10s}   ratio sd')
    for a, b in COMPARISONS:
        x = data.loc[data.condition == a, metric].to_numpy()
        y = data.loc[data.condition == b, metric].to_numpy()
        if len(x) < 2 or len(y) < 2:
            continue
        f, pf = f_test(x, y)
        try:
            _, pl = stats.levene(x, y, center='median')
        except Exception:
            pl = np.nan
        sx, sy = x.std(ddof=1), y.std(ddof=1)
        ratio = sx / sy if sy else np.nan
        print(f'  {a + " vs " + b:26s} {f:8.3f} {pf:8.4f} {pl:10.4f}   {ratio:.3f}')


def significance(data, metric, label, alpha, tost_margin):
    print('\n' + '-' * 78)
    print(f'ONE-SIDED TESTS — {label}   (H1: first > second)')
    print('-' * 78)
    rows = []
    for a, b in COMPARISONS:
        x = data.loc[data.condition == a, metric].to_numpy()
        y = data.loc[data.condition == b, metric].to_numpy()
        if len(x) < 2 or len(y) < 2:
            continue
        t_s, p_s = stats.ttest_ind(x, y, equal_var=True, alternative='greater')
        t_w, p_w = stats.ttest_ind(x, y, equal_var=False, alternative='greater')
        diff = x.mean() - y.mean()

        # One-sided lower confidence bound on the difference, Welch.
        nx, ny = len(x), len(y)
        se = np.sqrt(x.var(ddof=1) / nx + y.var(ddof=1) / ny)
        if se > 0:
            num = (x.var(ddof=1) / nx + y.var(ddof=1) / ny) ** 2
            den = (x.var(ddof=1) / nx) ** 2 / (nx - 1) + (y.var(ddof=1) / ny) ** 2 / (ny - 1)
            dof = num / den if den else np.nan
            lower = diff - stats.t.ppf(1 - alpha, dof) * se
        else:
            dof, lower = np.nan, np.nan

        row = {'comparison': f'{a} > {b}', 'diff': diff, 'g': hedges_g(x, y),
               'p_student': p_s, 'p_welch': p_w, 'welch_df': dof, 'lower_bound': lower}

        if tost_margin is not None:
            # TOST: equivalence is claimed only if BOTH one-sided tests reject,
            # so the p-value of the pair is the larger of the two.
            #   lower: is diff > -margin?   upper: is diff < +margin?
            _, p_lower = stats.ttest_ind(x + tost_margin, y, equal_var=False,
                                         alternative='greater')
            _, p_upper = stats.ttest_ind(x - tost_margin, y, equal_var=False,
                                         alternative='less')
            row['p_tost'] = max(p_lower, p_upper)
        rows.append(row)

    frame = pd.DataFrame(rows)
    if frame.empty:
        return frame
    frame['p_welch_holm'] = holm(frame['p_welch'])
    frame['p_student_holm'] = holm(frame['p_student'])

    show = ['comparison', 'diff', 'g', 'p_student', 'p_welch', 'p_welch_holm', 'welch_df',
            'lower_bound']
    if 'p_tost' in frame:
        show.append('p_tost')
    print(frame[show].to_string(index=False, float_format=lambda v: f'{v:.4g}'))

    worst = (frame['p_student'] - frame['p_welch']).abs().max()
    print(f'\n  largest Student-vs-Welch disagreement in p: {worst:.4g}'
          f'  ({"they agree; report Welch" if worst < 0.01 else "they disagree; believe Welch"})')
    frame.insert(0, 'metric', metric)
    return frame


def power_note(data, metric, label):
    sds = [data.loc[data.condition == c, metric].std(ddof=1) for c in ORDER]
    ns = [int((data.condition == c).sum()) for c in ORDER]
    sd = float(np.nanmean(sds))
    n = int(min(ns))
    if not np.isfinite(sd) or sd == 0 or n < 2:
        return
    print(f'\n  sensitivity — {label}: pooled sd {sd:.6f} at n={n} per condition detects a '
          f'one-sided difference of {mde(sd, n):.6f} at 80% power')


def qq_figure(data, path):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    present = [c for c in ORDER if (data.condition == c).sum() >= 3]
    fig, axes = plt.subplots(len(METRICS), len(present),
                             figsize=(4.0 * len(present), 3.4 * len(METRICS)),
                             squeeze=False)
    for i, (metric, label) in enumerate(METRICS):
        for j, condition in enumerate(present):
            ax = axes[i][j]
            x = data.loc[data.condition == condition, metric].to_numpy()
            stats.probplot(x, dist='norm', plot=ax)
            ax.set_title(f'{label} — {condition}')
            ax.set_xlabel('Theoretical quantiles')
            ax.set_ylabel('Observed')
            ax.get_lines()[0].set_markerfacecolor('#1f77b4')
            ax.get_lines()[0].set_markeredgecolor('#1f77b4')
            ax.get_lines()[0].set_markersize(4)
            ax.get_lines()[1].set_color('#d62728')
    fig.tight_layout()
    os.makedirs(os.path.dirname(path) or '.', exist_ok=True)
    fig.savefig(path, dpi=200)
    print(f'\nQ-Q plot written to {path}')


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--glob', default='gen_rep_*_metrics.json',
                        help='metrics sidecars to read (default: %(default)s)')
    parser.add_argument('--figure', default='figures/replicate_qq.png',
                        help='where to write the Q-Q plot (default: %(default)s)')
    parser.add_argument('--no-figure', action='store_true', help='skip the Q-Q plot')
    parser.add_argument('--alpha', type=float, default=0.05, help='one-sided alpha')
    parser.add_argument('--tost', type=float, default=None, metavar='MARGIN',
                        help='also run an equivalence test with this margin')
    parser.add_argument('--out', default=None, help='write the test table to this CSV')
    args = parser.parse_args()

    data = load(args.glob)
    describe(data)

    tables = []
    for metric, label in METRICS:
        normality(data, metric, label)
        variances(data, metric, label)
        frame = significance(data, metric, label, args.alpha, args.tost)
        power_note(data, metric, label)
        if not frame.empty:
            tables.append(frame)

    if not args.no_figure:
        qq_figure(data, args.figure)

    if args.out and tables:
        combined = pd.concat(tables, ignore_index=True)
        os.makedirs(os.path.dirname(args.out) or '.', exist_ok=True)
        combined.to_csv(args.out, index=False)
        print(f'test table written to {args.out}')

    print('\nreminder: a non-significant one-sided test is not evidence of equivalence;')
    print('use --tost with a pre-specified margin if that is the claim.\n')


if __name__ == '__main__':
    main()
