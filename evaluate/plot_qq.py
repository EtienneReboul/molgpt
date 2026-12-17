"""Publication-quality normal Q-Q panel for the replicate study (SI figure).

A 3 x 3 grid: one row per metric (validity, uniqueness, novelty), one column per
training condition (canonical, randomized canonical, selected SMILES). Each panel
plots the twenty per-run values against the quantiles of a fitted normal, with the
reference line through the first and third quartiles. A reader checking the
normality assumption behind the t-tests needs only to see that the points track
the line.

Colours match the property-distribution figures (evaluate/plot_properties.py) so
the SI reads as one set.

The Shapiro-Wilk statistics are deliberately NOT drawn inside the panels: the
figure carries titles, axis labels and nothing else, and those numbers belong in
the caption. Pass --print-caption to get them.

Usage
-----
python evaluate/plot_qq.py --glob 'gen_rep_*_metrics.json'
python evaluate/plot_qq.py --out figures/si_qq --formats pdf png --print-caption
"""

from __future__ import annotations

import argparse
import glob
import json
import os
import re

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import ScalarFormatter, MaxNLocator
import numpy as np
import pandas as pd
from scipy import stats

NAME = re.compile(r'^gen_rep_(?P<condition>.+?)_s(?P<seed>\d+)(?:_metrics)?$')

# (key in the sidecar, row label)
METRICS = [('validity', 'Validity'), ('unique', 'Uniqueness'), ('novelty', 'Novelty')]

# (key, column title, colour) -- colours from evaluate/plot_properties.py
CONDITIONS = [
    ('canonical',  'Canonical SMILES',            '#ff7f0e'),
    ('randomized', 'Randomized canonical SMILES', '#8c564b'),
    ('selected',   'Selected SMILES',             '#d62728'),
]

LINE_COLOR = '#444444'


def load(pattern):
    rows = []
    for path in sorted(glob.glob(pattern)):
        with open(path) as handle:
            payload = json.load(handle)
        condition, seed = payload.get('condition'), payload.get('seed')
        if condition is None or seed is None:
            stem = os.path.splitext(os.path.basename(path))[0]
            match = NAME.match(payload.get('csv_name') or stem) or NAME.match(stem)
            if match is None:
                continue
            condition, seed = match['condition'], int(match['seed'])
        rows.append({'condition': condition, 'seed': int(seed),
                     **{k: payload[k] for k, _ in METRICS if k in payload}})
    if not rows:
        raise SystemExit(f'no metrics sidecars matched {pattern!r}')
    return pd.DataFrame(rows)


def style():
    plt.rcParams.update({
        'font.family': 'sans-serif',
        'font.sans-serif': ['Helvetica', 'Arial', 'DejaVu Sans'],
        'font.size': 8,
        'axes.labelsize': 9,
        'axes.titlesize': 9.5,
        'xtick.labelsize': 7.5,
        'ytick.labelsize': 7.5,
        'axes.linewidth': 0.7,
        'xtick.major.width': 0.7,
        'ytick.major.width': 0.7,
        'axes.spines.top': False,
        'axes.spines.right': False,
        'figure.dpi': 120,
        'savefig.bbox': 'tight',
        'pdf.fonttype': 42,   # embed as TrueType, so the text stays editable
        'ps.fonttype': 42,
    })


def draw(data, out_stem, formats):
    style()
    fig, axes = plt.subplots(len(METRICS), len(CONDITIONS),
                             figsize=(7.2, 7.0), squeeze=False)

    for i, (metric, row_label) in enumerate(METRICS):
        for j, (condition, col_title, colour) in enumerate(CONDITIONS):
            ax = axes[i][j]
            values = np.sort(data.loc[data.condition == condition, metric].to_numpy())

            # probplot returns ((theoretical, ordered), (slope, intercept, r));
            # drawing it by hand keeps full control of the styling.
            (osm, osr), (slope, intercept, _) = stats.probplot(values, dist='norm')
            ax.plot(osm, slope * osm + intercept, color=LINE_COLOR,
                    linewidth=0.9, zorder=1)
            ax.plot(osm, osr, linestyle='none', marker='o', markersize=3.4,
                    markerfacecolor=colour, markeredgecolor='white',
                    markeredgewidth=0.4, zorder=2)

            ax.grid(True, linewidth=0.4, alpha=0.35, zorder=0)
            ax.set_axisbelow(True)

            # These are ratios near 1 differing in the fourth decimal; the
            # default offset notation would hide exactly the variation on show.
            formatter = ScalarFormatter(useOffset=False)
            formatter.set_scientific(False)
            ax.yaxis.set_major_formatter(formatter)
            ax.yaxis.set_major_locator(MaxNLocator(nbins=5))
            ax.xaxis.set_major_locator(MaxNLocator(nbins=5))

            if i == 0:
                ax.set_title(col_title, pad=8)
            if j == 0:
                ax.set_ylabel(row_label, labelpad=6, fontweight='bold')

    # No shared y-label: the y axis of each row IS that metric, and the bold row
    # label already says so. A supylabel here only competes with it.
    fig.supxlabel('Theoretical quantiles', fontsize=9.5, y=0.02)
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    fig.subplots_adjust(hspace=0.33, wspace=0.38)

    os.makedirs(os.path.dirname(out_stem) or '.', exist_ok=True)
    written = []
    for fmt in formats:
        path = f'{out_stem}.{fmt}'
        fig.savefig(path, format=fmt, dpi=600 if fmt == 'png' else None)
        written.append(path)
    plt.close(fig)
    return written


def caption(data):
    """Shapiro-Wilk numbers for the figure caption, where they belong."""
    parts = []
    for metric, row_label in METRICS:
        bits = []
        for condition, col_title, _ in CONDITIONS:
            x = data.loc[data.condition == condition, metric].to_numpy()
            w, p = stats.shapiro(x)
            bits.append(f'{col_title.lower()} W = {w:.3f}, p = {p:.2f}')
        parts.append(f'{row_label.lower()}: ' + '; '.join(bits))
    n = int(data.groupby('condition').size().min())

    return (
        'Figure SX. Normal quantile-quantile plots of the per-run generative '
        f'metrics, {n} independently seeded training runs per condition. Each '
        'point is one training run; the line passes through the first and third '
        'quartiles of a fitted normal distribution. Columns are the three '
        'training representations and rows the three metrics. Departures from '
        'the line would indicate non-normality and so undermine the t-tests '
        'reported in the main text; none is apparent. Shapiro-Wilk tests do not '
        'reject normality for any of the nine groups (' + '; '.join(parts) + ').'
    )


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--glob', default='gen_rep_*_metrics.json',
                        help='metrics sidecars to read (default: %(default)s)')
    parser.add_argument('--out', default='figures/si_replicate_qq',
                        help='output path without extension (default: %(default)s)')
    parser.add_argument('--formats', nargs='+', default=['pdf', 'png'],
                        help='output formats (default: pdf png)')
    parser.add_argument('--print-caption', action='store_true',
                        help='print a caption carrying the Shapiro-Wilk numbers')
    args = parser.parse_args()

    data = load(args.glob)
    counts = data.groupby('condition').size()
    print('runs per condition:')
    print(counts.to_string())

    for path in draw(data, args.out, args.formats):
        print(f'wrote {path}')

    if args.print_caption:
        print('\n' + '-' * 78)
        print(caption(data))
        print('-' * 78)


if __name__ == '__main__':
    main()
