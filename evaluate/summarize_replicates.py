"""Mean and spread of validity / uniqueness / novelty across replicate runs.

Reads the per-run sample CSVs written by caius_replicates.sh and reports, per
condition, the mean and standard deviation over seeds. The point of the table is
the standard deviation: it says whether a difference between conditions is
larger than what re-training the same condition with another seed moves it.

Novelty is taken from the CSVs as generate.py wrote it, which is correct for
these runs because the array passes one shared canonical --novelty_reference to
every condition. For samples generated before that flag existed, recompute it
first with evaluate/recompute_novelty.py.

Usage
-----
python evaluate/summarize_replicates.py
python evaluate/summarize_replicates.py --glob 'gen_rep_*.csv' --out reports/replicates.csv
"""

from __future__ import annotations

import argparse
import glob
import os
import re

import pandas as pd

# gen_rep_<condition>_s<seed>.csv
NAME = re.compile(r'^gen_rep_(?P<condition>.+)_s(?P<seed>\d+)$')

METRICS = ['validity', 'unique', 'novelty']


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--glob', default='gen_rep_*.csv', help='sample CSVs to read (default: %(default)s)')
    parser.add_argument('--out', default=None, help='also write the per-run table to this CSV')
    args = parser.parse_args()

    paths = sorted(glob.glob(args.glob))
    if not paths:
        raise SystemExit(f'no sample CSVs matched {args.glob!r}')

    rows = []
    for path in paths:
        match = NAME.match(os.path.splitext(os.path.basename(path))[0])
        if match is None:
            print(f'  skipping {path}: name does not look like gen_rep_<condition>_s<seed>.csv')
            continue

        # generate.py repeats the run-level metrics on every row, so the first
        # row carries them; usecols keeps this cheap on a 300k-row file.
        sample = pd.read_csv(path, usecols=lambda c: c in set(METRICS) | {'smiles'})
        row = {'condition': match['condition'], 'seed': int(match['seed']), 'n_valid': len(sample)}
        row.update({m: sample[m].iloc[0] for m in METRICS if m in sample})
        rows.append(row)

    per_run = pd.DataFrame(rows).sort_values(['condition', 'seed']).reset_index(drop=True)
    print('\nper run\n')
    print(per_run.to_string(index=False))

    present = [m for m in METRICS if m in per_run.columns]
    summary = per_run.groupby('condition')[present].agg(['mean', 'std', 'count'])
    print('\nper condition (std over seeds)\n')
    print(summary.round(4).to_string())

    print('\nread as: a gap between conditions is only meaningful if it is')
    print('clearly larger than the std within each of them.\n')

    if args.out:
        os.makedirs(os.path.dirname(args.out) or '.', exist_ok=True)
        per_run.to_csv(args.out, index=False)
        print(f'per-run table written to {args.out}')


if __name__ == '__main__':
    main()
