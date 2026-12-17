"""Full-precision validity / uniqueness / novelty from an existing sample CSV.

WHY THIS EXISTS. generate.py used to write the three metrics as
np.round(..., 3). A quantum of 0.001 is the same order as the between-seed
differences in the replicate study, so the rounded columns cannot support a
variance estimate: two of three conditions came out with a standard deviation of
exactly 0.0000 over three seeds, which is an artifact of rounding and not a
measurement. Rounding is gone from generate.py, which now also writes a
<csv_name>_metrics.json of integer counts, but samples generated before that
change still carry the rounded columns. This script recomputes them exactly from
the stored molecules and writes the same sidecar, so old and new runs can go into
one table.

It reproduces generate.py's definitions exactly, including the detail that
validity divides by batch_size * gen_iter (= 512 * ceil(gen_size / 512)), which
is larger than --gen_size whenever gen_size is not a multiple of batch_size.
300000 requested at batch 512 means 300032 attempted, and using 300000 as the
denominator would shift every validity by +0.0001.

Usage
-----
python evaluate/exact_metrics.py gen_rep_canonical_s1.csv \
    --reference datasets/molgpt_classic.csv
python evaluate/exact_metrics.py 'gen_rep_*.csv' --reference datasets/molgpt_classic.csv
"""

from __future__ import annotations

import argparse
import glob
import json
import math
import os
import sys

import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'generate'))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'train'))

from utils import canonic_smiles  # noqa: E402  (needs the path above)


def canonical_set(smiles_iterable):
    """Canonical SMILES for everything parseable, as a set (None dropped)."""
    out = {canonic_smiles(s) for s in smiles_iterable if isinstance(s, str)}
    out.discard(None)
    return out


def load_reference(reference_csv):
    reference = pd.read_csv(reference_csv)
    reference.columns = reference.columns.str.lower()
    split_column = 'split' if 'split' in reference.columns else 'source'
    if split_column in reference.columns:
        reference = reference[reference[split_column] == 'train']
    print(f'[reference] {len(reference)} training rows from {reference_csv}')
    canonical = canonical_set(reference['smiles'].dropna())
    print(f'[reference] {len(canonical)} canonical training molecules')
    return canonical


def metrics_for(path, reference, gen_size, batch_size, count):
    sample = pd.read_csv(path, usecols=['smiles'])
    n_valid = len(sample)

    gen_iter = math.ceil(gen_size / batch_size)
    n_requested = batch_size * gen_iter * count

    unique = canonical_set(sample['smiles'])
    n_unique = len(unique)
    n_novel = len(unique - reference)

    return {
        'csv_name': os.path.splitext(os.path.basename(path))[0],
        'source': 'exact_metrics.py (recomputed from sample CSV)',
        'gen_size': gen_size,
        'batch_size': batch_size,
        'gen_iter': gen_iter,
        'count': count,
        'n_requested': n_requested,
        'n_valid': n_valid,
        'n_unique': n_unique,
        'n_novel': n_novel,
        'n_reference': len(reference),
        'validity': n_valid / n_requested,
        'unique': n_unique / n_valid,
        'novelty': n_novel / n_unique if n_unique else 0.0,
    }


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('samples', nargs='+',
                        help='sample CSV paths or globs')
    parser.add_argument('--reference', default='datasets/molgpt_classic.csv',
                        help='canonical dataset novelty is scored against (default: %(default)s)')
    parser.add_argument('--gen_size', type=int, default=300000,
                        help='the --gen_size the samples were generated with (default: %(default)s)')
    parser.add_argument('--batch_size', type=int, default=512,
                        help='the --batch_size the samples were generated with (default: %(default)s)')
    parser.add_argument('--count', type=int, default=1,
                        help="generate.py's `count` for these runs (default: %(default)s)")
    parser.add_argument('--overwrite', action='store_true',
                        help='recompute even when a _metrics.json already exists')
    args = parser.parse_args()

    paths = []
    for pattern in args.samples:
        matched = sorted(glob.glob(pattern))
        paths.extend(matched if matched else [pattern])
    paths = [p for p in paths if not p.endswith('_metrics.json')]
    if not paths:
        raise SystemExit('no sample CSVs matched')

    todo = []
    for path in paths:
        sidecar = os.path.splitext(path)[0] + '_metrics.json'
        if os.path.exists(sidecar) and not args.overwrite:
            print(f'[skip] {sidecar} exists (use --overwrite to redo)')
            continue
        todo.append((path, sidecar))

    if not todo:
        print('nothing to do')
        return

    # Built once, after the skip check, because canonicalising 1.6M training
    # molecules is the expensive part and is shared by every sample file.
    reference = load_reference(args.reference)

    for path, sidecar in todo:
        print(f'[compute] {path}')
        metrics = metrics_for(path, reference, args.gen_size, args.batch_size, args.count)
        metrics['novelty_reference'] = args.reference
        with open(sidecar, 'w') as handle:
            json.dump(metrics, handle, indent=2)
        print(f'  validity {metrics["validity"]:.6f}  '
              f'unique {metrics["unique"]:.6f}  '
              f'novelty {metrics["novelty"]:.6f}  → {sidecar}')


if __name__ == '__main__':
    main()
