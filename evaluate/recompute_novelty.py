"""Recompute novelty for already-generated samples against a canonical reference.

Novelty in generate.py is a string comparison: a generated molecule counts as
novel when its canonical SMILES is absent from the training set. That is only
correct when the training set is itself canonical. It is for the canonical
dataset; it is not for the selected-SMILES dataset (non-canonical atom ordering
with explicit bonds) nor for the block dataset (the molecule cut into
fragments), so for those two nothing ever matched and novelty came out as
exactly 1.000.

generate.py now builds the reference properly, but the samples in the paper were
produced before that. This recomputes their novelty without re-sampling, which
is why it exists as a separate script.

The reference must hold the same MOLECULES, whole and canonical. Canonicalising
the selected-SMILES column would also work -- it is the same molecule in another
notation -- but the block column would not: 'frag1.frag2' canonicalises to a
disconnected structure, not the parent. The canonical dataset all three were
built from is the one reference valid for all of them, so it is the default.

Usage
-----
python evaluate/recompute_novelty.py \
    gen_classic_300k.csv gen_block_300k.csv gen_smiles_selection_300k.csv

python evaluate/recompute_novelty.py gen_classic_aug_300000.csv --reference datasets/molgpt_classic.csv
"""

from __future__ import annotations

import argparse
import os
import sys

import pandas as pd
from rdkit import Chem, RDLogger

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'generate'))

RDLogger.DisableLog('rdApp.*')


def canonicalize(smiles):
    if not isinstance(smiles, str) or not smiles:
        return None
    mol = Chem.MolFromSmiles(smiles)
    return Chem.MolToSmiles(mol) if mol is not None else None


def load_reference(path):
    data = pd.read_csv(path, usecols=lambda c: c.lower() in {'smiles', 'split', 'source'})
    data.columns = data.columns.str.lower()
    split_column = 'split' if 'split' in data.columns else 'source'
    if split_column in data.columns:
        data = data[data[split_column] == 'train']
    reference = {canonicalize(s) for s in data['smiles'].dropna()}
    reference.discard(None)
    return reference


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('samples', nargs='+', help='generate.py output CSVs')
    parser.add_argument('--reference', default='datasets/molgpt_classic.csv',
                        help='CSV whose train split holds the same molecules, canonical (default: %(default)s)')
    args = parser.parse_args()

    reference = load_reference(args.reference)
    print(f'reference: {len(reference)} canonical training molecules from {args.reference}\n')

    rows = []
    for path in args.samples:
        generated = pd.read_csv(path, usecols=lambda c: c in {'smiles', 'validity', 'unique', 'novelty'})

        # generate.py writes one row per valid molecule and repeats the run-level
        # validity/uniqueness/novelty on every row, so any row carries them.
        reported = generated['novelty'].iloc[0] if 'novelty' in generated else float('nan')

        # Canonicalised again rather than trusted: cheap, and it makes the
        # comparison independent of how the sample file was written.
        unique = {canonicalize(s) for s in generated['smiles']}
        unique.discard(None)
        novel = sum(1 for s in unique if s not in reference)

        rows.append({
            'sample': os.path.basename(path),
            'n_valid': len(generated),
            'n_unique': len(unique),
            'reported_novelty': reported,
            'recomputed_novelty': round(novel / len(unique), 4) if unique else 0.0,
        })
        print(f'  {rows[-1]["sample"]:34s} reported {reported:.3f}  ->  recomputed {rows[-1]["recomputed_novelty"]:.3f}')

    print()
    print(pd.DataFrame(rows).to_string(index=False))


if __name__ == '__main__':
    main()
