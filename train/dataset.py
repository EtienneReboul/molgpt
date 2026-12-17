import logging
import torch
from torch.utils.data import Dataset
from utils import SmilesEnumerator
import numpy as np
import math
from smiles_tokenization import tokenize_and_pad, tokenize_smiles

logger = logging.getLogger(__name__)


class SmileDataset(Dataset):

    def __init__(self, args, data, content, block_size, aug_prob = 0.0, prop = None, scaffold = None, scaffold_maxlen = None):
        chars = sorted(list(set(content)))
        data_size, vocab_size = len(data), len(chars)
        print('data has %d smiles, %d unique characters.' % (data_size, vocab_size))
    
        self.stoi = { ch:i for i,ch in enumerate(chars) }
        self.itos = { i:ch for i,ch in enumerate(chars) }
        self.max_len = block_size
        self.vocab_size = vocab_size
        self.data = data
        self.prop = prop
        self.sca = scaffold
        self.scaf_max_len = scaffold_maxlen
        self.debug = args.debug
        self.tfm = SmilesEnumerator()
        self.aug_prob = aug_prob
        self.tokenization_mode = getattr(args, 'tokenization_mode', 'classic')
        # Reasons for which a randomisation has already been rejected, so each
        # one is logged once per worker process instead of once per molecule.
        self._aug_rejected = set()

    def randomize(self, smiles):
        """A randomised SMILES for the same molecule, or `smiles` unchanged.

        SmilesEnumerator.randomize_smiles() raises on anything RDKit cannot
        parse and knows nothing about this model's fixed geometry, so three
        outcomes are rejected in favour of the original string:

          * RDKit cannot parse the input, or re-writing it fails;
          * the randomised form needs more tokens than block_size, which
            tokenize_and_pad() would silently truncate into a training target
            that is no longer a molecule;
          * it contains a token outside the vocabulary, which would raise a
            KeyError below and kill the run mid-epoch.

        On MOSES none of the three fires (20k training molecules sampled: worst
        case 54 tokens against a block_size of 54, no out-of-vocabulary tokens),
        so these are guard rails rather than a silent rewrite of the experiment.
        The first rejection per reason per worker is logged, so a run where they
        do fire says so in its log instead of failing quietly.
        """
        try:
            randomized = self.tfm.randomize_smiles(smiles)
        except Exception:
            randomized, reason = None, 'rdkit could not randomise it'
        else:
            tokens = tokenize_smiles(randomized, self.tokenization_mode)
            if len(tokens) > self.max_len:
                randomized, reason = None, f'needs {len(tokens)} tokens > block_size {self.max_len}'
            elif not set(tokens) <= self.stoi.keys():
                oov = sorted(set(tokens) - self.stoi.keys())
                randomized, reason = None, f'out-of-vocabulary token(s) {oov}'

        if randomized is None:
            if reason not in self._aug_rejected:
                self._aug_rejected.add(reason)
                logger.warning(
                    'randomisation rejected, keeping the original SMILES (%s); '
                    'first occurrence of this reason in this worker, e.g. %r',
                    reason, smiles,
                )
            return smiles
        return randomized

    def __len__(self):
        if self.debug:
            return math.ceil(len(self.data) / (self.max_len + 1))
        else:
            return len(self.data)

    def __getitem__(self, idx):
        smiles, prop, scaffold = self.data[idx], self.prop[idx], self.sca[idx]    # self.prop.iloc[idx, :].values  --> if multiple properties
        smiles = smiles.strip()
        scaffold = scaffold.strip()

        if self.aug_prob > 0 and np.random.uniform() < self.aug_prob:
            smiles = self.randomize(smiles)

        smiles = tokenize_and_pad(smiles, self.max_len, self.tokenization_mode)
        scaffold = tokenize_and_pad(scaffold, self.scaf_max_len, self.tokenization_mode)

        dix =  [self.stoi[s] for s in smiles]
        sca_dix = [self.stoi[s] for s in scaffold]

        sca_tensor = torch.tensor(sca_dix, dtype=torch.long)
        x = torch.tensor(dix[:-1], dtype=torch.long)
        y = torch.tensor(dix[1:], dtype=torch.long)
        # prop = torch.tensor([prop], dtype=torch.long)
        prop = torch.tensor([prop], dtype = torch.float)
        return x, y, prop, sca_tensor
