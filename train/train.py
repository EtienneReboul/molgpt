import pandas as pd
import argparse
from utils import set_seed
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torch.nn import functional as F
from torch.cuda.amp import GradScaler

from model import GPT, GPTConfig
from trainer import Trainer, TrainerConfig
from dataset import SmileDataset
import math
from utils import SmilesEnumerator
import re
from smiles_tokenization import build_vocab, max_token_length
if __name__ == '__main__':

    parser = argparse.ArgumentParser()

    parser.add_argument('--run_name', type=str,
                        help="name for checkpoint and output files", required=False)
    parser.add_argument('--debug', action='store_true',
                        default=False, help='debug')
    # in moses dataset, on average, there are only 5 molecules per scaffold
    parser.add_argument('--scaffold', action='store_true',
                        default=False, help='condition on scaffold')
    parser.add_argument('--lstm', action='store_true',
                        default=False, help='use lstm for transforming scaffold')
    parser.add_argument('--data_name', type=str, default='moses2',
                        help="name of the dataset to train on", required=False)
    # parser.add_argument('--property', type=str, default = 'qed', help="which property to use for condition", required=False)
    parser.add_argument('--props', nargs="+", default=['qed'],
                        help="properties to be used for condition", required=False)
    parser.add_argument('--num_props', type=int, default = 0, help="number of properties to use for condition", required=False)
    # parser.add_argument('--prop1_unique', type=int, default = 0, help="unique values in that property", required=False)
    parser.add_argument('--n_layer', type=int, default=8,
                        help="number of layers", required=False)
    parser.add_argument('--n_head', type=int, default=8,
                        help="number of heads", required=False)
    parser.add_argument('--n_embd', type=int, default=256,
                        help="embedding dimension", required=False)
    parser.add_argument('--max_epochs', type=int, default=10,
                        help="total epochs", required=False)
    parser.add_argument('--batch_size', type=int, default=512,
                        help="batch size", required=False)
    parser.add_argument('--aug_prob', type=float, default=0.0,
                        help="probability of randomizing each training SMILES", required=False)
    parser.add_argument('--tokenization_mode', type=str, default='classic', choices=['classic', 'block'],
                        help="classic SMILES tokens or dot-separated block tokens", required=False)
    parser.add_argument('--block_vocab_path', type=str, default=None,
                        help="path to a block token list (.txt or .json) used when tokenization_mode=block", required=False)
    parser.add_argument('--learning_rate', type=int,
                        default=6e-4, help="learning rate", required=False)
    parser.add_argument('--lstm_layers', type=int, default=0,
                        help="number of layers in lstm", required=False)
    parser.add_argument('--resume', action='store_true', default=False,
                        help='resume training from existing checkpoint at ckpt_path')
    parser.add_argument('--grad_accumulation_steps', type=int, default=1,
                        help='accumulate gradients over N batches; effective batch = batch_size * N')
    parser.add_argument('--seed', type=int, default=42,
                        help="random seed; vary it to train replicates of the same condition", required=False)

    args = parser.parse_args()

    # 42 is upstream's hardcoded value, kept as the default so existing runs
    # reproduce. It seeds weight init, batch order and -- through the fork that
    # starts the dataloader workers, which inherit numpy's state -- the
    # randomisation stream behind --aug_prob. Note that PyTorch reseeds torch
    # but not numpy per worker, so the workers share one numpy stream; they draw
    # from it independently and apply the permutations to disjoint molecules, so
    # augmentation still varies per molecule, but the draws are correlated
    # across workers. That is upstream MolGPT's behaviour and is left as is, so
    # that this run differs from the published ones in --aug_prob alone.
    set_seed(args.seed)

    data = pd.read_csv('datasets/' + args.data_name + '.csv')
    data = data.dropna(axis=0).reset_index(drop=True)
    # data = data.sample(frac = 0.1).reset_index(drop=True)
    data.columns = data.columns.str.lower()

    split_col = 'split' if 'split' in data.columns else 'source'
    available_splits = data[split_col].unique()
    val_split = 'test' if 'val' not in available_splits else 'val'

    train_data = data[data[split_col] == 'train'].reset_index(drop=True)
    val_data = data[data[split_col] == val_split].reset_index(drop=True)

    smiles = train_data['smiles']
    vsmiles = val_data['smiles']

    if args.num_props > 0:
        prop = train_data[args.props].values.tolist()
        vprop = val_data[args.props].values.tolist()
    else:
        prop = [[0.0]] * len(train_data)
        vprop = [[0.0]] * len(val_data)
    num_props = args.num_props

    if 'scaffold_smiles' in data.columns:
        scaffold = train_data['scaffold_smiles']
        vscaffold = val_data['scaffold_smiles']
    else:
        scaffold = pd.Series([''] * len(train_data))
        vscaffold = pd.Series([''] * len(val_data))

    all_sequences = list(smiles.values) + list(vsmiles.values) + list(scaffold.values) + list(vscaffold.values)
    if args.tokenization_mode == 'block':
        whole_string = build_vocab(all_sequences, tokenization_mode='block', vocab_path=args.block_vocab_path)
        max_len = max_token_length(list(smiles.values) + list(vsmiles.values), tokenization_mode='block')
        scaffold_max_len = max(max_token_length(list(scaffold.values) + list(vscaffold.values), tokenization_mode='block'), 1)
    else:
        pattern = "(\[[^\]]+]|<|Br?|Cl?|N|O|S|P|F|I|b|c|n|o|s|p|\(|\)|\.|=|#|-|\+|\\\\|\/|:|~|@|\?|>|\*|\$|\%[0-9]{2}|[0-9])"
        regex = re.compile(pattern)

        lens = [len(regex.findall(i.strip()))
                for i in (list(smiles.values) + list(vsmiles.values))]
        max_len = max(lens)
        print('Max len: ', max_len)

        lens = [len(regex.findall(i.strip()))
                for i in (list(scaffold.values) + list(vscaffold.values))]
        scaffold_max_len = max(lens) if lens else 1
        print('Scaffold max len: ', scaffold_max_len)

        whole_string =['#', '%10', '%11', '%12', '(', ')', '-', '1', '2', '3', '4', '5', '6', '7', '8', '9', '<', '=', 'B', 'Br', 'C', 'Cl', 'F', 'I', 'N', 'O', 'P', 'S', '[B-]', '[BH-]', '[BH2-]', '[BH3-]', '[B]', '[C+]', '[C-]', '[CH+]', '[CH-]', '[CH2+]', '[CH2]', '[CH]', '[F+]', '[H]', '[I+]', '[IH2]', '[IH]', '[N+]', '[N-]', '[NH+]', '[NH-]', '[NH2+]', '[NH3+]', '[N]', '[O+]', '[O-]', '[OH+]', '[O]', '[P+]', '[PH+]', '[PH2+]', '[PH]', '[S+]', '[S-]', '[SH+]', '[SH]', '[Se+]', '[SeH+]', '[SeH]', '[Se]', '[Si-]', '[SiH-]', '[SiH2]', '[SiH]', '[Si]', '[b-]', '[bH-]', '[c+]', '[c-]', '[cH+]', '[cH-]', '[n+]', '[n-]', '[nH+]', '[nH]', '[o+]', '[s+]', '[sH+]', '[se+]', '[se]', 'b', 'c', 'n', 'o', 'p', 's']

    if args.tokenization_mode == 'block':
        print('Max len: ', max_len)
        print('Scaffold max len: ', scaffold_max_len)

    # Upstream pre-padded every SMILES with '<' here, before handing it to
    # SmileDataset. That is redundant now -- tokenize_and_pad() in the dataset
    # pads and truncates to the same length, so tokenising a pre-padded string
    # and tokenising the raw one give identical token sequences -- and it made
    # --aug_prob unusable: randomize_smiles() received a string with the padding
    # already appended, which RDKit cannot parse, so any aug_prob > 0 died on
    # the first augmented molecule. SmileDataset indexes positionally, so the
    # columns are materialised as lists.
    smiles = list(smiles)
    vsmiles = list(vsmiles)
    scaffold = list(scaffold)
    vscaffold = list(vscaffold)

    train_dataset = SmileDataset(args, smiles, whole_string, max_len, prop=prop, aug_prob=args.aug_prob, scaffold=scaffold, scaffold_maxlen= scaffold_max_len)
    valid_dataset = SmileDataset(args, vsmiles, whole_string, max_len, prop=vprop, aug_prob=0, scaffold=vscaffold, scaffold_maxlen= scaffold_max_len)

    mconf = GPTConfig(train_dataset.vocab_size, train_dataset.max_len, num_props=num_props,  # args.num_props,
                        n_layer=args.n_layer, n_head=args.n_head, n_embd=args.n_embd, scaffold=args.scaffold, scaffold_maxlen=scaffold_max_len,
                        lstm=args.lstm, lstm_layers=args.lstm_layers)
    model = GPT(mconf)

    tconf = TrainerConfig(max_epochs=args.max_epochs, batch_size=args.batch_size, learning_rate=args.learning_rate,
                            lr_decay=True, warmup_tokens=0.1*len(train_data)*max_len, final_tokens=args.max_epochs*len(train_data)*max_len,
                            num_workers=10, ckpt_path=f'checkpoints/{args.run_name}.pt', block_size=train_dataset.max_len, generate=False,
                            resume=args.resume, grad_accumulation_steps=args.grad_accumulation_steps)
    trainer = Trainer(model, train_dataset, valid_dataset,
                        tconf, train_dataset.stoi, train_dataset.itos)
    df = trainer.train()

    if df is not None:
        df.to_csv(f'{args.run_name}.csv', index=False)
