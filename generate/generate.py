from utils import check_novelty, sample, canonic_smiles, get_mol
from dataset import SmileDataset
from rdkit.Chem import QED
from rdkit.Chem import Crippen
from rdkit.Chem.Descriptors import ExactMolWt
from rdkit import Chem
import math
import json
from tqdm import tqdm
import argparse
from model import GPT, GPTConfig
import pandas as pd
import torch
import numpy as np
import re
from rdkit.Chem import RDConfig

import os
import sys
sys.path.append(os.path.join(RDConfig.RDContribDir, 'SA_Score'))

import sascorer

from rdkit.Chem.rdMolDescriptors import CalcTPSA
from smiles_tokenization import build_vocab, max_token_length, tokenize_smiles, tokenize_and_pad


def encode_context(sequence, stoi, tokenization_mode):
        tokens = tokenize_smiles(sequence, tokenization_mode)
        return torch.tensor([stoi[token] for token in tokens], dtype=torch.long)


def encode_padded(sequence, stoi, max_len, tokenization_mode):
        tokens = tokenize_and_pad(sequence, max_len, tokenization_mode)
        return torch.tensor([stoi[token] for token in tokens], dtype=torch.long)


def build_novelty_reference(train_smiles, tokenization_mode, reference_csv=None):
        """The set of training molecules a generated molecule is novel against.

        Novelty is a string comparison, and the generated SMILES have been put
        through Chem.MolToSmiles, so the reference has to be canonical too.
        Taking the training column as it stands -- which is what this script used
        to do -- is only correct when that column is already canonical. For a
        dataset written in any other notation nothing ever matches and novelty
        comes out as exactly 1.000, which is how this was found.

        Canonicalising the training column recovers the molecule whenever the
        notation still describes one, non-canonical atom ordering and explicit
        bonds included. It does NOT for block tokenisation, where the training
        string is the molecule cut into fragments: canonicalising
        'frag1.frag2' gives a disconnected structure, not the parent. Those
        datasets need --novelty_reference pointing at a CSV that holds the same
        molecules whole, i.e. the canonical dataset the blocks were built from.
        """
        if reference_csv is not None:
                reference = pd.read_csv(reference_csv)
                reference.columns = reference.columns.str.lower()
                split_column = 'split' if 'split' in reference.columns else 'source'
                if split_column in reference.columns:
                        reference = reference[reference[split_column] == 'train']
                train_smiles = reference['smiles'].dropna()
                print(f'Novelty reference: {len(train_smiles)} training SMILES from {reference_csv}')
        elif tokenization_mode == 'block':
                raise SystemExit(
                        'Refusing to measure novelty against a block-tokenised training set: a '
                        'fragmented string does not canonicalise back to the parent molecule, so '
                        'every generated molecule would count as novel. Pass --novelty_reference '
                        'with the canonical dataset these blocks were built from.'
                )

        canonical = {canonic_smiles(s) for s in train_smiles}
        canonical.discard(None)
        print(f'Novelty reference: {len(canonical)} canonical training molecules')
        return canonical


# python generate.py --model_weight guacamol_nocond_new.pt --data_name guacamol2 --csv_name guacamol_temp1_nocond_30k --gen_size 1000 --vocab_size 94 --block_size 100

# python generate.py --model_weight moses_scaf_wholeseq_qed.pt --props qed --scaffold --data_name moses2 --csv_name debug --gen_size 1000 --batch_size 384

if __name__ == '__main__':
        parser = argparse.ArgumentParser()
        parser.add_argument('--model_weight', type=str, help="path of model weights", required=True)
        parser.add_argument('--scaffold', action='store_true', default=False, help='condition on scaffold')
        parser.add_argument('--lstm', action='store_true', default=False, help='use lstm for transforming scaffold')
        parser.add_argument('--csv_name', type=str, help="name to save the generated mols in csv format", required=True)
        parser.add_argument('--data_name', type=str, default = 'moses2', help="name of the dataset to train on", required=False)
        parser.add_argument('--batch_size', type=int, default = 512, help="batch size", required=False)
        parser.add_argument('--gen_size', type=int, default = 10000, help="number of times to generate from a batch", required=False)
        parser.add_argument('--vocab_size', type=int, default = 26, help="number of layers", required=False)  # previously 28 .... 26 for moses. 94 for guacamol
        parser.add_argument('--block_size', type=int, default = 54, help="number of layers", required=False)   # previously 57... 54 for moses. 100 for guacamol.
        # parser.add_argument('--num_props', type=int, default = 0, help="number of properties to use for condition", required=False)
        parser.add_argument('--props', nargs="+", default = [], help="properties to be used for condition", required=False)
        parser.add_argument('--n_layer', type=int, default = 8, help="number of layers", required=False)
        parser.add_argument('--n_head', type=int, default = 8, help="number of heads", required=False)
        parser.add_argument('--n_embd', type=int, default = 256, help="embedding dimension", required=False)
        parser.add_argument('--lstm_layers', type=int, default = 2, help="number of layers in lstm", required=False)
        parser.add_argument('--tokenization_mode', type=str, default='classic', choices=['classic', 'block'], help='tokenization mode for inputs and scaffold strings', required=False)
        parser.add_argument('--block_vocab_path', type=str, default=None, help='path to a block token list (.txt or .json) used when tokenization_mode=block', required=False)
        parser.add_argument('--start_context', type=str, default='C', help='initial context token or dot-separated block string for generation', required=False)
        parser.add_argument('--novelty_reference', type=str, default=None, help='CSV whose train split holds the same molecules in a notation that canonicalises back to them; required for --tokenization_mode block', required=False)

        args = parser.parse_args()

        if torch.cuda.is_available():
            device = torch.device('cuda')
        elif hasattr(torch.backends, 'mps') and torch.backends.mps.is_available():
            device = torch.device('mps')
        else:
            device = torch.device('cpu')


        data = pd.read_csv(args.data_name + '.csv')
        data = data.dropna(axis=0).reset_index(drop=True)
        data.columns = data.columns.str.lower()

        split_col = 'split' if 'split' in data.columns else 'source'
        scaf_col = 'scaffold_smiles' if 'scaffold_smiles' in data.columns else ('scaffold' if 'scaffold' in data.columns else None)

        if 'moses' in args.data_name:
            smiles = data[data['split']!='test_scaffolds']['smiles']   # needed for moses
            scaf = data[data['split']!='test_scaffolds'][scaf_col] if scaf_col else pd.Series([], dtype=str)
        else:
            smiles = data[data[split_col]!='test']['smiles']
            scaf = data[data[split_col]!='test'][scaf_col] if scaf_col else pd.Series([], dtype=str)

        # Built once, before the model is loaded, so a bad --novelty_reference
        # fails in seconds rather than after hours of sampling.
        novelty_reference = build_novelty_reference(
            data[data[split_col]=='train']['smiles'],
            args.tokenization_mode,
            args.novelty_reference,
        )

        # scaffold = data[data['split']!='test_scaffolds']['scaffold_smiles']
        # lens = [len(i.strip()) for i in scaffold.values]
        # scaffold_max_len = max(lens)

        # scaffold = data[data['split']=='test_scaffolds']['scaffold_smiles'].values
        # scaffold = sorted(list(scaffold))
        # condition = [scaffold[0], scaffold[len(scaffold)//2], scaffold[-1]]
        # condition = np.random.choice(scaffold, size = 3, replace = False)

        # condition = ['c1cnc2[nH]ccc2c1']
        # condition = ['O=C(CCc1cn[nH]c1)NCCC1CC2CCC1C2', 'O=C(CCC(=O)NCC1CCCO1)NCc1ccccc1', 'O=S(=O)(Cc1ccon1)NCc1cccs1']  # sim 0.9, 0.8, ~0.7


        pattern =  "(\[[^\]]+]|<|Br?|Cl?|N|O|S|P|F|I|b|c|n|o|s|p|\(|\)|\.|=|#|-|\+|\\\\|\/|:|~|@|\?|>|\*|\$|\%[0-9]{2}|[0-9])"
        regex = re.compile(pattern)
        #lens = [len(regex.findall(i)) for i in smiles]
        #max_len = max(lens)
        #smiles = [ i + str('<')*(max_len - len(regex.findall(i))) for i in smiles]

        #lens = [len(regex.findall(i)) for i in scaf]
        #scaffold_max_len = max(lens)
        
        #scaf = [ i + str('<')*(scaffold_max_len - len(regex.findall(i))) for i in scaf]
        if args.tokenization_mode == 'block':
                vocab_sequences = list(smiles.values) + list(scaf.values)
                vocab_tokens = build_vocab(vocab_sequences, tokenization_mode='block', vocab_path=args.block_vocab_path)
                max_len = max_token_length(list(smiles.values), tokenization_mode='block')
                scaf_list = [s for s in scaf.values if s]
                scaffold_max_len = max(max_token_length(scaf_list, tokenization_mode='block'), 1) if scaf_list else 1
        else:
                if ('moses' in args.data_name) and args.scaffold:
                        scaffold_max_len = 48
                elif ('guacamol' in args.data_name) and args.scaffold:
                        scaffold_max_len = 98
                else:
                        lens = [len(regex.findall(i.strip())) for i in scaf.values] if len(scaf) > 0 else []
                        scaffold_max_len = max(lens) if lens else 0

        #content = ' '.join(smiles + scaf)
        #chars = sorted(list(set(regex.findall(content))))

        #stoi = { ch:i for i,ch in enumerate(chars) }

        #with open(f'{args.data_name}_stoi.json', 'w') as f:
        #         json.dump(stoi, f)

        if args.tokenization_mode == 'block':
                stoi = { token: idx for idx, token in enumerate(vocab_tokens) }
        else:
                classic_vocab = sorted(list(set(['#', '%10', '%11', '%12', '(', ')', '-', '1', '2', '3', '4', '5', '6', '7', '8', '9', '<', '=', 'B', 'Br', 'C', 'Cl', 'F', 'I', 'N', 'O', 'P', 'S', '[B-]', '[BH-]', '[BH2-]', '[BH3-]', '[B]', '[C+]', '[C-]', '[CH+]', '[CH-]', '[CH2+]', '[CH2]', '[CH]', '[F+]', '[H]', '[I+]', '[IH2]', '[IH]', '[N+]', '[N-]', '[NH+]', '[NH-]', '[NH2+]', '[NH3+]', '[N]', '[O+]', '[O-]', '[OH+]', '[O]', '[P+]', '[PH+]', '[PH2+]', '[PH]', '[S+]', '[S-]', '[SH+]', '[SH]', '[Se+]', '[SeH+]', '[SeH]', '[Se]', '[Si-]', '[SiH-]', '[SiH2]', '[SiH]', '[Si]', '[b-]', '[bH-]', '[c+]', '[c-]', '[cH+]', '[cH-]', '[n+]', '[n-]', '[nH+]', '[nH]', '[o+]', '[s+]', '[sH+]', '[se+]', '[se]', 'b', 'c', 'n', 'o', 'p', 's'])))
                stoi = { ch:i for i,ch in enumerate(classic_vocab) }

        #itos = { i:ch for i,ch in enumerate(chars) }
        itos = { i:ch for ch,i in stoi.items() }

        print(itos)
        print(len(itos))
        #condition = ['O=C(Cc1ccccc1)NCc1ccccc1', 'c1cnc2[nH]ccc2c1', 'c1ccc(-c2ccnnc2)cc1', 'c1ccc(-n2cnc3ccccc32)cc1', 'O=C(c1cc[nH]c1)N1CCN(c2ccccc2)CC1']
        # condition = ['c1ccc(-n2cnc3ccccc32)cc1', 'O=C(c1cc[nH]c1)N1CCN(c2ccccc2)CC1']   # 'O=C(CNC(=O)NCCN1CCOCC1)Nc1ccccc1'
        #condition = [ i + str('<')*(scaffold_max_len - len(regex.findall(i))) for i in condition]
        #print(condition)

        context = args.start_context
        if context not in stoi and args.tokenization_mode == 'block':
                fallback_tokens = [token for token in itos.values() if token not in {'.', '<'}]
                if not fallback_tokens:
                        raise ValueError('No valid start token available in block vocabulary')
                context = fallback_tokens[0]

        if context not in stoi:
                raise ValueError(f'Start context token {context!r} is not in the vocabulary')

        checkpoint = torch.load(args.model_weight, map_location=device, weights_only=False)
        state_dict = checkpoint['model_state_dict'] if 'model_state_dict' in checkpoint else checkpoint

        num_props = len(args.props)

        # Infer correct block_size and scaffold_maxlen from the checkpoint mask.
        # train.py only reads 'scaffold_smiles' column; datasets with a 'scaffold' column
        # get empty-string scaffolds → scaffold_max_len=0 at train time. generate.py
        # may compute a different scaffold_max_len from the data, causing a mask mismatch.
        if 'blocks.0.attn.mask' in state_dict:
            ckpt_mask_size = state_dict['blocks.0.attn.mask'].shape[-1]
            ckpt_num       = ckpt_mask_size - args.block_size          # = num_props_bit + scaffold_maxlen at train time
            cur_num        = int(bool(num_props)) + scaffold_max_len
            if ckpt_num != cur_num:
                scaffold_max_len = ckpt_num - int(bool(num_props))
                print(f'[warn] scaffold_max_len adjusted to {scaffold_max_len} to match checkpoint mask size {ckpt_mask_size}')

        mconf = GPTConfig(args.vocab_size, args.block_size, num_props = num_props,
                       n_layer=args.n_layer, n_head=args.n_head, n_embd=args.n_embd, scaffold = args.scaffold, scaffold_maxlen = scaffold_max_len,
                       lstm = args.lstm, lstm_layers = args.lstm_layers)
        model = GPT(mconf)
        model.load_state_dict(state_dict)
        model.to(device)
        print('Model loaded')

        gen_iter = math.ceil(args.gen_size / args.batch_size)
        # gen_iter = 2

        if 'guacamol' in args.data_name:
            prop2value = {'qed': [0.3, 0.5, 0.7], 'sas': [2.0, 3.0, 4.0], 'logp': [2.0, 4.0, 6.0], 'tpsa': [40.0, 80.0, 120.0],
                        'tpsa_logp': [[40.0, 2.0], [80.0, 2.0], [120.0, 2.0], [40.0, 4.0], [80.0, 4.0], [120.0, 4.0], [40.0, 6.0], [80.0, 6.0], [120.0, 6.0]],
                        'sas_logp': [[2.0, 2.0], [2.0, 4.0], [2.0, 6.0], [3.0, 2.0], [3.0, 4.0], [3.0, 6.0], [4.0, 2.0], [4.0, 4.0], [4.0, 6.0]],
                        'tpsa_sas': [[40.0, 2.0], [80.0, 2.0], [120.0, 2.0], [40.0, 3.0], [80.0, 3.0], [120.0, 3.0], [40.0, 4.0], [80.0, 4.0], [120.0, 4.0]],
                        'tpsa_logp_sas': [[40.0, 2.0, 2.0], [40.0, 2.0, 4.0], [40.0, 6.0, 4.0], [40.0, 6.0, 2.0], [80.0, 6.0, 4.0], [80.0, 2.0, 4.0], [80.0, 2.0, 2.0], [80.0, 6.0, 2.0]]}
        else:
            prop2value = {'qed': [0.6, 0.725, 0.85], 'sas': [2.0, 2.75, 3.5], 'logp': [1.0, 2.0, 3.0], 'tpsa': [30.0, 60.0, 90.0],
                        'tpsa_logp': [[40.0, 2.0], [80.0, 2.0], [40.0, 4.0], [80.0, 4.0]],
                        'sas_logp': [[2.0, 1.0], [2.0, 3.0], [3.5, 1.0], [3.5, 3.0]],
                        'tpsa_sas': [[40.0, 2.0], [80.0, 2.0], [40.0, 3.5], [80.0, 3.5]],
                        'tpsa_logp_sas': [[40.0, 1.0, 2.0], [40.0, 1.0, 3.5], [40.0, 3.0, 2.0], [40.0, 3.0, 3.5], [80.0, 1.0, 2.0], [80.0, 1.0, 3.5], [80.0, 3.0, 2.0], [80.0, 3.0, 3.5]]}
            
        
        prop_condition = None
        if len(args.props) > 0:
            prop_condition = prop2value['_'.join(args.props)]
        
        scaf_condition = None

        if args.scaffold:
                scaf_condition = ['O=C(Cc1ccccc1)NCc1ccccc1', 'c1cnc2[nH]ccc2c1', 'c1ccc(-c2ccnnc2)cc1', 'c1ccc(-n2cnc3ccccc32)cc1', 'O=C(c1cc[nH]c1)N1CCN(c2ccccc2)CC1']
                if args.tokenization_mode == 'classic':
                        scaf_condition = [i + str('<')*(scaffold_max_len - len(regex.findall(i))) for i in scaf_condition]

        all_dfs = []
        all_metrics = []
        # for c in [0.3, 0.5, 0.7, 0.9]:
        # for c in [[2.0, 2.0], [2.0, 4.0], [2.0, 6.0], [3.0, 2.0], [3.0, 4.0], [3.0, 6.0], [4.0, 2.0], [4.0, 4.0], [4.0, 6.0]]:
        # for c in [[0.2, 2.0], [0.2, 3.0], [0.2, 4.0], [0.5, 2.0], [0.5, 3.0], [0.5, 4.0], [0.8, 2.0], [0.8, 3.0], [0.8, 4.0]]:
        # for c in [[0.3, 2.0, 2.0], [0.3, 2.0, 6.0], [0.3, 4.0, 6.0], [0.3, 4.0, 2.0], [0.8, 4.0, 6.0], [0.8, 2.0, 6.0], [0.8, 2.0, 2.0], [0.8, 4.0, 2.0]]:
        # for c in [[40.0, 2.0, 2.0], [40.0, 2.0, 4.0], [40.0, 6.0, 4.0], [40.0, 6.0, 2.0], [80.0, 6.0, 4.0], [80.0, 2.0, 4.0], [80.0, 2.0, 2.0], [80.0, 6.0, 2.0]]:
        # for c in [[40.0, 2.0], [80.0, 2.0], [120.0, 2.0], [40.0, 4.0], [80.0, 4.0], [120.0, 4.0], [40.0, 6.0], [80.0, 6.0], [120.0, 6.0]]:
        # for idx, temp in enumerate(np.arange(1.6, 1.7, 0.2)):
        # for j in condition:
                # for c in [[40.0, 2.0], [80.0, 2.0], [40.0, 4.0], [80.0, 4.0]]:  # tpsa + logp
                # for c in [1.0, 2.0, 3.0]:
                # for c in [0.6, 0.725, 0.85]:

        # for c in :
                # for c in [2.0, 2.75, 3.5]:
                # for c in [30.0, 60.0, 90.0]:
                # for c in [[40.0, 1.0, 2.0], [40.0, 1.0, 3.5], [40.0, 3.0, 2.0], [40.0, 3.0, 3.5], [80.0, 3.0, 3.5], [80.0, 1.0, 3.5], [80.0, 1.0, 2.0], [80.0, 3.0, 2.0]]:
                # for c in [[2.0, 1.0], [3.5, 1.0], [2.0, 3.0], [3.5, 3.0]]:   # sas + logp
                # for c in [[40.0, 2.0], [40.0, 3.5], [80.0, 2.0], [80.0, 3.5]]:   # tpsa + sas
                        # for c in [[2.0, 40.0, 2.0], [2.0, 40.0, 4.0], [6.0, 40.0, 4.0], [6.0, 40.0, 2.0], [6.0, 80.0, 4.0], [2.0, 80.0, 4.0], [2.0, 80.0, 2.0], [6.0, 80.0, 2.0]]:
                        # for c in [40.0, 80.0, 120.0]:
        
        count = 0
        if prop_condition is None and scaf_condition is None:
            molecules = []
            count += 1
            for i in tqdm(range(gen_iter)):
                    x = encode_context(context, stoi, args.tokenization_mode)[None,...].repeat(args.batch_size, 1).to(device)
                    p = None
                    # p = torch.tensor([[c]]).repeat(args.batch_size, 1).to('cuda')   # for single condition
                    # p = torch.tensor([c]).repeat(args.batch_size, 1).unsqueeze(1).to('cuda')    # for multiple conditions
                    #sca = torch.tensor([stoi[s] for s in regex.findall(j)], dtype=torch.long)[None,...].repeat(args.batch_size, 1).to('cuda')
                    sca = None
                    y = sample(model, x, args.block_size, temperature=1, sample=True, top_k=None, prop = p, scaffold = sca)   # 0.7 for guacamol
                    for gen_mol in y:
                            completion = ''.join([itos[int(i)] for i in gen_mol])
                            completion = completion.replace('<', '')
                            if args.tokenization_mode == 'block':
                                completion = completion.replace('.', '')
                            # gen_smiles.append(completion)
                            mol = get_mol(completion)
                            if mol:
                                    molecules.append(mol)

            "Valid molecules % = {}".format(len(molecules))

            mol_dict = []

            for i in molecules:
                    mol_dict.append({'molecule' : i, 'smiles': Chem.MolToSmiles(i)})

            # for i in gen_smiles:
            #       mol_dict.append({'temperature' : temp, 'smiles': i})


            results = pd.DataFrame(mol_dict)

            # metrics = moses.get_all_metrics(gen_smiles)
            # metrics['temperature'] = temp

            # with open(f'gen_csv/moses_metrics_7_top10.json', 'w') as file:
            #       json.dump(metrics, file)

            canon_smiles = [canonic_smiles(s) for s in results['smiles']]
            unique_smiles = list(set(canon_smiles))
            novel_ratio = check_novelty(unique_smiles, novelty_reference)


            print('Valid ratio: ', np.round(len(results)/(args.batch_size*gen_iter), 3))
            print('Unique ratio: ', np.round(len(unique_smiles)/len(results), 3))
            print('Novelty ratio: ', np.round(novel_ratio/100, 3))

            
            results['qed'] = results['molecule'].apply(lambda x: QED.qed(x) )
            results['sas'] = results['molecule'].apply(lambda x: sascorer.calculateScore(x))
            results['logp'] = results['molecule'].apply(lambda x: Crippen.MolLogP(x) )
            results['tpsa'] = results['molecule'].apply(lambda x: CalcTPSA(x) )
            # results['temperature'] = temp
            results['validity'] = len(results)/(args.batch_size*gen_iter)
            results['unique'] = len(unique_smiles)/len(results)
            results['novelty'] = novel_ratio/100
            all_dfs.append(results)

        
        elif (prop_condition is not None) and (scaf_condition is None):
            count = 0
            for c in prop_condition:
                molecules = []
                count += 1
                for i in tqdm(range(gen_iter)):
                        x = encode_context(context, stoi, args.tokenization_mode)[None,...].repeat(args.batch_size, 1).to(device)
                        p = None
                        if len(args.props) == 1:
                                p = torch.tensor([[c]]).repeat(args.batch_size, 1).to(device)   # for single condition
                        else:
                                p = torch.tensor([c]).repeat(args.batch_size, 1).unsqueeze(1).to(device)    # for multiple conditions
                        sca = None
                        y = sample(model, x, args.block_size, temperature=1, sample=True, top_k=None, prop = p, scaffold = sca)   # 0.7 for guacamol
                        for gen_mol in y:
                                completion = ''.join([itos[int(i)] for i in gen_mol])
                                completion = completion.replace('<', '')
                                if args.tokenization_mode == 'block':
                                        completion = completion.replace('.', '')
                                # gen_smiles.append(completion)
                                mol = get_mol(completion)
                                if mol:
                                        molecules.append(mol)

                "Valid molecules % = {}".format(len(molecules))

                mol_dict = []

                for i in molecules:
                        mol_dict.append({'molecule' : i, 'smiles': Chem.MolToSmiles(i)})

                # for i in gen_smiles:
                #       mol_dict.append({'temperature' : temp, 'smiles': i})


                results = pd.DataFrame(mol_dict)

                # metrics = moses.get_all_metrics(gen_smiles)
                # metrics['temperature'] = temp

                # with open(f'gen_csv/moses_metrics_7_top10.json', 'w') as file:
                #       json.dump(metrics, file)

                canon_smiles = [canonic_smiles(s) for s in results['smiles']]
                unique_smiles = list(set(canon_smiles))
                novel_ratio = check_novelty(unique_smiles, novelty_reference)


                print(f'Condition: {c}')
                print('Valid ratio: ', np.round(len(results)/(args.batch_size*gen_iter), 3))
                print('Unique ratio: ', np.round(len(unique_smiles)/len(results), 3))
                print('Novelty ratio: ', np.round(novel_ratio/100, 3))

                
                if len(args.props) == 1:
                        results['condition'] = c
                elif len(args.props) == 2:
                        results['condition'] = str((c[0], c[1]))
                else:
                        results['condition'] = str((c[0], c[1], c[2]))
                        
                results['qed'] = results['molecule'].apply(lambda x: QED.qed(x) )
                results['sas'] = results['molecule'].apply(lambda x: sascorer.calculateScore(x))
                results['logp'] = results['molecule'].apply(lambda x: Crippen.MolLogP(x) )
                results['tpsa'] = results['molecule'].apply(lambda x: CalcTPSA(x) )
                # results['temperature'] = temp
                results['validity'] = len(results)/(args.batch_size*gen_iter)
                results['unique'] = len(unique_smiles)/len(results)
                results['novelty'] = novel_ratio/100
                all_dfs.append(results)


        elif prop_condition is None and scaf_condition is not None:
            count = 0
            for j in scaf_condition:
                molecules = []
                count += 1
                for i in tqdm(range(gen_iter)):
                    x = encode_context(context, stoi, args.tokenization_mode)[None,...].repeat(args.batch_size, 1).to(device)
                    p = None
                    sca = encode_padded(j, stoi, scaffold_max_len, args.tokenization_mode)[None,...].repeat(args.batch_size, 1).to(device)
                    y = sample(model, x, args.block_size, temperature=1, sample=True, top_k=None, prop = p, scaffold = sca)   # 0.7 for guacamol
                    for gen_mol in y:
                            completion = ''.join([itos[int(i)] for i in gen_mol])
                            completion = completion.replace('<', '')
                            if args.tokenization_mode == 'block':
                                completion = completion.replace('.', '')
                            # gen_smiles.append(completion)
                            mol = get_mol(completion)
                            if mol:
                                    molecules.append(mol)                                


                "Valid molecules % = {}".format(len(molecules))

                mol_dict = []

                for i in molecules:
                        mol_dict.append({'molecule' : i, 'smiles': Chem.MolToSmiles(i)})

                # for i in gen_smiles:
                #       mol_dict.append({'temperature' : temp, 'smiles': i})


                results = pd.DataFrame(mol_dict)

                # metrics = moses.get_all_metrics(gen_smiles)
                # metrics['temperature'] = temp

                # with open(f'gen_csv/moses_metrics_7_top10.json', 'w') as file:
                #       json.dump(metrics, file)

                canon_smiles = [canonic_smiles(s) for s in results['smiles']]
                unique_smiles = list(set(canon_smiles))
                novel_ratio = check_novelty(unique_smiles, novelty_reference)


                print(f'Scaffold: {j}')
                print('Valid ratio: ', np.round(len(results)/(args.batch_size*gen_iter), 3))
                print('Unique ratio: ', np.round(len(unique_smiles)/len(results), 3))
                print('Novelty ratio: ', np.round(novel_ratio/100, 3))

                
                        
                results['scaffold_cond'] = j
                results['qed'] = results['molecule'].apply(lambda x: QED.qed(x) )
                results['sas'] = results['molecule'].apply(lambda x: sascorer.calculateScore(x))
                results['logp'] = results['molecule'].apply(lambda x: Crippen.MolLogP(x) )
                results['tpsa'] = results['molecule'].apply(lambda x: CalcTPSA(x) )
                # results['temperature'] = temp
                results['validity'] = len(results)/(args.batch_size*gen_iter)
                results['unique'] = len(unique_smiles)/len(results)
                results['novelty'] = novel_ratio/100
                all_dfs.append(results)


        elif prop_condition is not None and scaf_condition is not None:
            count = 0
            for j in scaf_condition:
                for c in prop_condition:
                    molecules = []
                    count += 1
                    for i in tqdm(range(gen_iter)):
                        x = encode_context(context, stoi, args.tokenization_mode)[None,...].repeat(args.batch_size, 1).to(device)
                        p = None
                        if len(args.props) == 1:
                                p = torch.tensor([[c]]).repeat(args.batch_size, 1).to(device)   # for single condition
                        else:
                                p = torch.tensor([c]).repeat(args.batch_size, 1).unsqueeze(1).to(device)    # for multiple conditions
                        sca = encode_padded(j, stoi, scaffold_max_len, args.tokenization_mode)[None,...].repeat(args.batch_size, 1).to(device)
                        y = sample(model, x, args.block_size, temperature=1, sample=True, top_k=None, prop = p, scaffold = sca)   # 0.7 for guacamol
                        for gen_mol in y:
                                completion = ''.join([itos[int(i)] for i in gen_mol])
                                completion = completion.replace('<', '')
                                if args.tokenization_mode == 'block':
                                        completion = completion.replace('.', '')
                                # gen_smiles.append(completion)
                                mol = get_mol(completion)
                                if mol:
                                        molecules.append(mol)


                    "Valid molecules % = {}".format(len(molecules))

                    mol_dict = []

                    for i in molecules:
                            mol_dict.append({'molecule' : i, 'smiles': Chem.MolToSmiles(i)})

                    # for i in gen_smiles:
                    #       mol_dict.append({'temperature' : temp, 'smiles': i})


                    results = pd.DataFrame(mol_dict)

                    # metrics = moses.get_all_metrics(gen_smiles)
                    # metrics['temperature'] = temp

                    # with open(f'gen_csv/moses_metrics_7_top10.json', 'w') as file:
                    #       json.dump(metrics, file)

                    canon_smiles = [canonic_smiles(s) for s in results['smiles']]
                    unique_smiles = list(set(canon_smiles))
                    novel_ratio = check_novelty(unique_smiles, novelty_reference)


                    print(f'Condition: {c}')
                    print(f'Scaffold: {j}')
                    print('Valid ratio: ', np.round(len(results)/(args.batch_size*gen_iter), 3))
                    print('Unique ratio: ', np.round(len(unique_smiles)/len(results), 3))
                    print('Novelty ratio: ', np.round(novel_ratio/100, 3))

                    
                    if len(args.props) == 1:
                            results['condition'] = c
                    elif len(args.props) == 2:
                            results['condition'] = str((c[0], c[1]))
                    else:
                            results['condition'] = str((c[0], c[1], c[2]))
                            
                    results['scaffold_cond'] = j
                    results['qed'] = results['molecule'].apply(lambda x: QED.qed(x) )
                    results['sas'] = results['molecule'].apply(lambda x: sascorer.calculateScore(x))
                    results['logp'] = results['molecule'].apply(lambda x: Crippen.MolLogP(x) )
                    results['tpsa'] = results['molecule'].apply(lambda x: CalcTPSA(x) )
                    # results['temperature'] = temp
                    results['validity'] = len(results)/(args.batch_size*gen_iter)
                    results['unique'] = len(unique_smiles)/len(results)
                    results['novelty'] = novel_ratio/100
                    all_dfs.append(results)


        results = pd.concat(all_dfs)
        results.to_csv(args.csv_name + '.csv', index = False)

        unique_smiles = list(set(results['smiles']))
        canon_smiles = [canonic_smiles(s) for s in results['smiles']]
        unique_smiles = list(set(canon_smiles))
        novel_ratio = check_novelty(unique_smiles, novelty_reference)
               

        print('Valid ratio: ', np.round(len(results)/(args.batch_size*gen_iter*count), 3))
        print('Unique ratio: ', np.round(len(unique_smiles)/len(results), 3))
        print('Novelty ratio: ', np.round(novel_ratio/100, 3))

        # Integer counts, not just ratios. The counts are the primitive record:
        # any precision can be re-derived from them, they survive being read back
        # by a different pandas, and they make the denominators explicit (note
        # that validity divides by batch_size*gen_iter*count, which exceeds
        # --gen_size whenever gen_size is not a multiple of batch_size). Written
        # as a small sidecar so a replicate study can keep the metrics for every
        # run while deleting the multi-megabyte sample CSVs.
        canonical_unique = {s for s in unique_smiles if s is not None}
        n_novel = len(canonical_unique - novelty_reference)
        n_requested = args.batch_size * gen_iter * count
        metrics = {
                'csv_name': args.csv_name,
                'model_weight': args.model_weight,
                'novelty_reference': args.novelty_reference,
                'gen_size': args.gen_size,
                'batch_size': args.batch_size,
                'gen_iter': gen_iter,
                'count': count,
                'n_requested': n_requested,
                'n_valid': int(len(results)),
                'n_unique': len(canonical_unique),
                'n_novel': n_novel,
                'n_reference': len(novelty_reference),
                'validity': len(results) / n_requested,
                'unique': len(canonical_unique) / len(results),
                'novelty': n_novel / len(canonical_unique) if canonical_unique else 0.0,
        }
        with open(args.csv_name + '_metrics.json', 'w') as handle:
                json.dump(metrics, handle, indent=2)
        print('Metrics written to ' + args.csv_name + '_metrics.json')

