"""Dataset loading and feature computation for PROTAC-Bench."""

import numpy as np
import pandas as pd
from rdkit import Chem
from rdkit.Chem import AllChem

# Morgan fingerprint geometry, declared once and imported by every arm.
MORGAN_BITS = 2048
MORGAN_RADIUS = 2


def compute_morgan(smiles_list, radius=MORGAN_RADIUS, nbits=MORGAN_BITS):
    """Morgan fingerprints for a list of SMILES, shape (n, nbits). A SMILES
    rdkit cannot parse is an error: a zero vector would enter every arm as a
    valid molecule."""
    fps = np.zeros((len(smiles_list), nbits), dtype=np.float32)
    for i, smi in enumerate(smiles_list):
        mol = Chem.MolFromSmiles(smi)
        if mol is None:
            raise ValueError(f'row {i} smiles does not parse: {smi}')
        fp = AllChem.GetMorganFingerprintAsBitVect(mol, radius, nBits=nbits)
        fps[i] = np.array(fp)
    return fps


def get_eligible_targets(df, min_n=10, min_rate=0.1, max_rate=0.9):
    """Targets with enough samples and non-trivial class balance."""
    eligible = []
    for tgt, grp in df.groupby('target_uniprot'):
        n = len(grp)
        rate = grp['label'].mean()
        if n >= min_n and rate >= min_rate and rate <= max_rate:
            eligible.append(tgt)
    return sorted(eligible)


def load_admet(path='data/admet_scores.csv'):
    """Precomputed ADMET scores, shape (n, 7)."""
    df = pd.read_csv(path)
    return df.values.astype(np.float32)
