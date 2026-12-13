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


def mean_pool_embeddings(P, pos, targets):
    """Per-target protein block: average the deposited rows for each composite
    key's constituent accessions; returns the matrix and, for each key pooled
    over a subset of its accessions, the accessions absent from the matrix."""
    M = np.zeros((len(targets), P.shape[1]), dtype=np.float32)
    partial = {}
    for i, t in enumerate(targets):
        acc = str(t).split('/')
        js = [pos[u] for u in acc if u in pos]
        if not js:
            raise KeyError(f'no protein embedding row for any accession of {t!r}')
        if len(js) < len(acc):
            partial[str(t)] = [u for u in acc if u not in pos]
        M[i] = P[js].mean(axis=0)
    return M, partial


def load_admet(path='data/admet_scores.csv'):
    """Precomputed ADMET scores, shape (n, 7)."""
    df = pd.read_csv(path)
    return df.values.astype(np.float32)
