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
    """Average all constituent accession vectors."""
    if P.ndim != 2 or len(pos) != len(P) or not np.isfinite(P).all():
        raise ValueError("Invalid protein embedding matrix")

    M = np.empty((len(targets), P.shape[1]), dtype=np.float32)

    for i, t in enumerate(targets):
        acc = str(t).split("/")
        missing = [u for u in acc if u not in pos]

        if missing:
            raise KeyError(f"{t}: missing embeddings {missing}")

        M[i] = P[[pos[u] for u in acc]].mean(axis=0)

    return M


def admet_ai_columns():
    """The endpoints the registered block carries, in order, read from the
    builder's own ENDPOINTS table so the loader and the builder cannot diverge."""
    from experiments.script_22_admet_ai import RETAINED
    return tuple(RETAINED)


def load_admet_ai(path='data/admet_ai_2_0_1_predicted_properties.csv'):
    """The ADMET-AI 2.0.1 predicted-property block, shape (n, 6).

    The columns are checked by name and in order against the builder's retained
    endpoints: a renamed, reordered, missing or additional column is a different
    feature block, and every arm that reads this matrix addresses its columns by
    position alone, so a mismatch is named here rather than fitted."""
    df = pd.read_csv(path)
    declared, got = admet_ai_columns(), tuple(df.columns)
    if got != declared:
        raise ValueError(
            f'{path}: the ADMET-AI block must be the {len(declared)} declared '
            f'endpoints in order {list(declared)}, but the file carries '
            f'{len(got)} columns {list(got)} '
            f'(missing {sorted(set(declared) - set(got))}, '
            f'unexpected {sorted(set(got) - set(declared))})')
    return df.values.astype(np.float32)
