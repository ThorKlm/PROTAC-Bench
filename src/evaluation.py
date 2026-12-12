"""Shared evaluation helpers."""

from collections import defaultdict
import numpy as np
from rdkit import Chem
from rdkit.Chem.Scaffolds import MurckoScaffold


def _get_scaffold(smi):
    """Bemis-Murcko scaffold. A failure is an error rather than a sentinel: one
    shared 'none' group would merge unrelated molecules into a single CV fold."""
    mol = Chem.MolFromSmiles(smi)
    if mol is None:
        raise ValueError(f'smiles does not parse: {smi}')
    core = MurckoScaffold.GetScaffoldForMol(mol)
    return Chem.MolToSmiles(core)


def scaffold_folds(smiles, n_folds=5):
    # greedily pack Bemis-Murcko scaffold groups into the smallest fold
    groups = defaultdict(list)
    for i, s in enumerate(smiles):
        groups[_get_scaffold(s)].append(i)
    sizes, folds = [0] * n_folds, [[] for _ in range(n_folds)]
    for grp in sorted(groups.values(), key=len, reverse=True):
        j = int(np.argmin(sizes))
        folds[j].extend(grp); sizes[j] += len(grp)
    return [np.array(sorted(f)) for f in folds], len(groups)
