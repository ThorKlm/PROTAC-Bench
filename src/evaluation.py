"""Shared evaluation helpers."""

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
