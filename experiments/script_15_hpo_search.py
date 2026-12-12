"""HPO V2 search: the Optuna TPE search that produced the deposited studies in
data/hpo/ (hpo_v2_seed0/1.db).

The search space has four prediction heads (random forest, XGBoost, an MLP and an
attention head), six molecular encoders, and the protein encoders: the five ESM-2
scales and the freshly built Ankh-large, ProstT5 and ProtT5-XL T5 matrices (their
SentencePiece tokenisers need the pinned sentencepiece package); plus fragment and
auxiliary toggles and the architectural axes fusion, encoder_mode, objective
and structure_block. Each trial is scored by the mean LOTO AUROC over the primary
cohort (single-accession, constituent-excluded, SMILES-deduplicated), dropping a
fold by the engine's own rule (src.cohort.usable_mask: train and test must each
carry both classes), at the single model seed ``hpo_seed * 1000 + trial.number``.
This single-seed point estimate is not on the ten-seed scale of an engine arm;
objective_comparability() lists how it still differs and is stored per study.

This is the screening stage, run as an affordable two studies of N_TRIALS trials
each (N_RANDOM of them random), the study seeds taken from src.seeds.STUDY; the
budget N_TRIALS/N_RANDOM is declared once here and the analysis reads it from here. --screening-targets scores each trial on a deterministic,
recorded subset of the primary cohort (screening_cohort) so the stage is cheap;
with the flag absent the objective stays on the full primary cohort. A screening
objective is not on the scale of the suite's ten-seed reference value; the
comparable stage is experiments/script_18_hpo_validate.py, which re-evaluates the top
configurations over the full 61-target cohort at the full canonical seed list. The
reachable space a run actually explored, the screening subset and the budget are
recorded as study metadata by search_space_manifest(); levels whose inputs are
absent are inactive by construction, never sampled, and listed there with the
reason and the input they need. A rerun writes its studies under data/hpo_rerun/,
never data/hpo/.

Running a fresh search needs a CUDA device and the cached embedding matrices under
data/embeddings/. It is launched through the suite's single entry point,
``reproduce.py --hpo-search``, which calls run_search and writes the studies under
data/hpo_rerun/, never data/hpo/. The feature builders (build_features) and head
constructors (train_and_predict) are importable and are what experiments/
hpo_validate.py reuses to validate the deposited configurations.
"""
import argparse, os, sys, time
import numpy as np, pandas as pd, torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

import optuna
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler

from src.seeds import STUDY, CANONICAL
from src.cohort import load, train_mask, usable_mask
from src.data_utils import compute_morgan, load_admet
from src.features import compute_transfer_rate

optuna.logging.set_verbosity(optuna.logging.WARNING)

EMB_DIR = 'data/embeddings'
NJOBS = int(os.environ.get('PB_NJOBS', 24))  # worker count, as src/engine.py
# the trial budget per study, declared once here; the CLI default, the manifest and the analysis all read it
N_TRIALS = 500
N_RANDOM = 400  # random-startup trials per study

# encoder -> embedding matrix file. Molecule matrices are one row per corpus row;
# protein matrices are one row per target, keyed by target_ids.npy.
MOL_FILE = {'chemberta': 'chemberta_rows.npy', 'molformer': 'molformer_rows.npy'}
PROT_FILE = {'esm2_8M': 'esm2_8m_targets.npy', 'esm2_35M': 'esm2_35m_targets.npy',
             'esm2_150M': 'esm2_150m_targets.npy', 'esm2_650M': 'esm2_650m_targets.npy',
             'esm2_3B': 'esm2_3b_targets.npy', 'ankh_large': 'ankh_large_targets.npy',
             'prostt5': 'prostt5_targets.npy', 'prot_t5_xl': 'prot_t5_xl_targets.npy'}

# structural feature matrices, absent from the release; gate structure_block
STRUCTURE_FILE = {'pocket': f'{EMB_DIR}/pocket_features.npy',
                  'ternary': f'{EMB_DIR}/ternary_features.npy'}


def auroc_defined(y, p):
    """AUROC where it is defined. The cohort filter admits only targets with a
    class rate between 0.1 and 0.9, so a single-class held-out set means that
    invariant broke and the run must stop rather than score 0.5."""
    if len(np.unique(y)) < 2:
        raise ValueError('auroc undefined: held-out labels are single-class')
    return roc_auc_score(y, p)


# embedding-matrix access
_CACHE = {}


def _require(path):
    if not os.path.exists(path):
        raise FileNotFoundError(
            f'{path} is absent; build it with experiments/script_02_build_embeddings.py')
    return path


def _target_ids():
    if 'target_ids' not in _CACHE:
        _CACHE['target_ids'] = [str(x) for x in np.load(
            _require(f'{EMB_DIR}/target_ids.npy'), allow_pickle=True)]
    return _CACHE['target_ids']


def required_matrices(params):
    """Embedding-matrix paths a configuration needs (molecule and protein), empty
    for the computed fingerprint encoders."""
    need = []
    mol = params.get('mol_encoder')
    if mol in MOL_FILE:
        need.append(f'{EMB_DIR}/{MOL_FILE[mol]}')
    prot = params.get('prot_encoder', 'none')
    if prot in PROT_FILE:
        need.append(f'{EMB_DIR}/{PROT_FILE[prot]}')
        need.append(f'{EMB_DIR}/target_ids.npy')
    return need


def _mol_matrix(fname, n_rows):
    key = ('mol', fname)
    if key not in _CACHE:
        _CACHE[key] = np.load(_require(f'{EMB_DIR}/{fname}')).astype(np.float32)
    M = _CACHE[key]
    if len(M) != n_rows:
        raise ValueError(f'{fname} has {len(M)} rows, corpus has {n_rows}')
    return M


def _prot_matrix(fname, targets):
    key = ('prot', fname)
    if key not in _CACHE:
        P = np.load(_require(f'{EMB_DIR}/{fname}')).astype(np.float32)
        pos = {t: i for i, t in enumerate(_target_ids())}
        _CACHE[key] = (P, pos)
    P, pos = _CACHE[key]
    M = np.zeros((len(targets), P.shape[1]), dtype=np.float32)
    partial = {}
    for i, t in enumerate(targets):
        acc = str(t).split('/')
        js = [pos[u] for u in acc if u in pos]
        if not js:
            raise KeyError(f'{fname} holds no row for any accession of {t}')
        if len(js) < len(acc):
            partial[str(t)] = [u for u in acc if u not in pos]
        M[i] = P[js].mean(axis=0)
    _CACHE.setdefault('prot_partial', {})[fname] = partial
    return M


# computed molecular features
def _morgan(smiles, nbits):
    key = ('morgan', nbits)
    if key not in _CACHE:
        _CACHE[key] = compute_morgan(list(smiles), radius=2, nbits=nbits)
    return _CACHE[key]


def _maccs(smiles):
    if 'maccs' not in _CACHE:
        from rdkit import Chem
        from rdkit.Chem import MACCSkeys
        X = np.zeros((len(smiles), 167), dtype=np.float32)
        for i, smi in enumerate(smiles):
            mol = Chem.MolFromSmiles(str(smi))
            if mol is None:
                raise ValueError(f'row {i} smiles does not parse: {smi}')
            X[i] = np.array(MACCSkeys.GenMACCSKeys(mol), dtype=np.float32)
        _CACHE['maccs'] = X
    return _CACHE['maccs']


RDKIT_DESC_NAMES = (
    'MaxAbsEStateIndex', 'MaxEStateIndex', 'MinAbsEStateIndex', 'MinEStateIndex',
    'qed', 'SPS', 'MolWt', 'HeavyAtomMolWt', 'ExactMolWt', 'NumValenceElectrons',
    'NumRadicalElectrons', 'MaxPartialCharge', 'MinPartialCharge',
    'MaxAbsPartialCharge', 'MinAbsPartialCharge', 'FpDensityMorgan1',
    'FpDensityMorgan2', 'FpDensityMorgan3', 'BCUT2D_MWHI', 'BCUT2D_MWLOW')


def _rdkit_descriptors(smiles):
    """The twenty descriptors the deposited searches used, named explicitly so a
    library upgrade cannot redefine the feature set. Six charge-dependent columns
    are non-finite where Gasteiger charges cannot be assigned; the search
    substituted zero there, so reproduction does the same and records the count."""
    if 'rdkit_desc' not in _CACHE:
        from rdkit import Chem
        from rdkit.Chem import Descriptors
        table = dict(Descriptors.descList)
        absent = [n for n in RDKIT_DESC_NAMES if n not in table]
        if absent:
            raise RuntimeError(f'this rdkit supplies no descriptor {absent}')
        fns = [(n, table[n]) for n in RDKIT_DESC_NAMES]
        X = np.zeros((len(smiles), len(fns)), dtype=np.float32)
        for i, smi in enumerate(smiles):
            mol = Chem.MolFromSmiles(str(smi))
            if mol is None:
                raise ValueError(f'row {i} smiles does not parse: {smi}')
            for j, (_, fn) in enumerate(fns):
                X[i, j] = fn(mol)
        bad = ~np.isfinite(X)
        _CACHE['rdkit_desc_imputation'] = dict(
            n_cells=int(bad.sum()), n_rows=int(bad.any(axis=1).sum()),
            columns={RDKIT_DESC_NAMES[j]: int(bad[:, j].sum())
                     for j in range(len(fns)) if bad[:, j].any()})
        X[bad] = 0.0
        _CACHE['rdkit_desc'] = X
    return _CACHE['rdkit_desc']


def _e3_onehot(df):
    if 'e3_onehot' not in _CACHE:
        _CACHE['e3_onehot'] = pd.get_dummies(
            df['e3_type'], prefix='e3').values.astype(np.float32)
    return _CACHE['e3_onehot']


_CRBN_PATTERNS = ['[#7]1C(=O)c2ccccc2C1=O', '[#7]1C(=O)c2cc(ccc2)C1=O',
                  'c1ccc2c(c1)C(=O)N(C2=O)']
_VHL_PATTERNS = ['C(C)(C)c1nc(cs1)', '[OH]C(C)C(=O)NC']

# a molecule rdkit cannot sanitise for BRICS, distinct from the None returns
_UNDECOMPOSABLE = object()


def _fragment_protac_smiles(smi):
    from rdkit import Chem
    from rdkit.Chem import AllChem, BRICS
    mol = Chem.MolFromSmiles(str(smi))
    if mol is None:
        return None
    try:
        frags = list(BRICS.BRICSDecompose(mol, minFragmentSize=5))
    except Chem.rdchem.MolSanitizeException:
        return _UNDECOMPOSABLE
    if len(frags) < 2:
        return None
    e3_frag, warhead_frag, linker_frags = None, None, []
    frag_mols = [(f, Chem.MolFromSmiles(Chem.MolToSmiles(Chem.MolFromSmiles(f))))
                 for f in frags if Chem.MolFromSmiles(f)]
    for _, f_mol in frag_mols:
        if f_mol is None:
            continue
        is_e3 = any(Chem.MolFromSmarts(pat) and f_mol.HasSubstructMatch(Chem.MolFromSmarts(pat))
                    for pat in _CRBN_PATTERNS + _VHL_PATTERNS)
        if is_e3 and e3_frag is None:
            e3_frag = f_mol
        elif warhead_frag is None and f_mol.GetNumAtoms() > 5:
            warhead_frag = f_mol
        else:
            linker_frags.append(f_mol)
    if e3_frag is None:
        ordered = sorted(frag_mols, key=lambda x: x[1].GetNumAtoms() if x[1] else 0,
                         reverse=True)
        if len(ordered) >= 2:
            warhead_frag, e3_frag = ordered[0][1], ordered[1][1]
            linker_frags = [f[1] for f in ordered[2:] if f[1]]
    fps = []
    for frag_mol in (warhead_frag, e3_frag):
        if frag_mol:
            fps.append(np.array(AllChem.GetMorganFingerprintAsBitVect(
                frag_mol, 2, nBits=512), dtype=np.float32))
        else:
            fps.append(np.zeros(512, dtype=np.float32))
    if linker_frags:
        fps.append(np.array(AllChem.GetMorganFingerprintAsBitVect(
            linker_frags[0], 2, nBits=512), dtype=np.float32))
    else:
        fps.append(np.zeros(512, dtype=np.float32))
    return np.concatenate(fps)


def _fragment_fps(smiles):
    if 'fragment_fps' not in _CACHE:
        from rdkit import Chem
        from rdkit.Chem import AllChem
        X = np.zeros((len(smiles), 1536), dtype=np.float32)
        undecomposable = []
        for i, smi in enumerate(smiles):
            r = _fragment_protac_smiles(smi)
            if r is _UNDECOMPOSABLE:
                undecomposable.append(i)
                continue
            if r is None:
                raise ValueError(f'row {i} does not fragment: {smi}')
            X[i] = r
        _CACHE['fragment_undecomposable'] = dict(
            n_rows=len(undecomposable), rows=undecomposable)
        _CACHE['fragment_fps'] = X
    return _CACHE['fragment_fps']


def warhead_morgan(smiles):
    """Morgan-1024 fingerprints used for the LOTO-safe warhead transfer rate."""
    return _morgan(smiles, 1024)


_MOL_LEVELS = ('morgan_1024_r2', 'morgan_2048_r2', 'maccs_167',
               'chemberta', 'molformer', 'rdkit_20')


# the searched level lists, declared once and never derived from which files exist;
# verify_level_inputs() fails by name at startup if a declared level's matrix is absent
_PROT_LEVELS = ('none',) + tuple(PROT_FILE)
_STRUCTURE_LEVELS = ('none',)  # structural matrices are absent from the release, so only 'none' is searched


def verify_level_inputs():
    """Fail by file and level name if any declared searched level's matrix is absent."""
    missing = [(m, f'{EMB_DIR}/{MOL_FILE[m]}') for m in _MOL_LEVELS
               if m in MOL_FILE and not os.path.exists(f'{EMB_DIR}/{MOL_FILE[m]}')]
    missing += [(p, f'{EMB_DIR}/{PROT_FILE[p]}') for p in _PROT_LEVELS
                if p in PROT_FILE and not os.path.exists(f'{EMB_DIR}/{PROT_FILE[p]}')]
    if missing:
        raise FileNotFoundError('declared search levels are missing their matrices: '
                                + '; '.join(f'{lvl} needs {path}' for lvl, path in missing))


def _structure_matrix(block, n_rows):
    """Structural feature matrix for a block; absent is an error, not a fallback."""
    M = np.load(_require(STRUCTURE_FILE[block])).astype(np.float32)
    if len(M) != n_rows:
        raise ValueError(f'{STRUCTURE_FILE[block]} has {len(M)} rows, corpus has {n_rows}')
    return M


# feature building
def _fold_normalize(X_tr, X_te):
    """Standardise on the training rows of a fold and transform the held-out rows."""
    sc = StandardScaler().fit(X_tr)
    X_tr = sc.transform(X_tr).astype(np.float32)
    X_te = sc.transform(X_te).astype(np.float32)
    if not (np.isfinite(X_tr).all() and np.isfinite(X_te).all()):
        raise ValueError('non-finite cells after standardisation')
    return X_tr, X_te


def build_features(trial, df, defer_normalize=False):
    """Construct the per-row feature matrix for a trial's configuration. Returns
    the matrix and a dims dict describing the mol/prot/aux block widths. With
    defer_normalize the scaler is not fitted here, so the search fold loop can fit
    it on training rows only; dims['normalize'] carries the trial's choice."""
    smiles = df['smiles'].values
    targets = df['target_uniprot'].astype(str).values
    n = len(df)

    mol_enc = trial.suggest_categorical('mol_encoder', list(_MOL_LEVELS))
    if mol_enc == 'morgan_1024_r2':
        X_mol = _morgan(smiles, 1024)
    elif mol_enc == 'morgan_2048_r2':
        X_mol = _morgan(smiles, 2048)
    elif mol_enc == 'maccs_167':
        X_mol = _maccs(smiles)
    elif mol_enc == 'rdkit_20':
        X_mol = _rdkit_descriptors(smiles)
    else:
        X_mol = _mol_matrix(MOL_FILE[mol_enc], n)

    # _fragment_fps lays out [warhead|e3|linker], 512 bits each; each selectable
    fragment_mode = trial.suggest_categorical('fragment_mode', [
        'none', 'warhead_only', 'e3_only', 'linker_only', 'all_fragments'])
    if fragment_mode != 'none':
        frag = _fragment_fps(smiles)
        if fragment_mode == 'warhead_only':
            X_mol = np.hstack([X_mol, frag[:, :512]])
        elif fragment_mode == 'e3_only':
            X_mol = np.hstack([X_mol, frag[:, 512:1024]])
        elif fragment_mode == 'linker_only':
            X_mol = np.hstack([X_mol, frag[:, 1024:]])
        else:
            X_mol = np.hstack([X_mol, frag])

    prot_enc = trial.suggest_categorical('prot_encoder', list(_PROT_LEVELS))
    X_prot = None if prot_enc == 'none' else _prot_matrix(PROT_FILE[prot_enc], targets)

    aux = []
    use_e3 = trial.suggest_categorical('e3_onehot', [True, False])
    if use_e3:
        aux.append(_e3_onehot(df))
    use_rdkit = trial.suggest_categorical('rdkit_desc', [True, False])
    if use_rdkit and mol_enc != 'rdkit_20':
        aux.append(_rdkit_descriptors(smiles))
    use_admet = trial.suggest_categorical('admet_features', [True, False])
    if use_admet:
        aux.append(load_admet())
    use_wt = trial.suggest_categorical('warhead_transfer', [True, False])
    X_aux = np.hstack(aux) if aux else None

    # structural features; pocket/ternary are outside the declared searched space (absent from the release)
    structure_block = trial.suggest_categorical('structure_block', list(_STRUCTURE_LEVELS))
    X_struct = None if structure_block == 'none' else _structure_matrix(structure_block, n)

    parts = [X_mol]
    if X_prot is not None:
        parts.append(X_prot)
    if X_aux is not None:
        parts.append(X_aux)
    if X_struct is not None:
        parts.append(X_struct)
    X = np.hstack(parts).astype(np.float32)

    normalize = trial.suggest_categorical('normalize', [True, False])
    if normalize and not defer_normalize:
        X = StandardScaler().fit_transform(X).astype(np.float32)
        if not np.isfinite(X).all():
            raise ValueError('non-finite cells after standardisation')

    dims = dict(mol=int(X_mol.shape[1]), normalize=bool(normalize),
                prot=int(X_prot.shape[1]) if X_prot is not None else 0,
                aux=int(X_aux.shape[1]) if X_aux is not None else 0,
                struct=int(X_struct.shape[1]) if X_struct is not None else 0,
                total=int(X.shape[1]), fragment_mode=fragment_mode,
                structure_block=structure_block,
                use_warhead_transfer=use_wt, use_e3_onehot=use_e3)
    if fragment_mode != 'none':  # count the BRICS-undecomposable zero-vector rows into the trial record
        dims['fragment_undecomposable'] = _CACHE['fragment_undecomposable']['n_rows']
    return X, dims


# prediction heads
class SimplifiedAttentionHead(torch.nn.Module):
    """Cross-attention head: Q from PROTAC features, K=V from E3 features."""

    def __init__(self, mol_dim, e3_dim, proj_dim=256, dropout=0.1):
        super().__init__()
        self.protac_proj = torch.nn.Sequential(
            torch.nn.Linear(mol_dim, proj_dim), torch.nn.ReLU())
        self.e3_proj = torch.nn.Sequential(
            torch.nn.Linear(e3_dim, proj_dim), torch.nn.ReLU())
        self.attn_scale = proj_dim ** 0.5
        self.head = torch.nn.Sequential(
            torch.nn.Dropout(dropout), torch.nn.Linear(proj_dim * 2, 1))

    def forward(self, mol_features, e3_features):
        q = self.protac_proj(mol_features)
        k = self.e3_proj(e3_features)
        attn = torch.sigmoid(torch.sum(q * k, dim=-1, keepdim=True) / self.attn_scale)
        return self.head(torch.cat([q, attn * k], dim=-1)).squeeze(-1)


# fusion architectures: how the ligand (mol) and target (prot) blocks combine
class TwoTowerLate(torch.nn.Module):
    """Separate ligand and target projections concatenated before the head."""

    def __init__(self, mol_dim, prot_dim, proj=128, dropout=0.1):
        super().__init__()
        self.lig = torch.nn.Sequential(torch.nn.Linear(mol_dim, proj), torch.nn.ReLU())
        self.tgt = torch.nn.Sequential(torch.nn.Linear(prot_dim, proj), torch.nn.ReLU())
        self.head = torch.nn.Sequential(
            torch.nn.Dropout(dropout), torch.nn.Linear(proj * 2, proj),
            torch.nn.ReLU(), torch.nn.Linear(proj, 1))

    def forward(self, lig, tgt):
        return self.head(torch.cat([self.lig(lig), self.tgt(tgt)], dim=-1)).squeeze(-1)


class GatedFusion(torch.nn.Module):
    """Element-wise gated combination of the ligand and target towers."""

    def __init__(self, mol_dim, prot_dim, proj=128, dropout=0.1):
        super().__init__()
        self.lig = torch.nn.Sequential(torch.nn.Linear(mol_dim, proj), torch.nn.ReLU())
        self.tgt = torch.nn.Sequential(torch.nn.Linear(prot_dim, proj), torch.nn.ReLU())
        self.gate = torch.nn.Linear(proj * 2, proj)
        self.head = torch.nn.Sequential(torch.nn.Dropout(dropout), torch.nn.Linear(proj, 1))

    def forward(self, lig, tgt):
        l, t = self.lig(lig), self.tgt(tgt)
        g = torch.sigmoid(self.gate(torch.cat([l, t], dim=-1)))
        return self.head(g * l + (1 - g) * t).squeeze(-1)


class ScalarDotGateFusion(torch.nn.Module):
    """A scalar sigmoid gate over the single mean-pooled target vector: the gate is
    sigmoid of the scaled dot product of the ligand query and the target key, and
    scales the target value. One position, so it is a gate, not position attention."""

    def __init__(self, mol_dim, prot_dim, proj=128, dropout=0.1):
        super().__init__()
        self.q = torch.nn.Linear(mol_dim, proj)
        self.k = torch.nn.Linear(prot_dim, proj)
        self.v = torch.nn.Linear(prot_dim, proj)
        self.scale = proj ** 0.5
        self.head = torch.nn.Sequential(torch.nn.Dropout(dropout), torch.nn.Linear(proj * 2, 1))

    def forward(self, lig, tgt):
        q, k, v = self.q(lig), self.k(tgt), self.v(tgt)
        gate = torch.sigmoid(torch.sum(q * k, dim=-1, keepdim=True) / self.scale)
        return self.head(torch.cat([q, gate * v], dim=-1)).squeeze(-1)


FUSION_MODULE = {'two_tower_late': TwoTowerLate, 'gated_fusion': GatedFusion,
                 'scalar_dot_gate': ScalarDotGateFusion}

# the fixed fusion level set, suggested only in trials that have a target tower to fuse
_FUSION_LEVELS = ('early_concat',) + tuple(FUSION_MODULE)


def _train_torch(model, forward_tr, forward_te, y_train, trial_seed, device, lr,
                 weight_decay=0.0, epochs=100, patience_limit=15, batch_size=64):
    """Shared early-stopped training loop for the torch heads."""
    optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)
    n_val = max(int(0.2 * len(y_train)), 10)
    rng = np.random.RandomState(trial_seed)
    idx = rng.permutation(len(y_train))
    val_idx, tr_idx = idx[:n_val], idx[n_val:]
    y_t = torch.from_numpy(y_train.astype(np.float32)).to(device)
    pw = float((y_train[tr_idx] == 0).sum() / max((y_train[tr_idx] == 1).sum(), 1))
    pos_w = torch.tensor([pw], device=device)
    shuffle = np.random.RandomState(trial_seed)
    best_auroc, best_state, patience = -1, None, 0
    for _ in range(epochs):
        model.train()
        perm = torch.from_numpy(tr_idx[shuffle.permutation(len(tr_idx))])
        for b_start in range(0, len(perm), batch_size):
            b = perm[b_start:b_start + batch_size]
            logits = forward_tr(model, b)
            loss = torch.nn.functional.binary_cross_entropy_with_logits(
                logits, y_t[b], pos_weight=pos_w)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
        model.eval()
        with torch.no_grad():
            vb = torch.from_numpy(val_idx)
            va_prob = torch.sigmoid(forward_tr(model, vb))
            auc = auroc_defined(y_train[val_idx], va_prob.cpu().numpy())
        if auc > best_auroc:
            best_auroc, patience = auc, 0
            best_state = {k: v.clone() for k, v in model.state_dict().items()}
        else:
            patience += 1
        if patience >= patience_limit:
            break
    if best_state:
        model.load_state_dict(best_state)
    model.eval()
    with torch.no_grad():
        return torch.sigmoid(forward_te(model)).cpu().numpy()


def _fusion_predict(fusion, X_train, X_test, dims, y_train, trial_seed, device,
                    proj, dropout, lr, wd, epochs, patience, batch_size):
    """Train a two-tower fusion module on the separated mol and prot blocks."""
    mol_dim, prot_dim = dims['mol'], dims['prot']
    model = FUSION_MODULE[fusion](mol_dim, prot_dim, proj=proj, dropout=dropout).to(device)
    ml_tr = torch.from_numpy(X_train[:, :mol_dim].astype(np.float32)).to(device)
    pt_tr = torch.from_numpy(X_train[:, mol_dim:mol_dim + prot_dim].astype(np.float32)).to(device)
    ml_te = torch.from_numpy(X_test[:, :mol_dim].astype(np.float32)).to(device)
    pt_te = torch.from_numpy(X_test[:, mol_dim:mol_dim + prot_dim].astype(np.float32)).to(device)
    return _train_torch(model, lambda m, b: m(ml_tr[b], pt_tr[b]),
                        lambda m: m(ml_te, pt_te), y_train, trial_seed, device, lr,
                        weight_decay=wd, epochs=epochs, patience_limit=patience,
                        batch_size=batch_size)


def train_and_predict(trial, X_train, y_train, X_test, dims, trial_seed, device, n_workers=NJOBS):
    """Build the trial's head, train it, and return test-set probabilities. n_workers
    is the forest/boosting worker count, divided down under trial-level concurrency."""
    head = trial.suggest_categorical('head_type', ['rf', 'xgboost', 'mlp', 'attention'])

    if head == 'rf':
        n_est = trial.suggest_categorical('rf_n_estimators', [100, 200, 500])
        depth_choice = trial.suggest_categorical('rf_max_depth', ['none', '6', '10', '15'])
        max_depth = None if depth_choice == 'none' else int(depth_choice)
        min_leaf = trial.suggest_int('rf_min_samples_leaf', 2, 10)
        rf = RandomForestClassifier(
            n_estimators=n_est, max_depth=max_depth, min_samples_leaf=min_leaf,
            class_weight='balanced', random_state=trial_seed, n_jobs=n_workers)
        rf.fit(X_train, y_train)
        prob = rf.predict_proba(X_test)
        return prob[:, 1] if rf.classes_[1] == 1 else 1 - prob[:, 0]

    if head == 'xgboost':
        import xgboost as xgb
        max_depth = trial.suggest_int('xgb_max_depth', 3, 10)
        eta = trial.suggest_float('xgb_eta', 0.01, 0.3, log=True)
        subsample = trial.suggest_float('xgb_subsample', 0.5, 1.0)
        # first choice is the xgboost default, so a replayed config lacking the
        # knob reproduces its original (undeepened) training regime
        colsample = trial.suggest_categorical('xgb_colsample_bytree', [1.0, 0.9, 0.8, 0.7, 0.6, 0.5])
        min_child_weight = trial.suggest_categorical('xgb_min_child_weight', [1, 3, 5, 7, 10])
        reg_alpha = trial.suggest_categorical('xgb_reg_alpha', [0.0, 1e-3, 1e-2, 1e-1, 1.0, 10.0])
        reg_lambda = trial.suggest_categorical('xgb_reg_lambda', [1.0, 0.0, 1e-2, 1e-1, 10.0])
        n_rounds = trial.suggest_categorical('xgb_n_rounds', [100, 200, 300])
        spw = float((y_train == 0).sum() / max((y_train == 1).sum(), 1))
        clf = xgb.XGBClassifier(
            n_estimators=n_rounds, max_depth=max_depth, learning_rate=eta,
            subsample=subsample, colsample_bytree=colsample,
            min_child_weight=min_child_weight, reg_alpha=reg_alpha,
            reg_lambda=reg_lambda, scale_pos_weight=spw, eval_metric='logloss',
            n_jobs=n_workers, verbosity=0, random_state=trial_seed)
        clf.fit(X_train, y_train)
        return clf.predict_proba(X_test)[:, 1]

    if head == 'mlp':
        # fuse only where there is a target tower; single-tower trials omit the axis
        fusion = (trial.suggest_categorical('fusion', list(_FUSION_LEVELS))
                  if dims['prot'] > 0 else 'early_concat')
        hidden = trial.suggest_categorical('mlp_hidden', [64, 128, 256])
        dropout = trial.suggest_float('mlp_dropout', 0.0, 0.5)
        lr = trial.suggest_float('mlp_lr', 1e-4, 1e-2, log=True)
        # first choices reproduce the prior mlp regime (wd 0, 100 epochs, patience 15)
        wd = trial.suggest_float('mlp_weight_decay', 0.0, 1e-2)
        epochs = trial.suggest_categorical('mlp_epochs', [100, 50, 200])
        patience = trial.suggest_categorical('mlp_patience', [15, 5, 10, 20])
        batch_size = trial.suggest_categorical('mlp_batch_size', [32, 64, 128])
        torch.manual_seed(trial_seed)
        if fusion != 'early_concat':
            return _fusion_predict(fusion, X_train, X_test, dims, y_train, trial_seed,
                                   device, hidden, dropout, lr, wd, epochs, patience, batch_size)
        n_layers = trial.suggest_int('mlp_layers', 1, 3)
        layers, in_d = [], X_train.shape[1]
        for i in range(n_layers):
            layers += [torch.nn.Linear(in_d if i == 0 else hidden, hidden),
                       torch.nn.ReLU(), torch.nn.Dropout(dropout)]
        layers.append(torch.nn.Linear(hidden, 1))
        model = torch.nn.Sequential(*layers).to(device)
        tr_X = torch.from_numpy(X_train.astype(np.float32)).to(device)
        te_X = torch.from_numpy(X_test.astype(np.float32)).to(device)
        return _train_torch(model, lambda m, b: m(tr_X[b]).squeeze(-1),
                            lambda m: m(te_X).squeeze(-1), y_train, trial_seed, device, lr,
                            weight_decay=wd, epochs=epochs, patience_limit=patience,
                            batch_size=batch_size)

    # attention head
    use_ternary = trial.suggest_categorical('ternary_attention', [True, False])
    lr = trial.suggest_float('attn_lr', 1e-4, 1e-2, log=True)
    dropout = trial.suggest_float('attn_dropout', 0.0, 0.5)
    torch.manual_seed(trial_seed)
    if not use_ternary:
        model = torch.nn.Sequential(
            torch.nn.Linear(X_train.shape[1], 256), torch.nn.ReLU(), torch.nn.Dropout(dropout),
            torch.nn.Linear(256, 128), torch.nn.ReLU(), torch.nn.Dropout(dropout),
            torch.nn.Linear(128, 1)).to(device)
        tr_X = torch.from_numpy(X_train.astype(np.float32)).to(device)
        te_X = torch.from_numpy(X_test.astype(np.float32)).to(device)
        return _train_torch(model, lambda m, b: m(tr_X[b]).squeeze(-1),
                            lambda m: m(te_X).squeeze(-1), y_train, trial_seed, device, lr)

    mol_dim = dims['mol']
    e3_start = dims['mol'] + dims['prot']
    e3_dim = max(min(3, X_train.shape[1] - e3_start), 2) if dims.get('use_e3_onehot') else 2
    model = SimplifiedAttentionHead(mol_dim=mol_dim, e3_dim=e3_dim,
                                    proj_dim=256, dropout=dropout).to(device)
    mol_tr = torch.from_numpy(X_train[:, :mol_dim].astype(np.float32)).to(device)
    mol_te = torch.from_numpy(X_test[:, :mol_dim].astype(np.float32)).to(device)
    if e3_start + e3_dim <= X_train.shape[1]:
        e3_tr = torch.from_numpy(X_train[:, e3_start:e3_start + e3_dim].astype(np.float32)).to(device)
        e3_te = torch.from_numpy(X_test[:, e3_start:e3_start + e3_dim].astype(np.float32)).to(device)
    else:
        trial.set_user_attr('e3_block_padded', True)  # the absent e3 block zero-padded; recorded not hidden
        e3_tr = torch.zeros((len(X_train), e3_dim), device=device)
        e3_te = torch.zeros((len(X_test), e3_dim), device=device)
    return _train_torch(model, lambda m, b: m(mol_tr[b], e3_tr[b]),
                        lambda m: m(mol_te, e3_te), y_train, trial_seed, device, lr)


# search (guarded)
def load_corpus():
    c = load()
    df = c['df']
    return c, df, df['label'].values.astype(np.float64), \
        df['target_uniprot'].astype(str).values


def _lvl(level, active=True, conditional_on=None, requires_input=None, reason=None):
    return dict(level=level, active=bool(active), conditional_on=conditional_on,
                requires_input=requires_input, reason_if_inactive=reason)


def _determinism():
    """Per-configuration bit-reproducibility. The TPE sampler seed and the per-trial
    model seed are the only controls that can be set without changing a result;
    where a configuration stays non-deterministic that is recorded, not implied away."""
    return [
        dict(configuration='xgboost', bit_reproducible=True,
             reason='deterministic given random_state; the histogram builder does not '
                    'depend on the worker count'),
        dict(configuration='random_forest', bit_reproducible=False,
             reason=f'random_state is fixed, but parallel float summation across the '
                    f'PB_NJOBS={NJOBS} workers reorders reductions: bit-identical only at '
                    f'one worker, differing at the order of 1e-16 above it'),
        dict(configuration='cuda_heads: mlp, attention, fusion', bit_reproducible=False,
             reason='the per-trial torch seed is set, but CUDA kernels are not guaranteed '
                    'deterministic and torch.use_deterministic_algorithms is left off because '
                    'enabling it would change results or raise for the ops used'),
    ]


SCREENING_RULE = ('a uniform sample without replacement of the requested size from '
                  'the sorted primary cohort under RandomState(CANONICAL[0]), the '
                  'canonical seed')


def screening_cohort(cohort, n):
    """Deterministic screening subset of the primary cohort; returns the ranked ids."""
    if n > len(cohort):
        raise ValueError(f'--screening-targets {n} exceeds the primary cohort of {len(cohort)}')
    pool = sorted(cohort)
    idx = np.random.RandomState(CANONICAL[0]).choice(len(pool), size=n, replace=False)
    return [pool[i] for i in idx]


def screening_manifest(cohort, full_cohort, n_screening):
    """Record the screening subset: the rule, the count and the ranked identifiers,
    and which objective scale each stage carries."""
    active = bool(n_screening)
    return dict(
        active=active, n_targets=len(cohort), full_cohort_n=len(full_cohort),
        rule=SCREENING_RULE if active else 'full primary cohort; no screening subset',
        canonical_seed=CANONICAL[0],
        selected_targets=list(cohort) if active else None,
        stage_scale=('screening objective is not on the suite reference scale '
                     '(single-seed, selection-biased LOTO AUROC over the screening '
                     'subset); the validation stage (experiments/script_18_hpo_validate.py, the '
                     'top configurations over the full 61-target cohort at the ten '
                     'canonical seeds) is the comparable scale'))


def search_space_manifest(df, enable_encoder_finetune, n_trials, n_random, study_seeds,
                          screening=None):
    """The reachable space a run would explore: every dimension, its levels, which
    are active, which inactive and why, each level's conditionality, and the budget.
    Recorded as study metadata so a reader reconstructs the space without the code."""
    has_dc50 = bool(df['dc50_nm'].notna().any())
    has_dmax = bool(df['dmax_pct'].notna().any())
    enc_reason = None if enable_encoder_finetune else 'the --enable-encoder-finetune opt-in flag is off'
    enc_input = 'encoder checkpoint as named in build_embeddings.py (ChemBERTa/MoLFormer, ESM-2)'
    dims = [
        dict(name='mol_encoder', conditional=False, levels=[
            _lvl(m, requires_input=(f'{EMB_DIR}/{MOL_FILE[m]}' if m in MOL_FILE else None))
            for m in _MOL_LEVELS]),
        dict(name='prot_encoder', conditional=False, levels=[
            _lvl(p, requires_input=(f'{EMB_DIR}/{PROT_FILE[p]}' if p in PROT_FILE else None))
            for p in _PROT_LEVELS]),
        dict(name='fragment_mode', conditional=False, levels=[
            _lvl('none'), _lvl('warhead_only'), _lvl('e3_only'), _lvl('linker_only'),
            _lvl('all_fragments')]),
        dict(name='fusion', conditional=True, levels=[
            _lvl('early_concat'),
            _lvl('two_tower_late', conditional_on='head_type=mlp and prot_encoder!=none',
                 requires_input='target embedding block'),
            _lvl('gated_fusion', conditional_on='head_type=mlp and prot_encoder!=none',
                 requires_input='target embedding block'),
            _lvl('scalar_dot_gate', conditional_on='head_type=mlp and prot_encoder!=none',
                 requires_input='target embedding block'),
            _lvl('cross_attention', active=False,
                 conditional_on='head_type=mlp and prot_encoder!=none',
                 requires_input='a per-residue target representation (the release has only mean-pooled target vectors)',
                 reason='genuine multi-position cross-attention needs per-residue target '
                        'states; positions are not fabricated by tiling the pooled vector')]),
        dict(name='encoder_mode', conditional=True, levels=[
            _lvl('frozen'),
            _lvl('finetune_last_k', enable_encoder_finetune,
                 conditional_on='--enable-encoder-finetune', requires_input=enc_input, reason=enc_reason),
            _lvl('full_finetune', enable_encoder_finetune,
                 conditional_on='--enable-encoder-finetune', requires_input=enc_input, reason=enc_reason)]),
        dict(name='objective', conditional=False, levels=[
            _lvl('binary'),
            _lvl('regression_pdc50', has_dc50, requires_input='dc50_nm values',
                 reason=None if has_dc50 else 'dc50_nm is entirely null'),
            _lvl('regression_dmax', has_dmax, requires_input='dmax_pct values',
                 reason=None if has_dmax else 'dmax_pct is entirely null'),
            _lvl('multitask_dc50_dmax', has_dc50 and has_dmax,
                 requires_input='dc50_nm and dmax_pct values',
                 reason=None if (has_dc50 and has_dmax) else 'dc50_nm and dmax_pct are entirely null'),
            _lvl('ordinal', has_dc50, requires_input='dc50_nm values (binned to ordinal potency)',
                 reason=None if has_dc50 else 'dc50_nm is entirely null')]),
        dict(name='structure_block', conditional=False, levels=[
            _lvl('none')] + [
            _lvl(b, active=False, requires_input=STRUCTURE_FILE[b],
                 reason='structural feature matrix absent from the release; outside the declared searched space')
            for b in STRUCTURE_FILE]),
        dict(name='e3_onehot', conditional=False, levels=[_lvl(True), _lvl(False)]),
        dict(name='rdkit_desc', conditional=False, levels=[_lvl(True), _lvl(False)]),
        dict(name='admet_features', conditional=False, levels=[_lvl(True), _lvl(False)]),
        dict(name='warhead_transfer', conditional=False, levels=[_lvl(True), _lvl(False)]),
        dict(name='normalize', conditional=False, levels=[_lvl(True), _lvl(False)]),
        dict(name='head_type', conditional=False, levels=[
            _lvl('rf'), _lvl('xgboost'), _lvl('mlp'), _lvl('attention')]),
        dict(name='ternary_attention', conditional=True, levels=[
            _lvl(True, conditional_on='head_type=attention'),
            _lvl(False, conditional_on='head_type=attention')]),
    ]
    return dict(trial_budget=dict(n_studies=len(study_seeds),
                                  study_seeds=list(study_seeds),
                                  n_trials=int(n_trials), n_random=int(n_random),
                                  n_screening_targets=(screening or {}).get('n_targets'),
                                  per_trial_cost=dict(absent=True, reason='measured per '
                                      'trial from optuna datetime_start/datetime_complete, '
                                      'not a single pre-set value; see run_record.per_trial_wall_time')),
                screening=screening,
                dimensions=dims, determinism=_determinism(),
                out_of_scope=[dict(
                    axis='ligand_encoder', architectures=['gin', 'mpnn'],
                    reason='a trainable graph ligand encoder is terminal: sampling '
                           'it suppressed every other axis at ~55 min a trial; gin '
                           'and mpnn (panel bond_mpnn) are evaluated in the '
                           'architecture panel (experiments/script_07_graph_heads.py) over the '
                           'ten canonical seeds on the primary cohort, not searched '
                           'here')])


def objective_comparability():
    """How the single-seed search objective still differs from a ten-seed engine arm,
    recorded per study. The single-seed design is the phenomenon under study, not a bug."""
    return [
        'one model seed per trial (hpo_seed*1000+trial.number), not the ten canonical seeds: a single-seed point estimate with higher variance',
        'the value is a macro AUROC over the primary-cohort LOTO folds at that one seed, with no across-seed mean or seed_sd as an engine arm reports',
        'the reported objective is a maximum selected over many trials (selection bias), where an engine arm is one pre-specified configuration',
        'AUROC only; an engine arm also reports average precision (mean_ap)',
    ]


def active_levels(space, name):
    """Active level names for a dimension, as the sampler must restrict to them."""
    dim = next(d for d in space['dimensions'] if d['name'] == name)
    return [l['level'] for l in dim['levels'] if l['active']]


def _objective_targets(objective, df):
    """Continuous targets and out-dim for a non-binary objective; a null column is
    an error, never imputed. Inactive here because dc50_nm/dmax_pct are null."""
    def col(name):
        v = df[name].to_numpy(dtype=np.float64)
        if not np.isfinite(v).any():
            raise ValueError(f'objective {objective!r} needs {name}, which is entirely null')
        return v
    if objective == 'regression_pdc50':
        return (-np.log10(col('dc50_nm') * 1e-9)).astype(np.float32).reshape(-1, 1), 'reg', 1
    if objective == 'regression_dmax':
        return (col('dmax_pct') / 100.0).astype(np.float32).reshape(-1, 1), 'reg', 1
    if objective == 'multitask_dc50_dmax':
        T = np.column_stack([-np.log10(col('dc50_nm') * 1e-9), col('dmax_pct') / 100.0])
        return T.astype(np.float32), 'reg', 2
    if objective == 'ordinal':
        v = col('dc50_nm')
        edges = np.nanpercentile(v[np.isfinite(v)], [33.3, 66.6])
        return np.digitize(v, edges).astype(np.float32).reshape(-1, 1), 'ordinal', 2
    raise ValueError(f'unknown objective {objective!r}')


def _spearman(a, b):
    """Spearman rank correlation; a constant ranking makes it undefined (error)."""
    a, b = np.asarray(a).reshape(-1), np.asarray(b).reshape(-1)
    ra = np.argsort(np.argsort(a)).astype(np.float64)
    rb = np.argsort(np.argsort(b)).astype(np.float64)
    ra, rb = ra - ra.mean(), rb - rb.mean()
    d = np.sqrt((ra ** 2).sum() * (rb ** 2).sum())
    if d == 0:
        raise ValueError('spearman undefined: a constant ranking')
    return float((ra * rb).sum() / d)


def _train_continuous(kind, out_dim, X_train, T_train, X_test, trial, trial_seed, device):
    """MSE (regression/multitask) or cumulative-link (ordinal) neural head."""
    hidden = trial.suggest_categorical('obj_hidden', [64, 128, 256])
    dropout = trial.suggest_float('obj_dropout', 0.0, 0.5)
    lr = trial.suggest_float('obj_lr', 1e-4, 1e-2, log=True)
    n_out = out_dim if kind == 'reg' else out_dim  # ordinal out_dim is K-1 thresholds
    torch.manual_seed(trial_seed)
    model = torch.nn.Sequential(
        torch.nn.Linear(X_train.shape[1], hidden), torch.nn.ReLU(),
        torch.nn.Dropout(dropout), torch.nn.Linear(hidden, n_out)).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    xb = torch.from_numpy(X_train.astype(np.float32)).to(device)
    if kind == 'ordinal':
        thr = torch.arange(out_dim, device=device).float()
        tb = (torch.from_numpy(T_train).to(device) > thr).float()  # cumulative targets
    else:
        tb = torch.from_numpy(T_train.astype(np.float32)).to(device)
    for _ in range(100):
        model.train(); opt.zero_grad()
        out = model(xb)
        loss = (torch.nn.functional.binary_cross_entropy_with_logits(out, tb)
                if kind == 'ordinal' else torch.nn.functional.mse_loss(out, tb))
        loss.backward(); opt.step()
    model.eval()
    with torch.no_grad():
        p = model(torch.from_numpy(X_test.astype(np.float32)).to(device))
        if kind == 'ordinal':
            p = torch.sigmoid(p).sum(dim=1, keepdim=True)  # expected level
        return p.cpu().numpy()


def _objective_loto(trial, objective, trial_seed, device, c, df, y, targets, cohort):
    """LOTO objective for a non-binary formulation, scored by Spearman rank.
    Unreachable in this release: it is gated on continuous labels that are null."""
    T, kind, out_dim = _objective_targets(objective, df)
    X, dims = build_features(trial, df, defer_normalize=True)
    normalize = dims.get('normalize', False)
    finite = np.isfinite(T).all(axis=1)
    scores, dropped = [], []
    for uid in cohort:
        te = targets == uid
        trm, tem = train_mask(te, c) & finite, te & finite
        if tem.sum() < 2 or trm.sum() < 10:
            dropped.append(uid); continue
        X_tr, X_te = X[trm], X[tem]
        if normalize:
            X_tr, X_te = _fold_normalize(X_tr, X_te)
        pred = _train_continuous(kind, out_dim, X_tr, T[trm], X_te, trial, trial_seed, device)
        per_task = [_spearman(T[tem][:, j], pred[:, min(j, pred.shape[1] - 1)])
                    for j in range(T.shape[1])]
        scores.append(float(np.mean(per_task)))
    if not scores:
        raise ValueError(f'trial {trial.number}: no fold carried continuous labels')
    trial.set_user_attr('objective', objective)
    trial.set_user_attr('trial_seed', trial_seed)
    return float(np.mean(scores))


class FinetuneEncoderHead(torch.nn.Module):
    """A pretrained encoder (CLM over SMILES or ESM-2 over sequences) with a
    classifier head; encoder_mode sets which encoder layers carry gradients."""

    def __init__(self, hf_name, encoder_mode, last_k=2, trust_remote_code=False):
        super().__init__()
        from transformers import AutoModel, AutoTokenizer
        self.tok = AutoTokenizer.from_pretrained(hf_name, trust_remote_code=trust_remote_code)
        self.enc = AutoModel.from_pretrained(hf_name, trust_remote_code=trust_remote_code)
        self._set_trainable(encoder_mode, last_k)
        self.cls = torch.nn.Linear(self.enc.config.hidden_size, 1)

    def _set_trainable(self, encoder_mode, last_k):
        if encoder_mode == 'full_finetune':
            return
        for p in self.enc.parameters():
            p.requires_grad = False
        if encoder_mode == 'finetune_last_k':
            layers = self.enc.encoder.layer  # last_k transformer blocks unfrozen
            for blk in layers[-last_k:]:
                for p in blk.parameters():
                    p.requires_grad = True

    def forward(self, texts, device, maxlen=512):
        b = self.tok(list(texts), return_tensors='pt', padding=True,
                     truncation=True, max_length=maxlen).to(device)
        h = self.enc(**b).last_hidden_state
        m = b['attention_mask'].unsqueeze(-1).float()
        pooled = (h * m).sum(1) / m.sum(1)
        return self.cls(pooled).squeeze(-1)


def _encoder_finetune_objective(trial, encoder_mode, objective, trial_seed, device,
                                c, df, y, targets, cohort):
    """LOTO objective that finetunes a pretrained encoder end-to-end. Gated behind
    --enable-encoder-finetune; needs the checkpoint build_embeddings.py names."""
    if objective != 'binary':
        raise NotImplementedError('encoder finetuning is implemented for the binary objective only')
    enc = trial.suggest_categorical('finetune_encoder', ['chemberta', 'molformer', 'esm2_650M'])
    last_k = trial.suggest_int('finetune_last_k', 1, 6)
    lr = trial.suggest_float('finetune_lr', 1e-6, 1e-4, log=True)
    hf = {'chemberta': ('seyonec/ChemBERTa-zinc-base-v1', False),
          'molformer': ('ibm-research/MoLFormer-XL-both-10pct', True),
          'esm2_650M': ('facebook/esm2_t33_650M_UR50D', False)}[enc]
    smiles = df['smiles'].astype(str).values
    import json
    seqs = json.load(open('data/target_sequences.json')) if enc.startswith('esm2') else None
    per_target, dropped = {}, []
    for uid in cohort:
        te = targets == uid
        if not usable_mask(te, c):  # engine fold-drop rule, from src.cohort
            dropped.append(uid); continue
        tr_idx, te_idx = np.where(train_mask(te, c))[0], np.where(te)[0]
        model = FinetuneEncoderHead(hf[0], encoder_mode, last_k, hf[1]).to(device)
        opt = torch.optim.Adam([p for p in model.parameters() if p.requires_grad], lr=lr)
        texts = seqs and [seqs[str(targets[i]).split('/')[0]] for i in range(len(targets))] or smiles
        yt = torch.from_numpy(y.astype(np.float32)).to(device)
        for _ in range(3):  # a few epochs; finetuning is minutes per trial
            model.train()
            for s in range(0, len(tr_idx), 8):
                b = tr_idx[s:s + 8]
                opt.zero_grad()
                loss = torch.nn.functional.binary_cross_entropy_with_logits(
                    model([texts[i] for i in b], device), yt[torch.from_numpy(b)])
                loss.backward(); opt.step()
        model.eval()
        with torch.no_grad():
            prob = torch.sigmoid(model([texts[i] for i in te_idx], device)).cpu().numpy()
        per_target[str(uid)] = float(auroc_defined(y[te], prob))
    if not per_target:
        raise ValueError(f'trial {trial.number}: every cohort target was single-class')
    trial.set_user_attr('encoder_mode', encoder_mode)
    trial.set_user_attr('trial_seed', trial_seed)
    # the per-trial per-target scores and count the frozen path also records
    trial.set_user_attr('per_target_aurocs', per_target)
    trial.set_user_attr('n_targets_evaluated', len(per_target))
    return float(np.mean(list(per_target.values())))


def evaluate_trial(trial, trial_seed, device, c, df, y, targets, cohort, space, n_workers=NJOBS):
    """Mean LOTO AUROC over the primary cohort for one trial."""
    objective = trial.suggest_categorical('objective', active_levels(space, 'objective'))
    encoder_mode = trial.suggest_categorical('encoder_mode', active_levels(space, 'encoder_mode'))
    if encoder_mode != 'frozen':
        return _encoder_finetune_objective(trial, encoder_mode, objective, trial_seed,
                                           device, c, df, y, targets, cohort)
    if objective != 'binary':
        return _objective_loto(trial, objective, trial_seed, device, c, df, y, targets, cohort)
    X, dims = build_features(trial, df, defer_normalize=True)
    normalize = dims.get('normalize', False)
    use_wt = dims.get('use_warhead_transfer', False)
    Xwh = warhead_morgan(df['smiles'].values) if use_wt else None
    per_target, dropped = {}, []
    for step, uid in enumerate(cohort):
        te = targets == uid
        if not usable_mask(te, c):  # engine fold-drop rule, from src.cohort
            dropped.append(uid)
            continue
        tr = train_mask(te, c)
        X_tr, X_te = X[tr], X[te]
        if normalize:
            X_tr, X_te = _fold_normalize(X_tr, X_te)
        if use_wt:
            a = compute_transfer_rate(Xwh[tr], Xwh[tr], y[tr], k=10)
            b = compute_transfer_rate(Xwh[te], Xwh[tr], y[tr], k=10)
            X_tr = np.column_stack([X_tr, a])
            X_te = np.column_stack([X_te, b])
        prob = train_and_predict(trial, X_tr, y[tr], X_te, dims, trial_seed, device, n_workers=n_workers)
        per_target[str(uid)] = float(auroc_defined(y[te], prob))
        trial.report(float(np.mean(list(per_target.values()))), step)  # per-fold intermediate
        if trial.user_attrs.get('phase') == 'exploit' and trial.should_prune():  # prune only in exploitation (phase tag, so a refilled startup trial is never pruned)
            trial.set_user_attr('per_target_aurocs', per_target)  # the folds it completed
            trial.set_user_attr('n_targets_evaluated', len(per_target))
            trial.set_user_attr('feature_dims', dims)
            trial.set_user_attr('trial_seed', trial_seed)
            trial.set_user_attr('n_folds_dropped', len(dropped))
            raise optuna.TrialPruned()
    if not per_target:
        raise ValueError(
            f'trial {trial.number}: every cohort target was single-class, '
            f'{len(dropped)} folds dropped, so the objective has no value to carry')
    # the trial-population analysis reads these per-trial target scores and count
    trial.set_user_attr('per_target_aurocs', per_target)
    trial.set_user_attr('n_targets_evaluated', len(per_target))
    trial.set_user_attr('feature_dims', dims)
    trial.set_user_attr('trial_seed', trial_seed)
    trial.set_user_attr('n_folds_dropped', len(dropped))
    return float(np.mean(list(per_target.values())))


RERUN_DIR = 'data/hpo_rerun'  # a rerun writes here, never the deposited data/hpo/


def run_record(device, args, heads, trials_per_head):
    """The audit trail a reader needs from the study alone: hardware, sampler, pruner,
    budget, fold-drop rule. Per-trial wall time is each trial's Optuna start/complete."""
    gpu = torch.cuda.get_device_name(0) if torch.cuda.is_available() else None
    workers_per_trial = max(1, NJOBS // args.n_workers)
    return dict(
        hardware=dict(device=str(device), gpu=gpu, torch=torch.__version__,
                      torch_cuda=torch.version.cuda, n_jobs=NJOBS, cpu_count=os.cpu_count()),
        sampler=dict(startup='TPESampler', n_startup_trials=int(args.n_random),
                     exploitation='PartialFixedSampler(head_type) over TPESampler',
                     head_parity=list(heads), trials_per_head=list(trials_per_head)),
        pruner=dict(name='MedianPruner', n_startup_trials=int(args.n_random),
                    n_warmup_steps=int(args.prune_warmup), scope='per-fold running-mean AUROC',
                    pruned_phase='exploitation', startup_phase_pruned=False),
        budget=dict(n_trials=int(args.n_trials), n_random=int(args.n_random),
                    n_exploitation=int(max(0, args.n_trials - args.n_random))),
        concurrency=dict(model='independent worker processes, one trial at a time each, '
                               'against one shared SQLite study by ask/tell',
                         n_workers=int(args.n_workers), workers_per_trial=workers_per_trial,
                         removed='in-thread trial concurrency (Optuna n_jobs): the measured '
                                 'four-thread run put ~1 core on four trials (GIL-bound), so it is '
                                 'deleted, not kept as an option',
                         reproducibility='each trial model seed is study_seed*1000+trial.number, '
                                 'so it survives any worker scheduling; the order configurations '
                                 'are drawn in does not, so a study is reproducible per trial but '
                                 'not as an exact trial sequence'),
        fold_drop_rule='src.cohort.usable_mask (engine rule: train and test each carry both classes)',
        per_trial_wall_time='optuna datetime_start/datetime_complete per trial')


def _head_quota(n_exploit, heads):
    """Equal exploitation trials per head, the remainder to the earliest heads."""
    base, extra = divmod(n_exploit, len(heads))
    return [base + (1 if i < extra else 0) for i in range(len(heads))]


# this worker's in-flight trial, so a terminated worker can record it FAILED by number
_CURRENT = {'study': None, 'trial': None}


def _install_release_handler():
    """On SIGTERM/SIGINT record the in-flight trial FAILED by its number, so a killed
    worker leaves no RUNNING ghost and nothing it half-ran is silently counted."""
    import signal
    def _release(signum, frame):
        s, t = _CURRENT['study'], _CURRENT['trial']
        if s is not None and t is not None:
            s.tell(t, state=optuna.trial.TrialState.FAIL)
        os._exit(143)
    signal.signal(signal.SIGTERM, _release)
    signal.signal(signal.SIGINT, _release)


def _live(study):
    """Trials that count toward the budget, read fresh: everything but FAILED, so a
    FAILED slot (a cancelled race or a killed worker's trial) frees for a refill."""
    return [t for t in study.get_trials(deepcopy=False)
            if t.state != optuna.trial.TrialState.FAIL]


def _next_claim(study, n_random, heads, quota):
    """The phase, and head for exploitation, of the next trial to claim, decided from
    the live study so the random/exploit split and per-head parity hold for any worker
    count; 'full' means the declared budget is already held."""
    import collections
    live = _live(study)
    if sum(1 for t in live if t.user_attrs.get('phase') == 'random') < n_random:
        return 'random', None
    done = collections.Counter(t.user_attrs.get('exploit_head') for t in live
                               if t.user_attrs.get('phase') == 'exploit')
    deficits = [(quota[i] - done.get(h, 0), i, h) for i, h in enumerate(heads)]
    best = max((d for d in deficits if d[0] > 0), key=lambda d: (d[0], -d[1]), default=None)
    return ('exploit', best[2]) if best else ('full', None)


def _is_surplus(study, trial, phase, head, n_random, heads, quota):
    """True when this just-claimed trial overflows its bucket because another worker won
    the same slot: only the lowest-numbered claims up to a bucket's quota are kept, so no
    bucket exceeds its quota and the workers together never overshoot the budget."""
    live = _live(study)
    if phase == 'random':
        nums, cap = {t.number for t in live if t.user_attrs.get('phase') == 'random'}, n_random
    else:
        nums = {t.number for t in live if t.user_attrs.get('exploit_head') == head}
        cap = quota[heads.index(head)]
    nums.add(trial.number)  # our own claim always counts, whatever the storage read returned
    return trial.number not in set(sorted(nums)[:cap])


def _serve_one_study(hpo_seed, args, out_dir, space, device, c, df, y, targets, cohort,
                     heads, quota, workers_per_trial):
    """Join (or create) one named study and claim trials one at a time until the study
    holds the declared budget, continuing from whatever other workers have already done."""
    import fcntl
    from optuna.samplers import TPESampler, PartialFixedSampler
    from optuna.pruners import MedianPruner
    from optuna.trial import TrialState
    pruner = MedianPruner(n_startup_trials=args.n_random, n_warmup_steps=args.prune_warmup)
    # an exclusive lock serialises schema init and study creation: exactly one worker builds the schema and the study, the rest open them, so concurrent start does not race
    with open(f'{out_dir}/hpo_v2_seed{hpo_seed}.init.lock', 'w') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        # a generous SQLite busy timeout serialises the many row writers without lock errors
        storage = optuna.storages.RDBStorage(f'sqlite:///{out_dir}/hpo_v2_seed{hpo_seed}.db',
                                             engine_kwargs={'connect_args': {'timeout': 60}})
        study = optuna.create_study(study_name=f'hpo_v2_seed{hpo_seed}', storage=storage,
                                    pruner=pruner, direction='maximize', load_if_exists=True)
        if 'run_record' not in study.user_attrs:  # the creating worker records the space and budget once
            study.set_user_attr('search_space', space)
            study.set_user_attr('run_record', run_record(device, args, heads, quota))
            study.set_user_attr('objective_comparability', objective_comparability())
    # sampler seed = study seed offset by this worker's index, so workers draw different configurations (the per-trial model seed stays study_seed*1000+number)
    startup = TPESampler(n_startup_trials=args.n_random, seed=hpo_seed * 1000 + args.worker_index)
    exploit = TPESampler(n_startup_trials=0, seed=hpo_seed * 1000 + args.worker_index)
    t0 = time.time()
    while True:
        phase, head = _next_claim(study, args.n_random, heads, quota)
        if phase == 'full':  # the study already holds the declared budget
            break
        study.sampler = startup if phase == 'random' else PartialFixedSampler({'head_type': head}, exploit)
        trial = study.ask()  # the storage assigns a globally unique trial number atomically
        trial.set_user_attr('phase', phase)
        trial.set_user_attr('worker_index', args.worker_index)
        if phase == 'exploit':
            trial.set_user_attr('exploit_head', head)
        if _is_surplus(study, trial, phase, head, args.n_random, heads, quota):
            study.tell(trial, state=TrialState.FAIL)  # lost the race for this slot; recorded FAILED by number, never run
            continue
        _CURRENT['study'], _CURRENT['trial'] = study, trial
        try:
            value = evaluate_trial(trial, hpo_seed * 1000 + trial.number, device, c, df,
                                   y, targets, cohort, space, n_workers=workers_per_trial)
        except optuna.TrialPruned:
            _CURRENT['trial'] = None
            study.tell(trial, state=TrialState.PRUNED)
        except BaseException:
            _CURRENT['trial'] = None
            study.tell(trial, state=TrialState.FAIL)  # a crash records the trial FAILED by number, not a RUNNING ghost
            raise
        else:
            _CURRENT['trial'] = None
            study.tell(trial, value)
    _CURRENT['study'] = None
    held = _live(study)
    best = f'{study.best_value:.4f}' if any(t.state == TrialState.COMPLETE for t in held) else 'n/a'
    print(f'seed {hpo_seed} worker {args.worker_index}: study holds {len(held)} trials, '
          f'best {best}, {time.time() - t0:.0f}s', file=sys.stderr)


def run_search(args):
    """One worker process: verify inputs, then join each selected study and claim trials
    one at a time. Launch several of these to search one study in parallel; trial
    concurrency is across processes now, never threads."""
    verify_level_inputs()  # fail by name here if a declared searched level's matrix is absent
    c, df, y, targets = load_corpus()
    workers_per_trial = max(1, NJOBS // args.n_workers)  # forest/boosting threads per trial, sized so n_workers trials do not oversubscribe
    full_cohort = c['cohort']  # the primary cohort the objective is scored on
    # screening scores on a recorded subset; the flag absent keeps the full cohort
    cohort = screening_cohort(full_cohort, args.screening_targets) if args.screening_targets else full_cohort
    device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')
    space = search_space_manifest(df, args.enable_encoder_finetune, args.n_trials,
                                  args.n_random, STUDY,
                                  screening=screening_manifest(cohort, full_cohort,
                                                               args.screening_targets))
    heads = active_levels(space, 'head_type')  # exploitation parity is across these
    quota = _head_quota(max(0, args.n_trials - args.n_random), heads)
    out_dir = args.storage_dir
    if os.path.abspath(out_dir) == os.path.abspath('data/hpo'):
        raise ValueError('data/hpo holds the deposited studies; a rerun must use another directory')
    os.makedirs(out_dir, exist_ok=True)
    _install_release_handler()
    seeds = [args.study_seed] if args.study_seed is not None else list(STUDY)  # one named study or every declared study in turn
    for hpo_seed in seeds:
        if hpo_seed not in STUDY:
            raise ValueError(f'--study-seed {hpo_seed} is not a declared study seed {tuple(STUDY)}')
        _serve_one_study(hpo_seed, args, out_dir, space, device, c, df, y, targets,
                         cohort, heads, quota, workers_per_trial)


def add_search_args(ap):
    """Register the search flags on a parser; shared with reproduce.py --hpo-search
    so the suite keeps a single entry point. The study seeds are src.seeds.STUDY,
    not a flag."""
    ap.add_argument('--n-trials', type=int, default=N_TRIALS)
    ap.add_argument('--n-random', type=int, default=N_RANDOM)
    # screening targets: 0 keeps the full primary cohort (the default objective)
    ap.add_argument('--screening-targets', type=int, default=0)
    # worker processes sharing each study; per-trial forest/boosting threads are NJOBS // n_workers so the box is not oversubscribed
    ap.add_argument('--n-workers', type=int, default=1)
    # this worker's index in [0, n_workers); offsets the sampler seed so workers draw different configurations
    ap.add_argument('--worker-index', type=int, default=0)
    # serve one named study by its seed; absent, the worker serves every declared study in turn
    ap.add_argument('--study-seed', type=int, default=None)
    # folds a trial completes before the exploitation-phase median pruner may prune it
    ap.add_argument('--prune-warmup', type=int, default=10)
    ap.add_argument('--storage-dir', default=RERUN_DIR)
    # finetuning turns a trial from seconds into minutes and needs encoder
    # checkpoints, so the finetune levels are reachable only behind this flag
    ap.add_argument('--enable-encoder-finetune', action='store_true')
    return ap


def main():
    run_search(add_search_args(argparse.ArgumentParser(description='HPO V2 search')).parse_args())


if __name__ == '__main__':
    main()
