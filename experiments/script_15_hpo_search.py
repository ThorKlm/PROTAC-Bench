"""Optuna screening of frozen-feature classifiers on LOTO folds."""
import argparse, os, sys
import numpy as np, pandas as pd, torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

import optuna
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler

from src.seeds import STUDY, CANONICAL, seed_torch
from src.cohort import load, train_mask, usable_mask, usable
from src.data_utils import compute_morgan, load_admet_ai, mean_pool_embeddings
from src.features import activity_transfer_block
from src.engine import NJOBS

optuna.logging.set_verbosity(optuna.logging.WARNING)

EMB_DIR = 'data/embeddings'
# the trial budget per study, declared once here; the CLI default, the manifest and the analysis all read it
N_TRIALS = 500
N_RANDOM = 400  # random-startup trials per study

# encoder -> embedding matrix file. Molecule matrices are one row per corpus row;
# protein matrices are one row per target, keyed by target_ids.npy.
MOL_FILE = {'chemberta': 'chemberta_rows.npy', 'molformer': 'molformer_rows.npy'}
PROT_FILE = {'esm2_8M': 'esm2_8m_targets.npy', 'esm2_35M': 'esm2_35m_targets.npy',
             'esm2_150M': 'esm2_150m_targets.npy', 'esm2_650M': 'esm2_650m_targets.npy',
             'esm2_3B': 'esm2_3b_targets.npy',
             'prostt5': 'prostt5_targets.npy'}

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
            f'{path} is absent; restore the digest-matching frozen input')
    return path


def _target_ids():
    if 'target_ids' not in _CACHE:
        _CACHE['target_ids'] = [str(x) for x in np.load(
            _require(f'{EMB_DIR}/target_ids.npy'), allow_pickle=False)]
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
    return mean_pool_embeddings(P, pos, targets)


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
    """Twenty descriptors and corresponding missingness indicators."""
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
        _CACHE['rdkit_desc'] = np.column_stack([X, bad.astype(np.float32)])
    return _CACHE['rdkit_desc']


def _e3_onehot(df):
    if 'e3_onehot' not in _CACHE:
        _CACHE['e3_onehot'] = pd.get_dummies(
            df['e3_type'], prefix='e3').values.astype(np.float32)
    return _CACHE['e3_onehot']


def _fragment_protac_smiles(smi):
    from rdkit import Chem
    from rdkit.Chem import BRICS, rdFingerprintGenerator

    mol = Chem.MolFromSmiles(str(smi))
    if mol is None:
        raise ValueError(f"Invalid SMILES: {smi}")

    bonds = sorted(
        mol.GetBondBetweenAtoms(*pair).GetIdx()
        for pair, _ in BRICS.FindBRICSBonds(mol)
    )
    cut = Chem.FragmentOnBonds(mol, bonds, addDummies=False) if bonds else mol
    parts = Chem.GetMolFrags(cut)
    ranked = sorted(parts, key=lambda a: (
        -sum(mol.GetAtomWithIdx(i).GetAtomicNum() > 1 for i in a),
        tuple(a)
    ))

    gen = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=512)
    blocks = np.zeros((3, 512), dtype=np.float32)
    for i, atoms in enumerate(ranked):
        fp = gen.GetFingerprintAsNumPy(mol, fromAtoms=list(atoms))
        blocks[min(i, 2)] = np.maximum(blocks[min(i, 2)], fp)
    return blocks.ravel()


def _fragment_fps(smiles):
    if "fragment_fps" not in _CACHE:
        _CACHE["fragment_fps"] = np.stack([
            _fragment_protac_smiles(smi) for smi in smiles
        ])
    return _CACHE["fragment_fps"]


def transfer_morgan(smiles):
    """Morgan-1024 fingerprints used for the LOTO-safe activity transfer rate."""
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
def build_features(trial, df):
    """Unscaled row features and block dimensions."""
    smiles = df['smiles'].values
    targets = df['target_uniprot'].astype(str).values
    n = len(df)

    head = trial.suggest_categorical("head_type", list(HEADS))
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

    # _fragment_fps lays out [largest|second largest|remaining], 512 bits each; each
    # selectable. Environments are seeded from a fragment's atoms but expanded on the
    # intact molecule, so bits cross a cut boundary: these are fragment-seeded context
    # environments, not fingerprints of isolated fragments
    fragment_mode = trial.suggest_categorical('fragment_mode', [
        'none', 'largest', 'second_largest', 'remaining', 'all_fragments'])
    if fragment_mode != 'none':
        frag = _fragment_fps(smiles)
        if fragment_mode == 'largest':
            X_mol = np.hstack([X_mol, frag[:, :512]])
        elif fragment_mode == 'second_largest':
            X_mol = np.hstack([X_mol, frag[:, 512:1024]])
        elif fragment_mode == 'remaining':
            X_mol = np.hstack([X_mol, frag[:, 1024:]])
        else:
            X_mol = np.hstack([X_mol, frag])

    prot_enc = trial.suggest_categorical('prot_encoder', list(_PROT_LEVELS))
    X_prot = None if prot_enc == 'none' else _prot_matrix(PROT_FILE[prot_enc], targets)

    aux = []
    use_e3 = (
        True if head == "scalar_e3_gate"
        else trial.suggest_categorical("e3_onehot", [True, False])
    )
    e3 = _e3_onehot(df) if use_e3 else None
    if e3 is not None:
        aux.append(e3)
    use_rdkit = trial.suggest_categorical('rdkit_desc', [True, False]) if mol_enc != 'rdkit_20' else False
    if use_rdkit and mol_enc != 'rdkit_20':
        aux.append(_rdkit_descriptors(smiles))
    use_admet_ai = trial.suggest_categorical('admet_ai_features', [True, False])
    if use_admet_ai:
        aux.append(load_admet_ai())
    use_wt = trial.suggest_categorical('activity_transfer', [True, False])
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
    dims = dict(mol=int(X_mol.shape[1]), normalize=bool(normalize),
                prot=int(X_prot.shape[1]) if X_prot is not None else 0,
                aux=int(X_aux.shape[1]) if X_aux is not None else 0,
                struct=int(X_struct.shape[1]) if X_struct is not None else 0,
                total=int(X.shape[1]), fragment_mode=fragment_mode,
                structure_block=structure_block,
                use_activity_transfer=use_wt, use_e3_onehot=use_e3, e3=e3.shape[1] if e3 is not None else 0)
    if use_rdkit or mol_enc == 'rdkit_20':
        dims['rdkit_undefined'] = _CACHE['rdkit_desc_imputation']
    return X, dims


# prediction heads
class ScalarGateE3Head(torch.nn.Module):
    """A scalar sigmoid gate over the E3 block: the gate is sigmoid of the scaled
    dot product of the molecular query and the E3 key, and scales the E3 vector.
    One scalar per row, so it is a gate and not token-level attention."""

    def __init__(self, mol_dim, e3_dim, proj_dim=256, dropout=0.1):
        super().__init__()
        self.protac_proj = torch.nn.Sequential(
            torch.nn.Linear(mol_dim, proj_dim), torch.nn.ReLU())
        self.e3_proj = torch.nn.Sequential(
            torch.nn.Linear(e3_dim, proj_dim), torch.nn.ReLU())
        self.gate_scale = proj_dim ** 0.5
        self.head = torch.nn.Sequential(
            torch.nn.Dropout(dropout), torch.nn.Linear(proj_dim * 2, 1))

    def forward(self, mol_features, e3_features):
        q = self.protac_proj(mol_features)
        k = self.e3_proj(e3_features)
        gate = torch.sigmoid(torch.sum(q * k, dim=-1, keepdim=True) / self.gate_scale)
        return self.head(torch.cat([q, gate * k], dim=-1)).squeeze(-1)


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


def _inner_split(y, groups, seed):
    from sklearn.model_selection import StratifiedGroupKFold
    tr, va = next(StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=seed)
                  .split(np.zeros(len(y)), y, groups))
    if len(np.unique(y[tr])) != 2 or len(np.unique(y[va])) != 2:
        raise ValueError("single-class inner partition")
    return tr, va


def _prepare_fold(X_train, X_test, y, dims, groups, test_groups, split, transfer):
    tr, va = split if split is not None else (np.arange(len(y)), np.array([], dtype=int))
    X, T = X_train.copy(), X_test.copy()
    if dims["normalize"]:
        sc = StandardScaler().fit(X[tr])
        X, T = sc.transform(X).astype(np.float32), sc.transform(T).astype(np.float32)
    if dims["use_activity_transfer"]:
        if transfer is None:
            raise ValueError("Missing activity-transfer fingerprints")
        from src.features import compute_transfer_rate
        F, G = transfer
        a, b = activity_transfer_block(F[tr], G, y[tr], groups[tr], test_groups)
        r = np.empty((len(y), 1), dtype=np.float32)
        r[tr] = a
        if len(va):
            r[va, 0] = compute_transfer_rate(F[va], F[tr], y[tr], groups[va], groups[tr])
        X, T = np.column_stack([X, r]), np.column_stack([T, b])
    if not (np.isfinite(X).all() and np.isfinite(T).all()):
        raise ValueError("non-finite fold features")
    return X, T


def _train_torch(model, forward_tr, forward_te, y_train, trial_seed, device, lr,
                 weight_decay=0.0, epochs=100, patience_limit=15, batch_size=64, split=None):
    if split is None:
        raise ValueError("inner split required")
    tr_idx, val_idx = split
    optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)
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
    if best_state is None:
        raise ValueError("no selected checkpoint")
    model.load_state_dict(best_state)
    model.eval()
    with torch.no_grad():
        return torch.sigmoid(forward_te(model)).cpu().numpy()


def _fusion_predict(fusion, X_train, X_test, dims, y_train, trial_seed, device,
                    proj, dropout, lr, wd, epochs, patience, batch_size, split):
    m, p = dims['mol'], dims['prot']
    def tensors(X):
        return (torch.from_numpy(np.column_stack([X[:, :m], X[:, m+p:]]).astype(np.float32)).to(device),
                torch.from_numpy(X[:, m:m+p].astype(np.float32)).to(device))
    ml_tr, pt_tr = tensors(X_train)
    ml_te, pt_te = tensors(X_test)
    model = FUSION_MODULE[fusion](ml_tr.shape[1], p, proj=proj, dropout=dropout).to(device)
    return _train_torch(model, lambda m, b: m(ml_tr[b], pt_tr[b]),
                        lambda m: m(ml_te, pt_te), y_train, trial_seed, device, lr,
                        weight_decay=wd, epochs=epochs, patience_limit=patience,
                        batch_size=batch_size, split=split)


def train_and_predict(trial, X_train, y_train, X_test, dims, trial_seed, device, groups, test_groups, transfer=None, n_workers=NJOBS):
    """Build the trial's head, train it, and return test-set probabilities. n_workers
    is the forest/boosting worker count, divided down under trial-level concurrency."""
    head = trial.suggest_categorical("head_type", list(HEADS))
    split = _inner_split(y_train, groups, trial_seed) if head in ("mlp", "scalar_e3_gate") else None
    X_train, X_test = _prepare_fold(X_train, X_test, y_train, dims, groups, test_groups, split, transfer)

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
        seed_torch(trial_seed)
        if fusion != 'early_concat':
            return _fusion_predict(fusion, X_train, X_test, dims, y_train, trial_seed,
                                   device, hidden, dropout, lr, wd, epochs, patience, batch_size, split)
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
                            batch_size=batch_size, split=split)

    if head != "scalar_e3_gate" or not dims["e3"]:
        raise ValueError("Invalid E3-gate configuration")
    lr = trial.suggest_float("gate_lr", 1e-4, 1e-2, log=True)
    dropout = trial.suggest_float("gate_dropout", 0.0, 0.5)
    seed_torch(trial_seed)

    a = dims['mol'] + dims['prot']
    b = a + dims['e3']
    def tensors(X):
        return (torch.from_numpy(np.column_stack([X[:, :a], X[:, b:]]).astype(np.float32)).to(device),
                torch.from_numpy(X[:, a:b].astype(np.float32)).to(device))
    mol_tr, e3_tr = tensors(X_train)
    mol_te, e3_te = tensors(X_test)
    model = ScalarGateE3Head(mol_dim=mol_tr.shape[1], e3_dim=dims['e3'],
                             proj_dim=256, dropout=dropout).to(device)
    return _train_torch(model, lambda m, i: m(mol_tr[i], e3_tr[i]),
                        lambda m: m(mol_te, e3_te), y_train, trial_seed, device, lr, split=split)


# search (guarded)
def load_corpus():
    c = load()
    df = c['df']
    return c, df, df['label'].values.astype(np.float64), \
        df['target_uniprot'].astype(str).values


HEADS = ("rf", "xgboost", "mlp", "scalar_e3_gate")
N_SCREENING = 15
PRUNE_WARMUP = 10
# the studies are a frozen input: a search writes them here once and records their
# digests under "studies" in data/v2_manifest.json; every reader verifies them there
STUDY_DIR = "data/hpo_studies"
MANIFEST = "data/v2_manifest.json"


def screening_cohort(cohort, n=N_SCREENING):
    if not 0 < n <= len(cohort):
        raise ValueError("Invalid screening cohort size")
    return np.random.RandomState(CANONICAL[0]).choice(
        sorted(cohort), size=n, replace=False
    ).tolist()


def evaluate_trial(trial, trial_seed, device, c, df, y, targets, cohort, n_workers=NJOBS):
    """Mean LOTO AUROC over the primary cohort for one trial."""
    trial.suggest_categorical('objective', ['binary'])
    trial.suggest_categorical('encoder_mode', ['frozen'])
    X, dims = build_features(trial, df)
    use_wt = dims.get('use_activity_transfer', False)
    Xwh = transfer_morgan(df['smiles'].values) if use_wt else None
    per_target, dropped = {}, []
    for step, uid in enumerate(cohort):
        te = targets == uid
        if not usable_mask(te, c):  # engine fold-drop rule, from src.cohort
            dropped.append(uid)
            continue
        tr = train_mask(te, c)
        transfer = (Xwh[tr], Xwh[te]) if use_wt else None
        prob = train_and_predict(trial, X[tr], y[tr], X[te], dims, trial_seed, device,
                                 c['smi'][tr], c['smi'][te], transfer, n_workers=n_workers)
        per_target[str(uid)] = float(auroc_defined(y[te], prob))
        trial.report(float(np.mean(list(per_target.values()))), step)  # per-fold intermediate
        if trial.user_attrs['phase'] == 'exploit' and trial.should_prune():  # prune only in exploitation (phase tag, so a refilled startup trial is never pruned)
            trial.set_user_attr('per_target_aurocs', per_target)  # the folds it completed
            trial.set_user_attr('n_targets_evaluated', len(per_target))
            trial.set_user_attr('feature_dims', dims)
            trial.set_user_attr('trial_seed', trial_seed)
            trial.set_user_attr('n_folds_dropped', len(dropped))
            raise optuna.TrialPruned()
    if set(per_target) != set(cohort):
        raise ValueError("Incomplete screening cohort")
    # the trial-population analysis reads these per-trial target scores and count
    trial.set_user_attr('per_target_aurocs', per_target)
    trial.set_user_attr('n_targets_evaluated', len(per_target))
    trial.set_user_attr('feature_dims', dims)
    trial.set_user_attr('trial_seed', trial_seed)
    trial.set_user_attr('n_folds_dropped', len(dropped))
    return float(np.mean(list(per_target.values())))



def study_context():
    import hashlib
    import json
    from importlib.metadata import version
    from pathlib import Path

    def digest(path):
        with path.open("rb") as f:
            return hashlib.file_digest(f, "sha256").hexdigest()

    manifest_path = Path(MANIFEST)
    manifest = json.loads(manifest_path.read_text())
    inputs = {k: v for k, v in manifest.items() if k != "studies"}

    for name, expected in inputs["files"].items():
        if digest(manifest_path.parent / name) != expected:
            raise ValueError(f"Input hash mismatch: {name}")

    root = Path(__file__).resolve().parents[1]
    sources = [Path(__file__).resolve(), root / "requirements.txt",
               *sorted((root / "src").glob("*.py"))]

    encoded = json.dumps(inputs, sort_keys=True, separators=(",", ":"),
                         allow_nan=False).encode()

    return dict(
        input_manifest_sha256_without_studies=hashlib.sha256(encoded).hexdigest(),
        source_sha256={str(p.relative_to(root)): digest(p) for p in sources},
        python=list(sys.version_info[:3]),
        libraries={name: version(name) for name in (
            "numpy", "pandas", "scipy", "scikit-learn", "xgboost",
            "optuna", "torch", "rdkit", "joblib"
        )}
    )


def run_search(args):
    from optuna.samplers import TPESampler, PartialFixedSampler
    from optuna.pruners import MedianPruner
    from optuna.trial import TrialState

    if (args.n_trials, args.n_random, args.screening_targets,
            args.prune_warmup) != (N_TRIALS, N_RANDOM, N_SCREENING, PRUNE_WARMUP):
        raise ValueError("Noncanonical HPO specification")
    if os.path.abspath(args.storage_dir) != os.path.abspath(STUDY_DIR):
        raise ValueError("Noncanonical HPO study directory")
    if os.path.exists(args.storage_dir):
        raise FileExistsError(args.storage_dir)

    import json
    with open(MANIFEST) as f:
        if "studies" in json.load(f):
            raise ValueError("HPO studies are already recorded in the manifest")
    verify_level_inputs()
    c, df, y, targets = load_corpus()
    full = [t for t in c["cohort"] if usable(t, c)]
    cohort = screening_cohort(full, args.screening_targets)
    context = study_context()

    if not torch.cuda.is_available():
        raise RuntimeError("HPO requires CUDA")
    device = torch.device("cuda:0")
    os.makedirs(args.storage_dir, exist_ok=False)

    budget = args.n_trials - args.n_random
    schedule = [HEADS[i % len(HEADS)] for i in range(budget)]

    space = dict(
        screening=dict(
            active=True, n_targets=len(cohort), full_cohort_n=len(full),
            selected_targets=cohort, canonical_seed=CANONICAL[0],
            rule="Uniform sample without replacement from sorted eligible targets"
        ),
        trial_budget=dict(
            study_seeds=list(STUDY), n_trials=args.n_trials,
            n_random=args.n_random
        ),
        # what two searched names denote, recorded with the study so neither is
        # read as more than it is
        features=dict(
            fragment_blocks="fragment_mode selects among three 512-bit Morgan "
                            "r2 blocks built from the BRICS cuts of the "
                            "molecule: its fragments are ranked by heavy-atom "
                            "count and each block is seeded from the atoms of "
                            "one rank, the largest, the second largest and the "
                            "union of the remainder, with every environment "
                            "expanded on the intact molecule so that bits cross "
                            "a cut boundary. They are fingerprint contexts over "
                            "ranked fragments, not a warhead, linker and "
                            "E3-ligand decomposition: nothing here identifies "
                            "which fragment is which",
            e3_head="the scalar_e3_gate head applies one scalar sigmoid gate "
                    "per row, the scaled dot product of the molecular query and "
                    "the E3 key, scaling the projected E3 vector before the "
                    "output layer. It is a scalar gate and not token-level "
                    "attention: there are no positions to attend over")
    )

    for seed in STUDY:
        startup = TPESampler(
            seed=seed * 1000, n_startup_trials=args.n_random
        )
        exploit = TPESampler(seed=seed * 1000, n_startup_trials=0)
        pruner = MedianPruner(
            n_startup_trials=args.n_random,
            n_warmup_steps=args.prune_warmup
        )
        db = os.path.join(args.storage_dir, f"hpo_v2_seed{seed}.db")
        study = optuna.create_study(
            study_name=f"hpo_v2_seed{seed}",
            storage=f"sqlite:///{db}",
            direction="maximize", sampler=startup, pruner=pruner
        )
        study.set_user_attr("search_space", space)
        study.set_user_attr("run_record", dict(
            context=context,
            budget=dict(
                n_trials=args.n_trials, n_random=args.n_random,
                n_exploitation=budget
            ),
            sampler=dict(
                startup="TPESampler",
                exploitation="PartialFixedSampler over TPESampler",
                n_startup_trials=args.n_random
            ),
            pruner=dict(
                name="MedianPruner",
                n_warmup_steps=args.prune_warmup,
                scope="Running mean screening AUROC"
            ),
            concurrency=dict(n_workers=1, threads_per_trial=NJOBS),
            hardware=dict(
                gpu=torch.cuda.get_device_name(0),
                torch=str(torch.__version__), cuda=torch.version.cuda
            )
        ))

        for i in range(args.n_trials):
            random = i < args.n_random
            head = None if random else schedule[i - args.n_random]
            study.sampler = (
                startup if random else
                PartialFixedSampler({"head_type": head}, exploit)
            )
            trial = study.ask()
            trial.set_user_attr("phase", "random" if random else "exploit")
            if head is not None:
                trial.set_user_attr("exploit_head", head)
            try:
                value = evaluate_trial(
                    trial, seed * 1000 + trial.number, device,
                    c, df, y, targets, cohort, n_workers=NJOBS
                )
            except optuna.TrialPruned:
                study.tell(trial, state=TrialState.PRUNED)
            except BaseException:
                study.tell(trial, state=TrialState.FAIL)
                raise
            else:
                study.tell(trial, value)

            print(f"study {seed} trial {i+1}/{args.n_trials}", flush=True)

        print(f"study {seed}: best AUROC {study.best_value:.6f}", flush=True)

    freeze_studies(args.storage_dir)


def study_files():
    return tuple(f"hpo_v2_seed{seed}.db" for seed in STUDY)


def freeze_studies(directory):
    """Validate and freeze both completed studies."""
    import hashlib
    import json
    import tempfile

    for seed in STUDY:
        read_study(seed, directory)

    digests = {}
    for name in study_files():
        with open(os.path.join(directory, name), "rb") as f:
            digests[name] = hashlib.file_digest(f, "sha256").hexdigest()

    with open(MANIFEST) as f:
        manifest = json.load(f)

    if "studies" in manifest:
        if manifest["studies"] != digests:
            raise ValueError("Frozen HPO studies changed")
        return

    manifest["studies"] = digests

    with tempfile.NamedTemporaryFile(
        mode="w", dir=os.path.dirname(os.path.abspath(MANIFEST)),
        prefix=".hpo-manifest-", delete=False
    ) as f:
        tmp = f.name
        f.write(json.dumps(manifest, indent=2) + "\n")
        f.flush()
        os.fsync(f.fileno())

    os.replace(tmp, MANIFEST)
    print(f"Froze {len(digests)} HPO studies in {MANIFEST}.", flush=True)


def read_study(seed, directory=STUDY_DIR):
    from collections import Counter
    from optuna.trial import TrialState

    db = os.path.join(directory, f"hpo_v2_seed{seed}.db")
    if not os.path.isfile(db):
        raise FileNotFoundError(db)
    study = optuna.load_study(
        study_name=f"hpo_v2_seed{seed}", storage=f"sqlite:///{db}"
    )
    record = study.user_attrs["run_record"]
    if record["context"] != study_context():
        raise ValueError(f"{db}: incompatible HPO provenance")

    if record["budget"] != dict(
        n_trials=N_TRIALS, n_random=N_RANDOM,
        n_exploitation=N_TRIALS-N_RANDOM
    ):
        raise ValueError(f"{db}: incompatible HPO budget")

    trials = study.trials
    if len(trials) != N_TRIALS:
        raise ValueError(f"{db}: incomplete trial budget")
    phases = Counter(t.user_attrs["phase"] for t in trials)
    if phases != {"random": N_RANDOM, "exploit": N_TRIALS-N_RANDOM}:
        raise ValueError(f"{db}: incorrect phase counts")

    expected = Counter(
        HEADS[i % len(HEADS)] for i in range(N_TRIALS-N_RANDOM)
    )
    actual = Counter(
        t.user_attrs["exploit_head"]
        for t in trials if t.user_attrs["phase"] == "exploit"
    )
    if actual != expected:
        raise ValueError(f"{db}: incorrect exploitation allocation")

    c = load()
    full = [t for t in c["cohort"] if usable(t, c)]
    screening = study.user_attrs["search_space"]["screening"]
    selected = screening["selected_targets"]

    if (selected != screening_cohort(full)
            or screening["n_targets"] != N_SCREENING
            or screening["full_cohort_n"] != len(full)
            or screening["canonical_seed"] != CANONICAL[0]
            or screening["active"] is not True):
        raise ValueError(f"{db}: invalid screening cohort")

    targets = set(selected)

    for i, t in enumerate(trials):
        random = i < N_RANDOM
        phase = "random" if random else "exploit"
        if (t.number != i
                or t.user_attrs["phase"] != phase
                or t.user_attrs["trial_seed"] != seed * 1000 + i):
            raise ValueError(f"{db}: invalid trial sequence {i}")

        if not random:
            head = HEADS[(i-N_RANDOM) % len(HEADS)]
            if (t.user_attrs["exploit_head"] != head
                    or t.params["head_type"] != head):
                raise ValueError(f"{db}: invalid exploitation head {i}")
        if t.state not in (TrialState.COMPLETE, TrialState.PRUNED):
            raise ValueError(f"{db}: unfinished or failed trial {t.number}")
        if random and t.state != TrialState.COMPLETE:
            raise ValueError(f"{db}: noncomplete random trial {t.number}")
        if t.state == TrialState.COMPLETE:
            if not np.isfinite(t.value):
                raise ValueError(f"{db}: nonfinite objective")
            scores = t.user_attrs["per_target_aurocs"]
            if set(scores) != targets:
                raise ValueError(f"{db}: incomplete trial {t.number}")
            values = np.asarray(list(scores.values()), dtype=float)
            if (not np.isfinite(values).all()
                    or np.any((values < 0) | (values > 1))
                    or not np.isclose(t.value, values.mean(), rtol=0, atol=1e-12)
                    or t.user_attrs["n_targets_evaluated"] != len(targets)
                    or t.user_attrs["n_folds_dropped"] != 0):
                raise ValueError(f"{db}: invalid trial objective {t.number}")
    return study


def add_search_args(ap):
    ap.add_argument("--n-trials", type=int, default=N_TRIALS)
    ap.add_argument("--n-random", type=int, default=N_RANDOM)
    ap.add_argument("--screening-targets", type=int, default=N_SCREENING)
    ap.add_argument("--prune-warmup", type=int, default=PRUNE_WARMUP)
    ap.add_argument("--storage-dir", default=STUDY_DIR)
    return ap


def main():
    run_search(add_search_args(argparse.ArgumentParser()).parse_args())


if __name__ == "__main__":
    main()
