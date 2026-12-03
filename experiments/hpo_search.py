"""HPO V2 search: the Optuna TPE search that produced the deposited studies in
data/hpo/ (hpo_v2_seed0/1/2.db).

The search space has four prediction heads (random forest, XGBoost, an MLP and a
cross-attention head), six molecular encoders, nine protein encoders, fragment
and auxiliary toggles. Each trial is scored by mean LOTO AUROC over fifteen
representative targets, with the per-trial model seed set to
``hpo_seed * 1000 + trial.number``.

Running a fresh search needs a CUDA device and the cached embedding matrices
under data/embeddings/, so the search entry point is guarded and raises
SearchUnavailableError. The feature builders (build_features) and head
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

from src.seeds import CANONICAL
from src.data_utils import compute_morgan, load_admet
from src.features import compute_transfer_rate

optuna.logging.set_verbosity(optuna.logging.WARNING)

EMB_DIR = 'data/embeddings'

# encoder -> embedding matrix file. Molecule matrices are one row per corpus row;
# protein matrices are one row per target, keyed by target_ids.npy.
MOL_FILE = {'chemberta': 'chemberta_rows.npy', 'molformer': 'molformer_rows.npy'}
PROT_FILE = {'esm2_8M': 'esm2_8m_targets.npy', 'esm2_35M': 'esm2_35m_targets.npy',
             'esm2_150M': 'esm2_150m_targets.npy', 'esm2_650M': 'esm2_650m_targets.npy',
             'esm2_3B': 'esm2_3b_targets.npy', 'prostt5': 'prostt5_targets.npy',
             'prot_t5_xl': 'prot_t5_xl_targets.npy', 'ankh_large': 'ankh_large_targets.npy'}

# fifteen representative targets spanning hard/medium/easy LOTO regimes
HPO_TARGETS_15 = [
    'P40763', 'P30530', 'Q92793/Q09472', 'P49840', 'O43924',
    'P36897', 'P43490', 'O60760', 'P36888', 'O60674',
    'Q9NWZ3', 'P24941', 'Q96SW2', 'Q92918', 'P40337',
]


class SearchUnavailableError(RuntimeError):
    """Raised when the fresh search entry point is invoked."""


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
            f'{path} is absent; build it with experiments/build_embeddings.py')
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


# feature building
def build_features(trial, df):
    """Construct the per-row feature matrix for a trial's configuration. Returns
    the matrix and a dims dict describing the mol/prot/aux block widths."""
    smiles = df['smiles'].values
    targets = df['target_uniprot'].astype(str).values
    n = len(df)

    mol_enc = trial.suggest_categorical('mol_encoder', [
        'morgan_1024_r2', 'morgan_2048_r2', 'maccs_167',
        'chemberta', 'molformer', 'rdkit_200'])
    if mol_enc == 'morgan_1024_r2':
        X_mol = _morgan(smiles, 1024)
    elif mol_enc == 'morgan_2048_r2':
        X_mol = _morgan(smiles, 2048)
    elif mol_enc == 'maccs_167':
        X_mol = _maccs(smiles)
    elif mol_enc == 'rdkit_200':
        X_mol = _rdkit_descriptors(smiles)
    else:
        X_mol = _mol_matrix(MOL_FILE[mol_enc], n)

    fragment_mode = trial.suggest_categorical('fragment_mode', [
        'none', 'warhead_only', 'linker_only', 'all_fragments'])
    if fragment_mode != 'none':
        frag = _fragment_fps(smiles)
        if fragment_mode == 'warhead_only':
            X_mol = np.hstack([X_mol, frag[:, :512]])
        elif fragment_mode == 'linker_only':
            X_mol = np.hstack([X_mol, frag[:, 1024:]])
        else:
            X_mol = np.hstack([X_mol, frag])

    prot_enc = trial.suggest_categorical('prot_encoder', [
        'none', 'esm2_8M', 'esm2_35M', 'esm2_150M', 'esm2_650M', 'esm2_3B',
        'prostt5', 'prot_t5_xl', 'ankh_large'])
    X_prot = None if prot_enc == 'none' else _prot_matrix(PROT_FILE[prot_enc], targets)

    aux = []
    use_e3 = trial.suggest_categorical('e3_onehot', [True, False])
    if use_e3:
        aux.append(_e3_onehot(df))
    use_rdkit = trial.suggest_categorical('rdkit_desc', [True, False])
    if use_rdkit and mol_enc != 'rdkit_200':
        aux.append(_rdkit_descriptors(smiles))
    use_admet = trial.suggest_categorical('admet_features', [True, False])
    if use_admet:
        aux.append(load_admet())
    use_wt = trial.suggest_categorical('warhead_transfer', [True, False])
    X_aux = np.hstack(aux) if aux else None

    parts = [X_mol]
    if X_prot is not None:
        parts.append(X_prot)
    if X_aux is not None:
        parts.append(X_aux)
    X = np.hstack(parts).astype(np.float32)

    if trial.suggest_categorical('normalize', [True, False]):
        X = StandardScaler().fit_transform(X).astype(np.float32)
        if not np.isfinite(X).all():
            raise ValueError('non-finite cells after standardisation')

    dims = dict(mol=int(X_mol.shape[1]),
                prot=int(X_prot.shape[1]) if X_prot is not None else 0,
                aux=int(X_aux.shape[1]) if X_aux is not None else 0,
                total=int(X.shape[1]), fragment_mode=fragment_mode,
                use_warhead_transfer=use_wt, use_e3_onehot=use_e3)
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


def _train_torch(model, forward_tr, forward_te, y_train, trial_seed, device, lr):
    """Shared early-stopped training loop for the torch heads."""
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    n_val = max(int(0.2 * len(y_train)), 10)
    rng = np.random.RandomState(trial_seed)
    idx = rng.permutation(len(y_train))
    val_idx, tr_idx = idx[:n_val], idx[n_val:]
    y_t = torch.from_numpy(y_train.astype(np.float32)).to(device)
    pw = float((y_train[tr_idx] == 0).sum() / max((y_train[tr_idx] == 1).sum(), 1))
    pos_w = torch.tensor([pw], device=device)
    shuffle = np.random.RandomState(trial_seed)
    best_auroc, best_state, patience = -1, None, 0
    for _ in range(100):
        model.train()
        perm = torch.from_numpy(tr_idx[shuffle.permutation(len(tr_idx))])
        for b_start in range(0, len(perm), 64):
            b = perm[b_start:b_start + 64]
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
        if patience >= 15:
            break
    if best_state:
        model.load_state_dict(best_state)
    model.eval()
    with torch.no_grad():
        return torch.sigmoid(forward_te(model)).cpu().numpy()


def train_and_predict(trial, X_train, y_train, X_test, dims, trial_seed, device):
    """Build the trial's head, train it, and return test-set probabilities."""
    head = trial.suggest_categorical('head_type', ['rf', 'xgboost', 'mlp', 'attention'])
    use_ternary = trial.suggest_categorical('ternary_attention', [True, False])

    if head == 'rf':
        n_est = trial.suggest_categorical('rf_n_estimators', [100, 200, 500])
        depth_choice = trial.suggest_categorical('rf_max_depth', ['none', '6', '10', '15'])
        max_depth = None if depth_choice == 'none' else int(depth_choice)
        min_leaf = trial.suggest_int('rf_min_samples_leaf', 2, 10)
        rf = RandomForestClassifier(
            n_estimators=n_est, max_depth=max_depth, min_samples_leaf=min_leaf,
            class_weight='balanced', random_state=trial_seed, n_jobs=-1)
        rf.fit(X_train, y_train)
        prob = rf.predict_proba(X_test)
        return prob[:, 1] if rf.classes_[1] == 1 else 1 - prob[:, 0]

    if head == 'xgboost':
        import xgboost as xgb
        max_depth = trial.suggest_int('xgb_max_depth', 3, 10)
        eta = trial.suggest_float('xgb_eta', 0.01, 0.3, log=True)
        subsample = trial.suggest_float('xgb_subsample', 0.5, 1.0)
        n_rounds = trial.suggest_categorical('xgb_n_rounds', [100, 200, 300])
        spw = float((y_train == 0).sum() / max((y_train == 1).sum(), 1))
        clf = xgb.XGBClassifier(
            n_estimators=n_rounds, max_depth=max_depth, learning_rate=eta,
            subsample=subsample, scale_pos_weight=spw, eval_metric='logloss',
            n_jobs=-1, verbosity=0, random_state=trial_seed)
        clf.fit(X_train, y_train)
        return clf.predict_proba(X_test)[:, 1]

    if head == 'mlp':
        n_layers = trial.suggest_int('mlp_layers', 1, 3)
        hidden = trial.suggest_categorical('mlp_hidden', [64, 128, 256])
        dropout = trial.suggest_float('mlp_dropout', 0.0, 0.5)
        lr = trial.suggest_float('mlp_lr', 1e-4, 1e-2, log=True)
        trial.suggest_categorical('mlp_batch_size', [32, 64, 128])
        torch.manual_seed(trial_seed)
        layers, in_d = [], X_train.shape[1]
        for i in range(n_layers):
            layers += [torch.nn.Linear(in_d if i == 0 else hidden, hidden),
                       torch.nn.ReLU(), torch.nn.Dropout(dropout)]
        layers.append(torch.nn.Linear(hidden, 1))
        model = torch.nn.Sequential(*layers).to(device)
        tr_X = torch.from_numpy(X_train.astype(np.float32)).to(device)
        te_X = torch.from_numpy(X_test.astype(np.float32)).to(device)
        return _train_torch(model, lambda m, b: m(tr_X[b]).squeeze(-1),
                            lambda m: m(te_X).squeeze(-1), y_train, trial_seed, device, lr)

    # attention head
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
        e3_tr = torch.zeros((len(X_train), e3_dim), device=device)
        e3_te = torch.zeros((len(X_test), e3_dim), device=device)
    return _train_torch(model, lambda m, b: m(mol_tr[b], e3_tr[b]),
                        lambda m: m(mol_te, e3_te), y_train, trial_seed, device, lr)


# search (guarded)
def load_corpus():
    from src.cohort import load
    c = load()
    df = c['df']
    return df, df['label'].values.astype(np.float64), \
        df['target_uniprot'].astype(str).values


def evaluate_trial(trial, trial_seed, device, df, y, targets, eligible_15):
    """Mean LOTO AUROC over the representative targets for one trial."""
    X, dims = build_features(trial, df)
    use_wt = dims.get('use_warhead_transfer', False)
    Xwh = warhead_morgan(df['smiles'].values) if use_wt else None
    aurocs, dropped = [], []
    for uid in eligible_15:
        te = targets == uid
        tr = ~te
        if len(np.unique(y[te])) < 2:
            dropped.append(uid)
            continue
        X_tr, X_te = X[tr], X[te]
        if use_wt:
            a = compute_transfer_rate(Xwh[tr], Xwh[tr], y[tr], k=10)
            b = compute_transfer_rate(Xwh[te], Xwh[tr], y[tr], k=10)
            X_tr = np.column_stack([X_tr, a])
            X_te = np.column_stack([X_te, b])
        prob = train_and_predict(trial, X_tr, y[tr], X_te, dims, trial_seed, device)
        aurocs.append(auroc_defined(y[te], prob))
    if not aurocs:
        raise ValueError(
            f'trial {trial.number}: every representative target was single-class, '
            f'{len(dropped)} folds dropped, so the objective has no value to carry')
    trial.set_user_attr('feature_dims', dims)
    trial.set_user_attr('trial_seed', trial_seed)
    trial.set_user_attr('n_folds_dropped', len(dropped))
    trial.set_user_attr('folds_dropped', dropped)
    return float(np.mean(aurocs))


def run_search(args):
    from optuna.samplers import TPESampler
    df, y, targets = load_corpus()
    eligible = set(targets)
    eligible_15 = [t for t in HPO_TARGETS_15 if t in eligible]
    device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')
    storage = f'sqlite:///data/hpo/hpo_v2_seed{args.hpo_seed}.db'
    sampler = TPESampler(n_startup_trials=args.n_random, seed=args.hpo_seed)
    study = optuna.create_study(study_name=f'hpo_v2_seed{args.hpo_seed}',
                                storage=storage, sampler=sampler,
                                direction='maximize', load_if_exists=True)
    remaining = max(0, args.n_trials - len(study.trials))

    def objective(trial):
        return evaluate_trial(trial, args.hpo_seed * 1000 + trial.number,
                              device, df, y, targets, eligible_15)

    t0 = time.time()
    study.optimize(objective, n_trials=remaining)
    print(f'seed {args.hpo_seed}: {len(study.trials)} trials, best '
          f'{study.best_value:.4f}, {time.time() - t0:.0f}s', file=sys.stderr)


def main():
    ap = argparse.ArgumentParser(description='HPO V2 search (disabled by default)')
    # names the study and fixes the TPE sampler; a per-search design constant,
    # not the evaluation run-seed list
    ap.add_argument('--hpo-seed', type=int, default=0)
    ap.add_argument('--n-trials', type=int, default=1000)
    ap.add_argument('--n-random', type=int, default=500)
    ap.parse_args()
    raise SearchUnavailableError(
        'A fresh HPO search needs a CUDA device and the cached embedding matrices '
        'under data/embeddings/, and is not part of the default reproduction '
        'suite. The deposited studies data/hpo/hpo_v2_seed{0,1,2}.db are the '
        'search output; validate them with experiments/hpo_validate.py and '
        'analyse them with experiments/hpo_trials.py and experiments/hpo_fanova.py.')


if __name__ == '__main__':
    main()
