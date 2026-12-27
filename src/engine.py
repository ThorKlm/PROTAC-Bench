"""One LOTO loop for every arm, over the cohort defined in src.cohort.

Feature blocks are assembled per fold so that nothing derived from labels or
from the held-out rows leaks across the split. The activity transfer rate is
computed from the training rows and training labels alone. Few-shot arms move k
held-out rows into training and score the remainder, averaged over repetitions.
"""
import hashlib, json, os, tempfile, time, zlib
import numpy as np
import joblib
from scipy.sparse import csr_matrix
from joblib import Parallel, delayed, parallel_config
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import roc_auc_score, average_precision_score
from src.cohort import meta, train_mask, usable_mask
from src.features import activity_transfer_block, select_stratified
from src.data_utils import MORGAN_BITS, MORGAN_RADIUS, mean_pool_embeddings

# reference random-forest geometry, declared once and imported by every arm.
N_ESTIMATORS = 200
MIN_SAMPLES_LEAF = 3
CLASS_WEIGHT = 'balanced'
MAX_FEATURES = 'sqrt'  # pinned; the sklearn default is version-dependent
# parallelism is over folds; each forest is single-threaded
NJOBS = int(os.environ.get("PB_NJOBS", "24"))
if NJOBS < 1:
    raise ValueError("PB_NJOBS must be positive")
RF = dict(n_estimators=N_ESTIMATORS, min_samples_leaf=MIN_SAMPLES_LEAF,
          max_features=MAX_FEATURES, class_weight=CLASS_WEIGHT, n_jobs=1)
XGB = dict(n_estimators=300, max_depth=6, n_jobs=1, tree_method='hist',
           eval_metric='logloss')
# k nearest neighbours for the Tanimoto reference baseline; 5 is the legacy baseline's setting
KNN_K = 5

def validate_spec(spec):
    features = {"morgan", "transfer", "admet_ai", "chemberta", "esm"}
    allowed = features | {
        "model", "rf", "xgb", "exclusions",
        "k", "reps", "shots", "radius", "nbits"
    }

    if not isinstance(spec, dict):
        raise TypeError("Specification must be a dict")
    unknown = set(spec) - allowed
    if unknown:
        raise ValueError(f"Unknown specification keys: {unknown}")

    for key in features & set(spec):
        if type(spec[key]) is not bool:
            raise ValueError(f"{key} must be boolean")
    if not any(spec.get(key, key == "morgan") for key in features):
        raise ValueError("No feature block selected")

    model = spec.get("model", "rf")
    if model not in ("rf", "xgb", "knn"):
        raise ValueError(f"Unknown model: {model}")

    overrides = {
        "rf": set(RF) - {"n_jobs"},
        "xgb": {"n_estimators", "max_depth", "learning_rate", "subsample"}
    }
    for key, keys in overrides.items():
        if key in spec:
            if key != model or not isinstance(spec[key], dict):
                raise ValueError(f"Inapplicable model overrides: {key}")
            if set(spec[key]) - keys:
                raise ValueError(f"Unknown {key} parameters: {set(spec[key]) - keys}")

    # forest override values, held to the constraints scikit-learn 1.9.1 declares
    # for RandomForestClassifier, so an invalid one is refused here by name and
    # not inside a worker process at the first fit. Booleans are not integers.
    q = spec.get("rf", {})
    integer = lambda v: type(v) is int and v >= 1
    if "n_estimators" in q and not integer(q["n_estimators"]):
        raise ValueError(f"Invalid forest n_estimators: {q['n_estimators']!r}")
    if "min_samples_leaf" in q and not (
        integer(q["min_samples_leaf"])
        or type(q["min_samples_leaf"]) is float and 0 < q["min_samples_leaf"] < 1
    ):
        raise ValueError(f"Invalid forest min_samples_leaf: {q['min_samples_leaf']!r}")
    if "max_features" in q and not (
        q["max_features"] is None
        or type(q["max_features"]) is str and q["max_features"] in ("sqrt", "log2")
        or integer(q["max_features"])
        or type(q["max_features"]) is float and 0 < q["max_features"] <= 1
    ):
        raise ValueError(f"Invalid forest max_features: {q['max_features']!r}")
    if "class_weight" in q:
        w = q["class_weight"]
        # a weight mapping must name both classes of the binary label; the list
        # form is for multi-output targets, which no arm has
        if not (
            w is None
            or type(w) is str and w in ("balanced", "balanced_subsample")
            or type(w) is dict and set(w) == {0, 1} and all(
                type(k) is int and type(v) in (int, float) and 0 < v < float("inf")
                for k, v in w.items())
        ):
            raise ValueError(f"Invalid forest class_weight: {w!r}")

    ex = spec.get("exclusions", {})
    if not isinstance(ex, dict) or set(ex) - {"constituent", "dedup", "family"}:
        raise ValueError("Invalid exclusions")
    if any(type(v) is not bool for v in ex.values()):
        raise ValueError("Exclusion flags must be boolean")

    for key, minimum in (("k", 0), ("reps", 1), ("radius", 0), ("nbits", 1)):
        if key in spec and (type(spec[key]) is not int or spec[key] < minimum):
            raise ValueError(f"Invalid {key}: {spec[key]}")

    if "shots" in spec:
        if not spec.get("k") or spec["shots"] not in ("band", "random"):
            raise ValueError("Invalid shot selection")

    if {"radius", "nbits"} & set(spec):
        if not (spec.get("morgan", True) or spec.get("transfer", False)):
            raise ValueError("Morgan geometry without a Morgan feature block")

    if model == "knn" and (
        not spec.get("morgan", True)
        or any(spec.get(f, False) for f in features - {"morgan"})
    ):
        raise ValueError("Tanimoto kNN requires Morgan-only features")

    if model == "xgb":
        q = spec.get("xgb", {})
        for key in ("n_estimators", "max_depth"):
            if key in q and (type(q[key]) is not int or q[key] < 1):
                raise ValueError(f"Invalid XGBoost {key}")
        for key in ("learning_rate", "subsample"):
            if key in q and (
                type(q[key]) not in (int, float) or not 0 < q[key] <= 1
            ):
                raise ValueError(f"Invalid XGBoost {key}")


def cell_seed(seed, rep):
    """The random state of one (seed, repetition) few-shot cell, derived as
    arm_seed derives an arm's: the first four bytes, big-endian, of the SHA-256
    digest of the UTF-8 string '<seed>:<rep>'. seed + rep would give one state to
    several cells of the grid."""
    return int.from_bytes(
        hashlib.sha256(f'{seed}:{rep}'.encode()).digest()[:4], 'big')


def model_for(spec, seed, rf):
    """Estimator for one fit. The forest is the default; another head is
    selected by spec['model']. XGBoost is unweighted."""
    name = spec.get('model', 'rf')
    if name == 'rf':
        return RandomForestClassifier(random_state=seed, **rf)
    if name == 'xgb':
        from xgboost import XGBClassifier
        q = dict(XGB); q.update(spec.get('xgb', {}))
        return XGBClassifier(random_state=seed, **q)
    if name == 'knn':
        from sklearn.neighbors import KNeighborsClassifier  # jaccard on bit vectors = Tanimoto
        return KNeighborsClassifier(n_neighbors=KNN_K, metric='jaccard',
                                    algorithm='brute', n_jobs=1)
    raise ValueError(f'unknown model {name!r}')

def git_commit():
    """Short HEAD commit, or an explicit recorded absence with its reason when
    there is no git checkout (an archive release) or no git binary, so the run
    proceeds and every artefact says why the commit is unknown."""
    import subprocess
    try:
        r = subprocess.run(['git', 'rev-parse', '--short', 'HEAD'],
                           capture_output=True, text=True)
    except FileNotFoundError:
        return 'unknown: git binary not found'
    return r.stdout.strip() if r.returncode == 0 else 'unknown: not a git checkout'

def versions():
    """Commit and library versions recorded beside every artefact."""
    import sys, numpy, sklearn
    return dict(git_commit=git_commit(), python=sys.version.split()[0],
                numpy=numpy.__version__, sklearn=sklearn.__version__)

def provenance(bits=MORGAN_BITS, radius=MORGAN_RADIUS, spec=None):
    # recorded per artefact beside the seeds
    sp = spec or {}
    name = sp.get('model', 'rf')
    eff = ({**RF, **sp.get('rf', {})} if name == 'rf'
           else {**XGB, **sp.get('xgb', {})} if name == 'xgb'
           else dict(n_neighbors=KNN_K, metric='jaccard') if name == 'knn'
           else dict(sp.get('graph', {})))
    return dict(model=name,
                model_params={k: x for k, x in eff.items() if k != 'n_jobs'},
                morgan_bits=bits, radius=radius, **versions())

EMB = {}
def _require_npy(path):
    """The embedding matrices are deposited; when one is absent this raises,
    naming the file and the command that rebuilds it out of band, rather than
    rebuilding it here or failing with a bare load error."""
    if not os.path.exists(path):
        raise FileNotFoundError(
            f'{path} is absent; restore the digest-matching frozen input')
    return path

def embedding(kind, c):
    """Per-row embedding block. Protein vectors come from the per-target matrix
    through the row's accession, averaging the constituents of a composite key."""
    d = 'data/embeddings'
    if kind in EMB:
        M = EMB[kind]  # the row count is checked below, on the cached matrix too
    elif kind == 'chemberta':
        M = np.load(_require_npy(f'{d}/chemberta_rows.npy'))
    elif kind == 'esm':
        P = np.load(_require_npy(f'{d}/esm2_650m_targets.npy'))
        ids = [str(x) for x in np.load(_require_npy(f'{d}/target_ids.npy'), allow_pickle=False)]
        pos = {t: i for i, t in enumerate(ids)}
        M = mean_pool_embeddings(P, pos, c['tg'])
    else:
        raise ValueError(f'unknown embedding {kind!r}')
    if len(M) != len(c['tg']):
        raise ValueError(f'{kind} has {len(M)} rows, corpus has {len(c["tg"])}')
    EMB[kind] = M
    return M

def features(c, X, Xa, tr, te, use_morgan, use_transfer, use_admet_ai,
             use_chemberta=False, use_esm=False, sparse=False):
    if sparse:
        return X[tr], X[te]  # morgan-only sparse blocks go straight to the forest
    ftr, fte = [], []
    if use_morgan:
        ftr.append(X[tr]); fte.append(X[te])
    if use_transfer:
        ta, tb = activity_transfer_block(X[tr], X[te], c['y'][tr], c['smi'][tr], c['smi'][te])
        ftr.append(ta); fte.append(tb)
    if use_admet_ai:
        ftr.append(Xa[tr]); fte.append(Xa[te])
    for kind, use in (('chemberta', use_chemberta), ('esm', use_esm)):
        if use:
            M = embedding(kind, c)
            ftr.append(M[tr]); fte.append(M[te])
    return np.column_stack(ftr), np.column_stack(fte)

def fold(c, X, Xa, item, seeds, spec, sparse=False):
    """All seeds for one fold; features are built once and reused across seeds.
    Few-shot arms use a stage-1 model for shot selection by predicted-probability
    band, then one AUROC per repetition averaged over repetitions. The selection
    RNG is keyed on seed and target so it does not depend on iteration order."""
    t, te = item
    tr = train_mask(te, c, **spec.get('exclusions', {}))
    Ftr, Fte = features(c, X, Xa, tr, te, spec.get('morgan', True),
                        spec.get('transfer', False), spec.get('admet_ai', False),
                        spec.get('chemberta', False), spec.get('esm', False),
                        sparse)
    ytr0, yte = c['y'][tr], c['y'][te]
    rf = dict(RF); rf.update(spec.get('rf', {}))
    k = spec.get('k', 0)
    out = []
    for seed in seeds:
        ytr = ytr0
        if not k:
            clf = model_for(spec, seed, rf).fit(Ftr, ytr)
            p = clf.predict_proba(Fte)[:, 1]
            out.append((float(roc_auc_score(yte, p)),
                        float(average_precision_score(yte, p)),
                        int(len(yte)), p, None))
            continue
        shots = spec.get("shots", "band")
        if shots not in ("band", "random"):
            raise ValueError(f"Unknown shot selection: {shots}")
        s1 = model_for(spec, seed, rf).fit(Ftr, ytr)
        zero = s1.predict_proba(Fte)[:, 1]
        rng = np.random.RandomState((seed * 1000003 + zlib.crc32(t.encode())) % (2 ** 32))
        loc = np.arange(len(yte))
        pb = np.flatnonzero(te)
        au, ap, za, zp, nq, dropped_reps = [], [], [], [], [], 0
        selected = []
        for rep in range(spec.get('reps', 5)):
            shot = (select_stratified(loc, k, rng, zero) if shots == "band"
                    else rng.choice(loc, k, replace=False))
            rest = loc[~np.isin(c['smi'][te], c['smi'][te][shot])]
            # the identity of the shots, recorded before the repetition is scored
            # or dropped, so the query attrition is auditable from the artefact
            selected.append(dict(
                rep=rep, pb_index=pb[shot].tolist(),
                n_shot_compounds=len(set(c['smi'][te][shot])),
                n_query_rows=int(len(rest)), scored=bool(
                    len(rest) >= 3 and len(np.unique(yte[rest])) > 1)))
            if len(rest) < 3 or len(np.unique(yte[rest])) < 2:
                dropped_reps += 1
                continue
            clf = model_for(spec, cell_seed(seed, rep), rf).fit(
                np.vstack([Ftr, Fte[shot]]), np.concatenate([ytr, yte[shot]]))
            q = clf.predict_proba(Fte[rest])[:, 1]
            au.append(float(roc_auc_score(yte[rest], q)))
            ap.append(float(average_precision_score(yte[rest], q)))
            za.append(float(roc_auc_score(yte[rest], zero[rest])))
            zp.append(float(average_precision_score(yte[rest], zero[rest])))
            nq.append(len(rest))
        out.append((
            float(np.mean(au)) if au else None,
            float(np.mean(ap)) if ap else None,
            float(np.mean(nq)) if nq else 0,
            None,
            (len(au), dropped_reps,
             float(np.mean(za)) if za else None,
             float(np.mean(zp)) if zp else None, selected)
        ))
    return out

def _shared(A, td, name):
    """Dump an array once and return a read-only memmap so every fold maps one shared copy."""
    p = os.path.join(td, name + '.pkl')
    joblib.dump(A, p)
    return joblib.load(p, mmap_mode='r')

def run(name, spec, c, X, Xa, seeds, cohort=None, out=None, store=True,
        folds=None, split=None, cohort_name=None):
    validate_spec(spec)
    if X.shape != (len(c["y"]), spec.get("nbits", MORGAN_BITS)):
        raise ValueError("Morgan matrix does not match declared geometry")
    if spec.get("admet_ai", False):
        if Xa is None or Xa.shape != (len(c["y"]), 6):
            raise ValueError("Invalid ADMET-AI matrix")
        if not np.isfinite(Xa).all():
            raise ValueError("Nonfinite ADMET-AI values")
    items = folds if folds is not None else [(t, c['tg'] == t)
                                             for t in (c['cohort'] if cohort is None else cohort)]
    ex = spec.get('exclusions', {})
    # folds dropped before the loop for a single-class train or test split, named not just counted
    prefiltered = [nm for nm, te in items if not usable_mask(te, c, **ex)]
    items = [(nm, te) for nm, te in items if usable_mask(te, c, **ex)]
    if not items:
        raise ValueError("No usable evaluation folds")
    sparse = (spec.get('model', 'rf') == 'rf' and spec.get('morgan', True)
              and not spec.get('k', 0)
              and not any(spec.get(f) for f in ('transfer', 'admet_ai', 'chemberta', 'esm')))
    t0, per_seed, preds, drops = time.time(), {}, {}, {}
    rep_drop, shot_rows = {}, {}
    with tempfile.TemporaryDirectory() as td, \
            parallel_config(backend='loky', inner_max_num_threads=1):
        Xas = _shared(Xa, td, 'Xa') if spec.get('admet_ai') else None
        Xs = csr_matrix(X) if sparse else _shared(X, td, 'X')
        res = Parallel(n_jobs=NJOBS)(
            delayed(fold)(c, Xs, Xas, it, seeds, spec, sparse) for it in items)
        for si, s in enumerate(seeds):
            d, dropped = {}, []
            for (nm, te), rl in zip(items, res):
                r = rl[si]
                if r is None:
                    dropped.append(nm)
                    continue
                auroc, ap, n, p, reps = r
                if reps is not None:
                    valid, drp, za, zp, selected = reps
                    shot_rows.setdefault(str(s), {})[nm] = selected
                    if drp:
                        rep_drop.setdefault(str(s), {})[nm] = drp
                if auroc is None:
                    dropped.append(nm)
                    continue
                d[nm] = dict(auroc=auroc, ap=ap, n=n)
                if reps is not None:
                    d[nm].update(
                        zero_shot_auroc=za,
                        zero_shot_ap=zp,
                        valid_reps=valid
                    )
                if store and p is not None:
                    # pb_index keys every stored row to its corpus record, so a
                    # prediction is traceable without assuming array order
                    preds.setdefault(str(s), {})[nm] = dict(
                        pb_index=np.flatnonzero(te).tolist(),
                        y=c['y'][te].tolist(), p=p.tolist())
            per_seed[str(s)] = d
            drops[str(s)] = dropped
            print(f'  {name} seed {s:2d} n={len(d)} macro '
                  f'{np.mean([v["auroc"] for v in d.values()]):.4f}', flush=True)
    tg = sorted(set.intersection(*[set(per_seed[str(s)]) for s in seeds]))
    if len(tg) < 2:
        raise ValueError(f"{name}: fewer than two paired targets")
    mac = [float(np.mean([per_seed[str(s)][t]['auroc'] for t in tg])) for s in seeds]
    aps = [float(np.mean([per_seed[str(s)][t]['ap'] for t in tg])) for s in seeds]
    pt = np.array([np.mean([per_seed[str(s)][t]['auroc'] for s in seeds]) for t in tg])
    res = dict(arm=name, spec=spec, macro_auroc=round(float(np.mean(mac)), 4),
               seed_sd=round(float(np.std(mac, ddof=1)), 4) if len(mac) > 1 else None,
               mean_ap=round(float(np.mean(aps)), 4),
               ap_seed_sd=round(float(np.std(aps, ddof=1)), 4) if len(aps) > 1 else None,
               per_target_sd=round(float(pt.std(ddof=1)), 4),
               target_se=round(float(pt.std(ddof=1) / len(pt) ** 0.5), 4),
               n_targets_paired=len(tg),
               n_folds_dropped={k: len(v) for k, v in drops.items()},
               folds_dropped={k: v for k, v in drops.items() if v},
               n_folds_prefiltered=len(prefiltered), folds_prefiltered=prefiltered,
               per_seed_macro={str(s): round(m, 4) for s, m in zip(seeds, mac)},
               per_target={t: float(v) for t, v in zip(tg, pt)},  # the paired tests read these
               elapsed_min=round((time.time() - t0) / 60, 1), _meta={**meta(c, seeds, split=split, n_folds=len(items), exclusions=ex, cohort_name=cohort_name), **provenance(spec.get('nbits', MORGAN_BITS), spec.get('radius', MORGAN_RADIUS), spec)})
    res["per_seed"] = per_seed
    if spec.get('k'):  # few-shot: report the requested and dropped repetitions per seed
        res['matched_zero_shot_per_target'] = {
            t: float(np.mean([per_seed[str(s)][t]["zero_shot_auroc"]
                              for s in seeds]))
            for t in tg
        }
        res['matched_gain_per_target'] = {
            t: res["per_target"][t] - res["matched_zero_shot_per_target"][t]
            for t in tg
        }
        res['reps_requested'] = spec.get('reps', 5)
        res['cell_random_state'] = ("sha256('<seed>:<rep>'), first four bytes "
                                    "big-endian: one random state per (seed, "
                                    "repetition) cell, distinct across the grid")
        if spec.get('transfer'):
            res['transfer_block_estimand'] = (
                "the activity transfer block is built once per fold from the "
                "training rows and training labels, before the k shot rows are "
                "moved into training, and is not rebuilt after: a shot label "
                "enters the adapted model through the classifier's fit alone "
                "and never through the transfer feature of a query row, whose "
                "neighbour pool stays the zero-shot training set. The estimand "
                "is therefore adaptation of the head at a feature map fixed by "
                "the zero-shot split, declared here rather than left to be read "
                "off the order of the calls")
        res['shot_rows'] = shot_rows
        res['shot_rows_key'] = (
            'seed -> fold -> one record per repetition, in repetition order: '
            'pb_index, the 0-based rows of data/protac_bench.csv moved into '
            'training, in selection order; n_shot_compounds, the distinct '
            'canonical SMILES among them; n_query_rows, the rows of the fold left '
            'after every row sharing a shot compound is removed; and scored, '
            'false for a repetition the arm dropped, whose counts are in '
            'n_reps_dropped. Recorded for every fold the arm attempted, including '
            'the folds under folds_dropped')
        res['n_reps_dropped'] = {str(s): sum(rep_drop.get(str(s), {}).values()) for s in seeds}
        res['reps_dropped'] = {str(s): rep_drop[str(s)] for s in seeds if rep_drop.get(str(s))}
    if out:
        if store and preds:
            res['stored_predictions'] = dict(
                file=os.path.basename(out).replace('.json', '_predictions.json'),
                structure='seed -> fold -> {pb_index, y, p}, the three lists '
                          'aligned element by element',
                row_key='pb_index: the 0-based row position of the row in '
                        'data/protac_bench.csv, which is the pb_index of '
                        'data/row_provenance.csv, data/row_endpoints.csv and '
                        'data/primary_row_ids.csv, so a stored prediction is '
                        'keyed to a corpus record rather than to array order',
                order='ascending pb_index within a fold')
        json.dump(res, open(out, 'w'), indent=1)
        if store and preds:
            json.dump(preds, open(out.replace('.json', '_predictions.json'), 'w'))
    return res
