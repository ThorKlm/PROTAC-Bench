"""One LOTO loop for every arm, over the cohort defined in src.cohort.

Feature blocks are assembled per fold so that nothing derived from labels or
from the held-out rows leaks across the split. The warhead transfer rate is
computed from the training rows and training labels alone. Few-shot arms move k
held-out rows into training and score the remainder, averaged over repetitions.
"""
import json, os, tempfile, time, zlib
import numpy as np
import joblib
from scipy.sparse import csr_matrix
from joblib import Parallel, delayed, parallel_config
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import roc_auc_score, average_precision_score
from src.cohort import meta, train_mask, usable_mask
from src.features import warhead_transfer_block, select_stratified
from src.data_utils import MORGAN_BITS, MORGAN_RADIUS, mean_pool_embeddings

# reference random-forest geometry, declared once and imported by every arm.
N_ESTIMATORS = 200
MIN_SAMPLES_LEAF = 3
CLASS_WEIGHT = 'balanced'
# parallelism is over folds; each forest is single-threaded
NJOBS = int(os.environ.get('PB_NJOBS', 24))
RF = dict(n_estimators=N_ESTIMATORS, min_samples_leaf=MIN_SAMPLES_LEAF,
          class_weight=CLASS_WEIGHT, n_jobs=1)
XGB = dict(n_estimators=300, max_depth=6, n_jobs=1, tree_method='hist',
           eval_metric='logloss')
# k nearest neighbours for the Tanimoto reference baseline; 5 is the legacy baseline's setting
KNN_K = 5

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
# composite targets the shared pool averaged over a subset of their accessions, per embedding kind
EMB_PARTIAL = {}
def _require_npy(path):
    """The embedding matrices are deposited; when one is absent this raises,
    naming the file and the command that rebuilds it out of band, rather than
    rebuilding it here or failing with a bare load error."""
    if not os.path.exists(path):
        model = os.path.basename(path).replace('_targets.npy', '') \
                                      .replace('_rows.npy', '')
        raise FileNotFoundError(
            f'{path} is absent. The embedding matrices are deposited; rebuild '
            f'this one with `python experiments/script_02_build_embeddings.py --model '
            f'{model}`, which downloads its checkpoint on first run.')
    return path

def embedding(kind, c):
    """Per-row embedding block. Protein vectors come from the per-target matrix
    through the row's accession, averaging the constituents of a composite key."""
    if kind in EMB: return EMB[kind]
    d = 'data/embeddings'
    if kind == 'chemberta':
        M = np.load(_require_npy(f'{d}/chemberta_rows.npy'))
    elif kind == 'esm':
        P = np.load(_require_npy(f'{d}/esm2_650m_targets.npy'))
        ids = [str(x) for x in np.load(_require_npy(f'{d}/target_ids.npy'), allow_pickle=True)]
        pos = {t: i for i, t in enumerate(ids)}
        M, EMB_PARTIAL['esm'] = mean_pool_embeddings(P, pos, c['tg'])
    else:
        raise ValueError(f'unknown embedding {kind!r}')
    if len(M) != len(c['tg']):
        raise ValueError(f'{kind} has {len(M)} rows, corpus has {len(c["tg"])}')
    EMB[kind] = M
    return M

def features(c, X, Xa, tr, te, use_morgan, use_warhead, use_admet,
             use_chemberta=False, use_esm=False, sparse=False):
    if sparse:
        return X[tr], X[te]  # morgan-only sparse blocks go straight to the forest
    ftr, fte = [], []
    if use_morgan:
        ftr.append(X[tr]); fte.append(X[te])
    if use_warhead:
        ta, tb = warhead_transfer_block(X[tr], X[te], c['y'][tr])
        ftr.append(ta); fte.append(tb)
    if use_admet:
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
                        spec.get('warhead', False), spec.get('admet', False),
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
        shots = spec.get('shots', 'band')
        if shots == 'band':
            s1 = model_for(spec, seed, rf).fit(Ftr, ytr)
            probs = s1.predict_proba(Fte)[:, 1]
        elif shots == 'random':
            probs = None
        else:
            raise ValueError(f'unknown shot selection {shots!r}')
        rng = np.random.RandomState((seed * 1000003 + zlib.crc32(t.encode())) % (2 ** 32))
        loc = np.arange(len(yte))
        au, ap, dropped_reps = [], [], 0
        for rep in range(spec.get('reps', 5)):
            shot = (select_stratified(loc, yte, k, rng, probs) if probs is not None
                    else rng.choice(loc, min(k, len(loc)), replace=False))
            rest = np.setdiff1d(loc, shot)
            if len(rest) < 3 or len(np.unique(yte[rest])) < 2:
                dropped_reps += 1
                continue
            clf = model_for(spec, seed + rep, rf).fit(
                np.vstack([Ftr, Fte[shot]]), np.concatenate([ytr, yte[shot]]))
            q = clf.predict_proba(Fte[rest])[:, 1]
            au.append(float(roc_auc_score(yte[rest], q)))
            ap.append(float(average_precision_score(yte[rest], q)))
        out.append(None if not au else
                   (float(np.mean(au)), float(np.mean(ap)), int(len(yte)), None,
                    (len(au), dropped_reps)))
    return out

def _shared(A, td, name):
    """Dump an array once and return a read-only memmap so every fold maps one shared copy."""
    p = os.path.join(td, name + '.pkl')
    joblib.dump(A, p)
    return joblib.load(p, mmap_mode='r')

def run(name, spec, c, X, Xa, seeds, cohort=None, out=None, store=True,
        folds=None, split=None, cohort_name=None):
    items = folds if folds is not None else [(t, c['tg'] == t)
                                             for t in (cohort or c['cohort'])]
    ex = spec.get('exclusions', {})
    # folds dropped before the loop for a single-class train or test split, named not just counted
    prefiltered = [nm for nm, te in items if not usable_mask(te, c, **ex)]
    items = [(nm, te) for nm, te in items if usable_mask(te, c, **ex)]
    sparse = (spec.get('model', 'rf') == 'rf' and spec.get('morgan', True)
              and not spec.get('k', 0)
              and not any(spec.get(f) for f in ('warhead', 'admet', 'chemberta', 'esm')))
    t0, per_seed, preds, drops = time.time(), {}, {}, {}
    rep_drop = {}
    with tempfile.TemporaryDirectory() as td, \
            parallel_config(backend='loky', inner_max_num_threads=1):
        Xas = _shared(Xa, td, 'Xa')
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
                d[nm] = dict(auroc=auroc, ap=ap, n=n)
                if reps is not None:
                    _, drp = reps
                    if drp: rep_drop.setdefault(str(s), {})[nm] = drp
                if store and p is not None:
                    preds.setdefault(str(s), {})[nm] = dict(
                        y=c['y'][te].tolist(), p=p.tolist())
            per_seed[str(s)] = d
            drops[str(s)] = dropped
            print(f'  {name} seed {s:2d} n={len(d)} macro '
                  f'{np.mean([v["auroc"] for v in d.values()]):.4f}', flush=True)
    mac = [float(np.mean([v['auroc'] for v in per_seed[str(s)].values()])) for s in seeds]
    aps = [float(np.mean([v['ap'] for v in per_seed[str(s)].values()])) for s in seeds]
    tg = sorted(set.intersection(*[set(per_seed[str(s)]) for s in seeds]))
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
               per_target={t: round(float(v), 4) for t, v in zip(tg, pt)},
               elapsed_min=round((time.time() - t0) / 60, 1), _meta={**meta(c, seeds, split=split, n_folds=len(items), exclusions=ex, cohort_name=cohort_name), **provenance(spec.get('nbits', MORGAN_BITS), spec.get('radius', MORGAN_RADIUS), spec)})
    if spec.get('esm'):  # composite targets the ESM pool averaged over fewer accessions than named, counted here
        embedding('esm', c)
        pp = EMB_PARTIAL.get('esm') or {}
        res['n_targets_partial_pool'], res['targets_partial_pool'] = len(pp), pp
    if spec.get('k'):  # few-shot: report the requested and dropped repetitions per seed
        res['reps_requested'] = spec.get('reps', 5)
        res['n_reps_dropped'] = {str(s): sum(rep_drop.get(str(s), {}).values()) for s in seeds}
        res['reps_dropped'] = {str(s): rep_drop[str(s)] for s in seeds if rep_drop.get(str(s))}
    if out:
        json.dump(res, open(out, 'w'), indent=1)
        if store and preds:
            json.dump(preds, open(out.replace('.json', '_predictions.json'), 'w'))
    return res
