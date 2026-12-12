#!/usr/bin/env python
"""ESM-2 scaling ladder: Morgan fingerprints concatenated with protein
embeddings at five ESM-2 scales, evaluated under leave-one-target-out at the
canonical seeds. The embeddings are read from data/embeddings/; a missing scale
matrix raises a named error. No ESM-2 inference is run here. Written to
results/plm_scaling.json.
"""
import json, os, sys, time
import numpy as np
sys.path.insert(0, '.')
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import roc_auc_score
from src.seeds import CANONICAL
from src.cohort import load, masks
from src.data_utils import compute_morgan, MORGAN_BITS, MORGAN_RADIUS
from src.engine import versions, N_ESTIMATORS, MIN_SAMPLES_LEAF, CLASS_WEIGHT

PLM_SCALES = ('8M', '35M', '150M', '650M', '3B')
EMB_DIR = 'data/embeddings'
RF = dict(n_estimators=N_ESTIMATORS, min_samples_leaf=MIN_SAMPLES_LEAF,
          class_weight=CLASS_WEIGHT, n_jobs=-1)
OUT = 'results/plm_scaling.json'


def _require(path):
    if not os.path.exists(path):
        raise FileNotFoundError(
            f'{path} is absent. The ESM-2 scaling ladder needs the protein '
            f'embedding matrix for every scale {PLM_SCALES}; build them with '
            f'`python experiments/script_02_build_embeddings.py` (only the 650M matrix is '
            f'built by default) or restore the matrices.')
    return path


def _scale_matrix(scale, c):
    P = np.load(_require(f'{EMB_DIR}/esm2_{scale.lower()}_targets.npy'))
    ids = [str(x) for x in np.load(_require(f'{EMB_DIR}/target_ids.npy'),
                                   allow_pickle=True)]
    pos = {t: i for i, t in enumerate(ids)}
    M = np.zeros((len(c['tg']), P.shape[1]), dtype=np.float32)
    for i, t in enumerate(c['tg']):
        js = [pos[u] for u in str(t).split('/') if u in pos]
        if not js:
            raise KeyError(f'no protein embedding for {t!r}')
        M[i] = P[js].mean(axis=0)
    return M


def _loto_macro(X, c):
    per_seed, drops = {}, {}
    for s in CANONICAL:
        d, dropped = {}, []
        for t in c['cohort']:
            tr, te = masks(t, c)
            if len(np.unique(c['y'][te])) < 2:
                dropped.append(t)
                continue
            clf = RandomForestClassifier(random_state=s, **RF).fit(X[tr], c['y'][tr])
            p = clf.predict_proba(X[te])[:, 1]
            d[t] = float(roc_auc_score(c['y'][te], p))
        per_seed[str(s)] = d
        drops[str(s)] = dropped
    mac = [float(np.mean(list(per_seed[str(s)].values()))) for s in CANONICAL]
    tg = sorted(set.intersection(*[set(per_seed[str(s)]) for s in CANONICAL]))
    return dict(macro_auroc=round(float(np.mean(mac)), 4),
                seed_sd=round(float(np.std(mac, ddof=1)), 4),
                n_targets=len(tg), n_targets_paired=len(tg),
                n_folds_dropped={k: len(v) for k, v in drops.items()},
                folds_dropped={k: v for k, v in drops.items() if v},
                per_seed_macro={str(s): round(m, 4) for s, m in zip(CANONICAL, mac)})


def main():
    c = load()
    Xm = compute_morgan(c['smi'].tolist() if hasattr(c['smi'], 'tolist') else list(c['smi']))
    t0, res = time.time(), {}
    res['morgan_only'] = _loto_macro(Xm, c)
    for scale in PLM_SCALES:
        M = _scale_matrix(scale, c)
        res[f'esm2_{scale}'] = dict(_loto_macro(np.hstack([Xm, M]), c),
                                    emb_dim=int(M.shape[1]))
    res['_meta'] = dict(seeds=list(CANONICAL), rf=RF, scales=list(PLM_SCALES),
                        morgan_bits=MORGAN_BITS, radius=MORGAN_RADIUS,
                        elapsed_min=round((time.time() - t0) / 60, 1), **versions())
    json.dump(res, open(OUT, 'w'), indent=2)
    print('wrote', OUT, file=sys.stderr)


if __name__ == '__main__':
    main()
