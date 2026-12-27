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
from src.data_utils import compute_morgan, MORGAN_BITS, MORGAN_RADIUS, mean_pool_embeddings
from src.engine import versions, RF as BASE_RF, NJOBS

PLM_SCALES = ('8M', '35M', '150M', '650M', '3B')
EMB_DIR = 'data/embeddings'
RF = dict(BASE_RF, n_jobs=NJOBS)
OUT = 'results/plm_scaling.json'
# the ladder's baseline is the reference arm's configuration recomputed by this
# file's own loop; the two paths are required to agree to this tolerance, which
# is loose beside the 1e-16 the multi-threaded forest's reduction order can move
REFERENCE = 'results/cell_1000.json'
AGREEMENT = 1e-4


def _require(path):
    if not os.path.exists(path):
        raise FileNotFoundError(
            f'{path} is absent; restore the digest-matching frozen input.')
    return path


def _scale_matrix(scale, c):
    P = np.load(_require(f'{EMB_DIR}/esm2_{scale.lower()}_targets.npy'))
    ids = [str(x) for x in np.load(_require(f'{EMB_DIR}/target_ids.npy'),
                                   allow_pickle=False)]
    pos = {t: i for i, t in enumerate(ids)}
    return mean_pool_embeddings(P, pos, c['tg'])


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
    # macro over the targets every seed scored, as src.engine.run aggregates
    tg = sorted(set.intersection(*[set(per_seed[str(s)]) for s in CANONICAL]))
    if len(tg) < 2:
        raise ValueError("fewer than two paired targets")
    mac = [float(np.mean([per_seed[str(s)][t] for t in tg])) for s in CANONICAL]
    pt = np.array([np.mean([per_seed[str(s)][t] for s in CANONICAL]) for t in tg])
    return dict(macro_auroc=round(float(np.mean(mac)), 4),
                seed_sd=round(float(np.std(mac, ddof=1)), 4),
                per_target_sd=round(float(pt.std(ddof=1)), 4),
                target_se=round(float(pt.std(ddof=1) / len(pt) ** 0.5), 4),
                n_targets_paired=len(tg),
                n_folds_dropped={k: len(v) for k, v in drops.items()},
                folds_dropped={k: v for k, v in drops.items() if v},
                per_seed_macro={str(s): round(m, 4) for s, m in zip(CANONICAL, mac)},
                per_target={t: float(v) for t, v in zip(tg, pt)},
                # the unrounded seed x target cells every figure above is an
                # aggregate of, so seed_sd is rebuilt exactly, not from the
                # four-decimal per_seed_macro
                per_seed=per_seed)


def main():
    c = load()
    Xm = compute_morgan(c['smi'].tolist() if hasattr(c['smi'], 'tolist') else list(c['smi']))
    t0, res = time.time(), {}
    res['morgan_only'] = _loto_macro(Xm, c)
    ref = json.load(open(REFERENCE))
    gap = abs(res['morgan_only']['macro_auroc'] - ref['macro_auroc'])
    if gap > AGREEMENT or res['morgan_only']['n_targets_paired'] != ref['n_targets_paired']:
        raise ValueError(
            f"morgan_only is {res['morgan_only']['macro_auroc']} over "
            f"{res['morgan_only']['n_targets_paired']} targets against the "
            f"reference arm's {ref['macro_auroc']} over {ref['n_targets_paired']} "
            f"in {REFERENCE}: the two code paths for one configuration disagree "
            f"beyond {AGREEMENT}, so the ladder's baseline is not the reference")
    res['morgan_only']['reference_agreement'] = dict(
        reference=REFERENCE, reference_macro_auroc=ref['macro_auroc'],
        difference=round(gap, 6), tolerance=AGREEMENT,
        note='the same configuration fitted by src.engine.run on a sparse matrix '
             'and by this file on a dense one; asserted equal within the '
             'tolerance before the ladder is written')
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
