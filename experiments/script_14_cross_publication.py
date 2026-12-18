#!/usr/bin/env python
"""Within-target cross-publication cascade at the canonical seeds.

For each held-out (target, paper) fold in data/cross_lab_folds.json, three arms
on the same held-out rows:
  cross_publication  train = all rows except the held-out paper
  loto               train = all rows except the held-out target entirely
  random             test  = a same-size random sample of that target's rows
Random minus cross_publication bounds the cross-publication shift. Target-
clustered bootstrap intervals accompany the point estimates. Absent the fold
file a named error is raised. Written to results/cross_publication.json.
"""
import json, os, sys, time, zlib
import numpy as np, pandas as pd
sys.path.insert(0, '.')
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import roc_auc_score
from src.seeds import CANONICAL
from src.data_utils import compute_morgan
from src.engine import versions, N_ESTIMATORS, MIN_SAMPLES_LEAF, CLASS_WEIGHT

ARMS = ('random', 'cross_publication', 'loto')
RF = dict(n_estimators=N_ESTIMATORS, min_samples_leaf=MIN_SAMPLES_LEAF, max_features='sqrt',
          class_weight=CLASS_WEIGHT, n_jobs=6)
FOLD_FILE = 'data/cross_lab_folds.json'
OUT = 'results/cross_publication.json'
N_BOOTSTRAP = 5000
# the bootstrap resamples the target clusters; its RNG is a fixed design
# constant, not the run-seed list
BOOTSTRAP_SEED = 42


def auc(X, y, tr, te, seed):
    if len(np.unique(y[te])) < 2 or len(np.unique(y[tr])) < 2:
        return None
    clf = RandomForestClassifier(random_state=seed, **RF).fit(X[tr], y[tr])
    return float(roc_auc_score(y[te], clf.predict_proba(X[te])[:, 1]))


def run_seed(X, y, tg, folds, seed):
    allidx = np.arange(len(y))
    out = {}
    for tgt, spec in folds.items():
        if tgt == '_meta':
            continue
        tmask = tg == spec['target_uniprot']
        trows = allidx[tmask]
        for pap in spec['papers']:
            key = f"{tgt}|{pap['doi']}"
            te = np.asarray(pap['test_indices'])
            # RNG keyed on seed and fold so the random comparison sample is
            # deterministic per fold
            rng = np.random.RandomState(
                (seed * 1000003 + zlib.crc32(key.encode())) % (2 ** 31 - 1))
            rec = {'cross_publication': auc(X, y, np.setdiff1d(allidx, te), te, seed),
                   'loto': auc(X, y, allidx[~tmask], te, seed)}
            pos, neg = trows[y[trows] == 1], trows[y[trows] == 0]
            npos = int((y[te] == 1).sum()); nneg = int(len(te) - npos)
            npos = min(max(npos, 1), max(len(pos) - 1, 0))
            nneg = min(max(nneg, 1), max(len(neg) - 1, 0))
            if npos >= 1 and nneg >= 1 and npos + nneg < len(trows):
                ter = np.concatenate([rng.choice(pos, npos, replace=False),
                                      rng.choice(neg, nneg, replace=False)])
                rec['random'] = auc(X, y, np.setdiff1d(allidx, ter), ter, seed)
            else:
                rec['random'] = None
            out[key] = rec
    return out


def main():
    if not os.path.exists(FOLD_FILE):
        raise FileNotFoundError(
            f'{FOLD_FILE} is absent. Rebuild it with '
            f'`python experiments/script_01_build_folds.py cross_lab` (needs '
            f'data/row_provenance.csv), or restore the released fold file.')
    df = pd.read_csv('data/protac_bench.csv')
    y = df.label.values
    tg = df.target_uniprot.astype(str).values
    X = compute_morgan(df.smiles.tolist())
    folds = json.load(open(FOLD_FILE))
    t0 = time.time()
    per_seed = {s: run_seed(X, y, tg, folds, s) for s in CANONICAL}

    common = None
    dropped = {}  # folds where some arm was single-class, per seed
    for s, f in per_seed.items():
        ok = {k for k, v in f.items() if all(isinstance(v.get(a), float) for a in ARMS)}
        dropped[str(s)] = sorted(set(f) - ok)
        common = ok if common is None else (common & ok)
    common = sorted(common)
    clusters = {}
    for k in common:
        clusters.setdefault(k.split('|')[0], []).append(k)
    targets = sorted(clusters)

    cube = {s: {t: {a: float(np.mean([per_seed[s][k][a] for k in ks]))
                    for a in ARMS} for t, ks in clusters.items()}
            for s in per_seed}

    def macro(tgs):
        return {a: float(np.mean([np.mean([cube[s][t][a] for t in tgs])
                                  for s in cube])) for a in ARMS}

    point = macro(targets)
    rng = np.random.RandomState(BOOTSTRAP_SEED)
    bnd, con = [], []
    for _ in range(N_BOOTSTRAP):
        samp = list(rng.choice(targets, len(targets), replace=True))
        m = macro(samp)
        bnd.append(m['random'] - m['cross_publication'])
        con.append(m['cross_publication'] - m['loto'])

    res = dict(
        arms={a: round(point[a], 4) for a in ARMS},
        bound=dict(point=round(point['random'] - point['cross_publication'], 4),
                   ci95=[round(float(np.percentile(bnd, 2.5)), 4),
                         round(float(np.percentile(bnd, 97.5)), 4)]),
        crosspub_minus_loto=dict(
            point=round(point['cross_publication'] - point['loto'], 4),
            ci95=[round(float(np.percentile(con, 2.5)), 4),
                  round(float(np.percentile(con, 97.5)), 4)]),
        n_folds_dropped={s: len(v) for s, v in dropped.items()},
        folds_dropped={s: v for s, v in dropped.items() if v},
        _meta=dict(seeds=list(CANONICAL), n_targets=len(targets),
                   n_paired_folds=len(common), n_bootstrap=N_BOOTSTRAP,
                   bootstrap_seed=BOOTSTRAP_SEED,
                   rf={k: v for k, v in RF.items() if k != 'n_jobs'},
                   fold_source=FOLD_FILE,
                   elapsed_min=round((time.time() - t0) / 60, 1), **versions()))
    json.dump(res, open(OUT, 'w'), indent=1)
    print('wrote', OUT, res['arms'], file=sys.stderr)


if __name__ == '__main__':
    main()
