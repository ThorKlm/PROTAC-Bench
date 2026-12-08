#!/usr/bin/env python
"""Maximum Tanimoto to the nearest training compound, by split protocol.

One value per test compound under random cross-validation, scaffold
cross-validation and leave-one-target-out, summarised as a distribution plus a
histogram and written to results/similarity.json. The same per-compound values
are also swept across similarity ceilings into results/similarity_sweep.json.
"""
import json, sys
from collections import defaultdict
import numpy as np, pandas as pd
sys.path.insert(0, '.')
from sklearn.model_selection import StratifiedKFold
from rdkit import Chem, DataStructs
from rdkit.Chem import AllChem
from src.evaluation import _get_scaffold
from src.engine import provenance
from src.data_utils import MORGAN_BITS, MORGAN_RADIUS

NBINS = 100
# the Tanimoto distribution is descriptive and uses a single cross-validation
# split; its seed is a fixed design constant, not the run-seed list
CV_SEED = 42
# similarity ceilings swept for the resolution panel; 0.9 and 1.0 are the single
# steps the distribution already reports (frac_ge_090, frac_eq_1)
THRESHOLDS = (0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 0.95, 1.0)


def summarise(vals):
    """Distribution summary plus a histogram over [0, 1]."""
    a = np.asarray(vals, float)
    counts, edges = np.histogram(a, bins=NBINS, range=(0.0, 1.0))
    q = np.percentile(a, [5, 25, 50, 75, 95])
    return dict(n=int(len(a)), mean=round(float(a.mean()), 4),
                median=round(float(q[2]), 4), q05=round(float(q[0]), 4),
                q25=round(float(q[1]), 4), q75=round(float(q[3]), 4),
                q95=round(float(q[4]), 4),
                frac_ge_090=round(float((a >= 0.9).mean()), 4),
                frac_eq_1=round(float((a >= 0.999).mean()), 4),
                hist_counts=counts.tolist(),
                hist_edges=[round(float(e), 4) for e in edges])


def sweep(vals):
    """Fraction of test compounds at or above each similarity ceiling."""
    a = np.asarray(vals, float)
    return dict(n=int(len(a)),
                frac_ge={str(t): round(float((a >= t).mean()), 4) for t in THRESHOLDS})


def tanimoto_nn_by_protocol(smiles, y, loto_folds, n_folds, seed,
                            radius=MORGAN_RADIUS, nbits=MORGAN_BITS, dedup=False):
    """Maximum Tanimoto to the nearest training compound, per split protocol.

    Random and scaffold folds are built exactly as the random-CV and released
    fold files build them. With dedup, training rows whose canonical SMILES
    occurs in the held-out fold are dropped; the LOTO arm uses the fold file's
    own train_excluded_indices when present.
    """
    mols = [Chem.MolFromSmiles(x) if isinstance(x, str) else None for x in smiles]
    fps = [AllChem.GetMorganFingerprintAsBitVect(m, radius, nBits=nbits)
           if m is not None else None for m in mols]
    n, y = len(fps), np.asarray(y)
    smi = [str(x) for x in smiles]

    def nn(test_idx, train_idx):
        train = [fps[i] for i in train_idx if fps[i] is not None]
        if not train:
            raise ValueError('empty training set')
        return [max(DataStructs.BulkTanimotoSimilarity(fps[i], train))
                for i in test_idx if fps[i] is not None]

    def complement(test_idx):
        held = set(test_idx)
        return [i for i in range(n) if i not in held]

    def drop(test_idx, train_idx):
        if not dedup:
            return train_idx
        held = {smi[i] for i in test_idx}
        return [i for i in train_idx if smi[i] not in held]

    out = {}
    vals = []
    for tr, te in StratifiedKFold(n_splits=n_folds, shuffle=True,
                                  random_state=seed).split(np.zeros((n, 1)), y):
        vals += nn(te, drop(te, tr))
    out['random_cv'] = vals

    groups = defaultdict(list)
    for i, x in enumerate(smiles):
        groups[_get_scaffold(x)].append(i)
    sizes, folds = [0] * n_folds, [[] for _ in range(n_folds)]
    for grp in sorted(groups.values(), key=len, reverse=True):
        j = int(np.argmin(sizes))
        folds[j].extend(grp)
        sizes[j] += len(grp)
    vals = []
    for j in range(n_folds):
        vals += nn(folds[j], drop(folds[j], complement(folds[j])))
    out['scaffold_cv'] = vals

    vals = []
    for tgt, spec in loto_folds.items():
        if tgt.startswith('_'):
            continue
        te = spec['test_indices']
        tr = complement(te)
        if dedup:
            ex = set(spec.get('train_excluded_indices') or [])
            tr = [i for i in tr if i not in ex] if ex else drop(te, tr)
        vals += nn(te, tr)
    out['loto'] = vals
    return out


def main():
    out = 'results/similarity.json'
    df = pd.read_csv('data/protac_bench.csv')
    folds = json.load(open('data/loto_primary_folds.json'))
    res, swept = {}, {}
    for dedup, tag in ((False, 'retained'), (True, 'dedup')):
        r = tanimoto_nn_by_protocol(df.smiles.tolist(), df.label.values, folds,
                                    n_folds=5, seed=CV_SEED, dedup=dedup)
        for proto, vals in r.items():
            res[f'{proto}_{tag}'] = summarise(vals)
            swept[f'{proto}_{tag}'] = sweep(vals)
        print(f'similarity {tag} done', file=sys.stderr)
    pv = provenance()
    meta = dict(cv_seed=CV_SEED, n_rows=int(len(df)), nbins=NBINS,
                loto_folds=len([k for k in folds if not k.startswith('_')]),
                source_folds='data/loto_primary_folds.json',
                **{k: pv[k] for k in ('git_commit', 'python', 'numpy', 'sklearn')})
    res['_meta'] = meta
    json.dump(res, open(out, 'w'), indent=1)
    print('wrote', out, file=sys.stderr)
    swept['_meta'] = dict(meta, thresholds=list(THRESHOLDS))
    json.dump(swept, open('results/similarity_sweep.json', 'w'), indent=1)
    print('wrote results/similarity_sweep.json', file=sys.stderr)


if __name__ == '__main__':
    main()
