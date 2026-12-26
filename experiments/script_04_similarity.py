#!/usr/bin/env python
"""Maximum Tanimoto to the nearest training compound, by split protocol.

One value per test compound under random cross-validation, scaffold
cross-validation and leave-one-target-out, summarised as a distribution plus a
histogram and written to results/similarity.json. The same per-compound values
are also swept across similarity ceilings into results/similarity_sweep.json.
"""
import json, sys
import numpy as np, pandas as pd
sys.path.insert(0, '.')
from sklearn.model_selection import StratifiedKFold
from rdkit import Chem, DataStructs
from rdkit.Chem import AllChem
from src.evaluation import scaffold_folds
from src.engine import provenance
from src.data_utils import MORGAN_BITS, MORGAN_RADIUS
from src.seeds import CANONICAL

NBINS = 100
# the Tanimoto distribution is descriptive and uses a single cross-validation
# split; its seed is a fixed design constant, not the run-seed list
CV_SEED = CANONICAL[0]
# similarity ceilings swept for the resolution panel: a 0.1 grid, refined at 0.95
# and 0.99 because the near-duplicate mass sits between 0.9 and 1.0, with 0.9 and
# 1.0 the single steps the distribution already reports (frac_ge_090, frac_eq_1)
THRESHOLDS = (0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 0.95, 0.99, 1.0)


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
                frac_eq_1=round(float((a == 1.0).mean()), 4),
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
    bad = [i for i, m in enumerate(mols) if m is None]
    if bad:
        raise ValueError(f"Invalid molecules: {bad}")
    fps = [AllChem.GetMorganFingerprintAsBitVect(m, radius, nBits=nbits)
           for m in mols]
    n, y = len(fps), np.asarray(y)
    smi = [str(x) for x in smiles]

    def nn(test_idx, train_idx):
        train = [fps[i] for i in train_idx]
        if not train:
            raise ValueError('empty training set')
        return [max(DataStructs.BulkTanimotoSimilarity(fps[i], train))
                for i in test_idx]

    def complement(test_idx):
        held = set(test_idx)
        return [i for i in range(n) if i not in held]

    def drop(test_idx, train_idx):
        if not dedup:
            return train_idx
        held = {smi[i] for i in test_idx}
        return [i for i in train_idx if smi[i] not in held]

    primary = {i for t, spec in loto_folds.items() if not t.startswith('_')
               and spec['usable'] for i in spec['test_indices']}

    def collect(folds):
        all_values, matched, seen = [], [], set()
        for te, tr in folds:
            te = list(te)
            if set(te) & seen:
                raise ValueError("Repeated test indices")
            seen.update(te)
            values = nn(te, tr)
            all_values.extend(values)
            matched.extend(v for i, v in zip(te, values) if i in primary)
        if len(matched) != len(primary) or not primary <= seen:
            raise ValueError("Similarity cohort mismatch")
        return all_values, matched

    rf = StratifiedKFold(n_splits=n_folds, shuffle=True, random_state=seed)
    sf, _ = scaffold_folds(smiles, n_folds)
    lf = []
    for tgt, spec in loto_folds.items():
        if tgt.startswith('_'):
            continue
        te = spec['test_indices']
        tr = complement(te)
        if dedup:
            ex = set(spec['train_excluded_indices'])
            tr = [i for i in tr if i not in ex]
        lf.append((te, tr))
    partitions = {
        'random_cv': [(te, drop(te, tr)) for tr, te in rf.split(np.zeros((n, 1)), y)],
        'scaffold_cv': [(te, drop(te, complement(te))) for te in sf],
        'loto': lf,
    }
    out, matched = {}, {}
    for key, splits in partitions.items():
        out[key], matched[key] = collect(splits)
    return out, matched


def main():
    out = 'results/similarity.json'
    df = pd.read_csv('data/protac_bench.csv')
    folds = json.load(open('data/loto_primary_folds.json'))
    res, swept, primary = {}, {}, {}
    for dedup, tag in ((False, 'retained'), (True, 'dedup')):
        r, matched = tanimoto_nn_by_protocol(df.smiles.tolist(), df.label.values, folds,
                                    n_folds=5, seed=CV_SEED, dedup=dedup)
        for proto, vals in r.items():
            res[f'{proto}_{tag}'] = summarise(vals)
            swept[f'{proto}_{tag}'] = sweep(vals)
            primary[f'{proto}_{tag}'] = dict(**summarise(matched[proto]),
                                              values=matched[proto])
        print(f'similarity {tag} done', file=sys.stderr)
    pv = provenance()
    meta = dict(cv_seed=CV_SEED, n_rows=int(len(df)), nbins=NBINS,
                loto_folds=len([k for k in folds if not k.startswith('_')]),
                source_folds='data/loto_primary_folds.json',
                **{k: pv[k] for k in ('git_commit', 'python', 'numpy', 'sklearn')})
    targets = sorted(t for t, spec in folds.items()
                     if not t.startswith('_') and spec['usable'])
    res['primary_cohort'] = dict(targets=targets, n_targets=len(targets),
                                 cv_seed=CV_SEED, series=primary)
    res['_meta'] = meta
    json.dump(res, open(out, 'w'), indent=1)
    print('wrote', out, file=sys.stderr)
    swept['_meta'] = dict(meta, thresholds=list(THRESHOLDS))
    json.dump(swept, open('results/similarity_sweep.json', 'w'), indent=1)
    print('wrote results/similarity_sweep.json', file=sys.stderr)


if __name__ == '__main__':
    main()
