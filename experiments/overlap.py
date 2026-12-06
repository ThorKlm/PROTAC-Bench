#!/usr/bin/env python
"""Novel and seen decomposition of the retained arm from its stored predictions.

Each test compound is labelled seen if its SMILES occurs verbatim in training,
novel otherwise; per-target AUROC is computed within each subset and macro-
averaged. Written to results/overlap.json.
"""
import json, sys
import numpy as np, pandas as pd
sys.path.insert(0, '.')
from sklearn.metrics import roc_auc_score

MIN_SUBSET_ROWS = 5


def main():
    out, pr = 'results/overlap.json', 'results/retained_65_predictions.json'
    P = json.load(open(pr))
    df = pd.read_csv('data/protac_bench.csv')
    tg = df.target_uniprot.astype(str).values
    smi = df.smiles.astype(str).values
    rows = {'novel': {}, 'seen': {}}
    for sd, byt in P.items():
        for t, rec in byt.items():
            te = tg == t
            train = set(smi[~te])
            seen = np.fromiter((x in train for x in smi[te]), bool, int(te.sum()))
            y, q = np.asarray(rec['y']), np.asarray(rec['p'])
            for k, m in (('novel', ~seen), ('seen', seen)):
                if m.sum() >= MIN_SUBSET_ROWS and len(np.unique(y[m])) > 1:
                    rows[k].setdefault(sd, {})[t] = float(roc_auc_score(y[m], q[m]))
    res = {'_meta': dict(json.load(open('results/retained_65.json'))['_meta'],
                         source=pr, min_subset_rows=MIN_SUBSET_ROWS)}
    for k in ('novel', 'seen'):
        per = {sd: float(np.mean(list(rows[k][sd].values()))) for sd in rows[k]}
        tgs = sorted({t for sd in rows[k] for t in rows[k][sd]})
        res[k] = dict(
            macro=round(float(np.mean(list(per.values()))), 4),
            seed_sd=round(float(np.std(list(per.values()), ddof=1)), 4),
            n_folds=len(tgs),
            per_seed_macro={a: round(b, 4) for a, b in per.items()},
            per_target={t: round(float(np.mean([rows[k][sd][t] for sd in rows[k]
                                                if t in rows[k][sd]])), 4) for t in tgs})
    json.dump(res, open(out, 'w'), indent=1)
    print('wrote', out, file=sys.stderr)


if __name__ == '__main__':
    main()
