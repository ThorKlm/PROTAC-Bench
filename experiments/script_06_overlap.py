#!/usr/bin/env python
"""Novel and seen decomposition of the retained arm from its stored predictions.

Each test compound is labelled seen if its SMILES occurs verbatim in training,
novel otherwise; per-target AUROC is computed within each subset and macro-
averaged. Written to results/overlap.json.
"""
import json, sys
import numpy as np
sys.path.insert(0, '.')
from sklearn.metrics import roc_auc_score
from src.cohort import load, train_mask

MIN_SUBSET_ROWS = 5


def main():
    out, pr = 'results/overlap.json', 'results/retained_predictions.json'
    P = json.load(open(pr))
    c = load()
    tg, smi = c["tg"], c["smi"]
    meta = json.load(open("results/retained.json"))["_meta"]
    rows = {'novel': {}, 'seen': {}}
    for sd, byt in P.items():
        for t, rec in byt.items():
            te = tg == t
            tr = train_mask(
                te, c,
                constituent=meta["constituent_excluded"],
                dedup=meta["smiles_dedup"]
            )
            train = set(smi[tr])
            # the stored rows are read through their pb_index, not through the
            # order of the arrays: the key is required to be this fold's rows as
            # a set, and every value below is indexed through it, so a reordered
            # artefact gives identical values and a wrong key is refused
            idx = np.asarray(rec['pb_index'], int)
            if not np.array_equal(np.sort(idx), np.flatnonzero(te)):
                raise ValueError(f"Prediction row key differs: {sd}/{t}")
            seen = np.fromiter((x in train for x in smi[idx]), bool, len(idx))
            y, q = np.asarray(rec['y']), np.asarray(rec['p'])
            if not np.array_equal(y, c["y"][idx]):
                raise ValueError(f"Prediction labels differ: {sd}/{t}")
            if q.shape != y.shape or not np.isfinite(q).all():
                raise ValueError(f"Invalid predictions: {sd}/{t}")
            for k, m in (('novel', ~seen), ('seen', seen)):
                if m.sum() >= MIN_SUBSET_ROWS and len(np.unique(y[m])) > 1:
                    rows[k].setdefault(sd, {})[t] = float(roc_auc_score(y[m], q[m]))
    res = {'_meta': dict(meta, source=pr,
                         min_subset_rows=MIN_SUBSET_ROWS)}
    for k in ('novel', 'seen'):
        tgs = sorted({t for by in rows[k].values() for t in by})
        if not tgs:
            res[k] = dict(macro=None, seed_sd=None, n_folds=0,
                          per_seed_macro={}, per_target={})
            continue
        if set(rows[k]) != set(P):
            raise ValueError(f"{k}: seed coverage mismatch")
        if any(set(by) != set(tgs) for by in rows[k].values()):
            raise ValueError(f"{k}: target coverage mismatch")
        per = {sd: float(np.mean([by[t] for t in tgs]))
               for sd, by in rows[k].items()}
        res[k] = dict(
            macro=float(np.mean(list(per.values()))),
            seed_sd=float(np.std(list(per.values()), ddof=1)),
            n_folds=len(tgs),
            per_seed_macro=per,
            per_target={
                t: float(np.mean([by[t] for by in rows[k].values()]))
                for t in tgs
            })
    json.dump(res, open(out, 'w'), indent=1)
    print('wrote', out, file=sys.stderr)


if __name__ == '__main__':
    main()
