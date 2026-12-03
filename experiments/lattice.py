#!/usr/bin/env python
"""Protocol choices as a 2x2x2 lattice over aggregation, deduplication and
split. Each factor is reported at both levels of the other two. Reads
results/protocols.json and the stored reference predictions; writes
results/lattice.json.
"""
import json, sys
import numpy as np
sys.path.insert(0, '.')
from sklearn.metrics import roc_auc_score
from src.engine import versions


def main():
    out = 'results/lattice.json'
    pr = json.load(open('results/protocols.json'))
    cohort = {k for k in json.load(open('data/loto_primary_folds.json'))
              if not k.startswith('_')}
    cells = {}
    for dd, k in (('dedup', 'random_dedup'), ('retained', 'random_retained')):
        a = pr['aggregate'][k]
        cells[f'random|{dd}'] = dict(pooled=a['pooled_mean'], macro=a['macro_mean'],
                                     n_targets=a['n_targets_macro'])
    for dd, nm in (('dedup', 'cell_1000'), ('retained', 'retained_65')):
        P = json.load(open(f'results/{nm}_predictions.json'))
        po, ma, nt = [], [], 0
        for sd, byt in P.items():
            yy, pp, pt = [], [], {}
            for t, rec in byt.items():
                if t not in cohort: continue
                y_, q_ = np.asarray(rec['y']), np.asarray(rec['p'])
                yy.append(y_); pp.append(q_)
                if len(np.unique(y_)) > 1:
                    pt[t] = float(roc_auc_score(y_, q_))
            po.append(float(roc_auc_score(np.concatenate(yy), np.concatenate(pp))))
            ma.append(float(np.mean(list(pt.values()))))
            nt = len(pt)
        cells[f'cold|{dd}'] = dict(pooled=round(float(np.mean(po)), 4),
                                   macro=round(float(np.mean(ma)), 4), n_targets=nt)
    eff = {}
    eff['aggregation_pooled_minus_macro'] = {
        k: round(c['pooled'] - c['macro'], 4) for k, c in cells.items()}
    eff['deduplication_retained_minus_dedup'] = {
        f'{sp}|{ag}': round(cells[f'{sp}|retained'][ag] - cells[f'{sp}|dedup'][ag], 4)
        for sp in ('random', 'cold') for ag in ('pooled', 'macro')}
    eff['split_random_minus_cold'] = {
        f'{dd}|{ag}': round(cells[f'random|{dd}'][ag] - cells[f'cold|{dd}'][ag], 4)
        for dd in ('retained', 'dedup') for ag in ('pooled', 'macro')}
    json.dump(dict(cells=cells, effects=eff,
                   _meta=dict(head='rf', seeds=pr['_meta']['seeds'], **versions())),
              open(out, 'w'), indent=1)
    print('wrote', out, file=sys.stderr)


if __name__ == '__main__':
    main()
