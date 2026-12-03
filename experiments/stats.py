#!/usr/bin/env python
"""Panel statistics: the Friedman omnibus and Holm-adjusted pairwise Wilcoxon
tests over the architecture panel, the source-block activity composition, and
the source-stratified residual of the reference arm. Written to
results/stats.json.
"""
import json, os, sys
import numpy as np, pandas as pd
sys.path.insert(0, '.')
from scipy.stats import friedmanchisquare, wilcoxon
from sklearn.metrics import roc_auc_score
from src.engine import provenance
from src.seeds import CANONICAL


def _load(name):
    p = f'results/{name}.json'
    if not os.path.exists(p):
        raise FileNotFoundError(f'{p} is absent; run python reproduce.py --only {name}')
    return json.load(open(p))


def main():
    out = 'results/stats.json'
    res = {}
    heads = ('cell_1000', 'xgb_morgan', 'gin', 'dmpnn')
    ds = {h: _load(h) for h in heads}
    ds = {h: d for h, d in ds.items() if d}
    if len(ds) > 2:
        common = sorted(set.intersection(*(set(d['per_target']) for d in ds.values())))
        arr = {h: np.array([d['per_target'][t] for t in common]) for h, d in ds.items()}
        st, pv = friedmanchisquare(*arr.values())
        nm, pairs = list(arr), []
        for i in range(len(nm)):
            for j in range(i + 1, len(nm)):
                a, b = nm[i], nm[j]
                pairs.append(dict(a=a, b=b,
                                  delta=round(float((arr[b] - arr[a]).mean()), 4),
                                  p=float(wilcoxon(arr[a], arr[b]).pvalue)))
        pairs.sort(key=lambda z: z['p'])
        m, run = len(pairs), 0.0
        for i, q in enumerate(pairs):
            run = max(run, min(1.0, q['p'] * (m - i)))
            q['p_holm'] = round(run, 4)
        res['panel'] = dict(n_targets=len(common), friedman_stat=round(float(st), 4),
                            friedman_p=float(pv), n_comparisons=m, pairwise=pairs)
    # the source composition and within-source residual both split the corpus by
    # constituent source; data/protac_bench.csv carries no source column, so the
    # former row-index cut (BOUNDARY_ROW) was asserted, not derivable
    raise ValueError(
        'stats source composition: separating constituent sources requires a '
        'source column, but data/protac_bench.csv has none; the ribes/protacdb '
        'boundary is not derivable from the release and will not be asserted')


if __name__ == '__main__':
    main()
