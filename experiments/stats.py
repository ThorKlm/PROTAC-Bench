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

BOUNDARY_ROW = 3181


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
    df = pd.read_csv('data/protac_bench.csv')
    y, n = df.label.values, len(df)
    tg = df.target_uniprot.astype(str).values
    cut = BOUNDARY_ROW
    blocks = {'ribes': np.arange(n) < cut, 'protacdb': np.arange(n) >= cut}
    comp = {k: dict(rows=int(b.sum()), activity_rate=round(float(y[b].mean()), 4))
            for k, b in blocks.items()}
    r1, n1 = comp['ribes']['activity_rate'], comp['ribes']['rows']
    r2, n2 = comp['protacdb']['activity_rate'], comp['protacdb']['rows']
    pp = n2 * r2 / (n1 * r1 + n2 * r2)
    pn = n2 * (1 - r2) / (n1 * (1 - r1) + n2 * (1 - r2))
    res['composition'] = dict(
        blocks=comp, boundary_row=cut,
        overall_activity_rate=round(float(y.mean()), 4),
        source_only_auroc_empirical=round(float(roc_auc_score(y, blocks['protacdb'])), 4),
        source_only_auroc_closed_form=round(0.5 * (1 + pp - pn), 4))
    pr = 'results/cell_1000_predictions.json'
    if os.path.exists(pr):
        P = json.load(open(pr))
        per = {k: {} for k in blocks}
        for sd, byt in P.items():
            for t, rec in byt.items():
                te = tg == t
                yy, qq = np.asarray(rec['y']), np.asarray(rec['p'])
                for k, b in blocks.items():
                    m2 = b[te]
                    if m2.sum() >= 5 and len(np.unique(yy[m2])) > 1:
                        per[k].setdefault(sd, {})[t] = float(roc_auc_score(yy[m2], qq[m2]))
        res['within_source'] = {}
        for k in per:
            if not per[k]: continue
            ms = [float(np.mean(list(per[k][sd].values()))) for sd in per[k]]
            res['within_source'][k] = dict(
                macro=round(float(np.mean(ms)), 4),
                seed_sd=round(float(np.std(ms, ddof=1)), 4),
                n_folds=len(per[k][next(iter(per[k]))]))
    res['_meta'] = dict(seeds=list(CANONICAL), panel_heads=list(ds),
                        n_panel_targets=res.get('panel', {}).get('n_targets'),
                        n_folds=len(ds), boundary_row=cut, **provenance())
    json.dump(res, open(out, 'w'), indent=1)
    print('wrote', out, file=sys.stderr)


if __name__ == '__main__':
    main()
