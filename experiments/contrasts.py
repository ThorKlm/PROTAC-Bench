#!/usr/bin/env python
"""Paired contrasts over the target cohort, computed once from the arm
artefacts and written to results/contrasts.json: the ladder deltas against the
reference cell, the factorial marginals, the few-shot deltas against k=0, and
the learned-representation deltas against the fingerprint reference. Each delta
is a two-sided Wilcoxon signed-rank test on the per-target AUROCs.
"""
import json, glob, os, sys
import numpy as np
sys.path.insert(0, '.')
from scipy.stats import wilcoxon
from src.engine import versions

R = 'results'


def _load(name):
    p = f'{R}/{name}.json'
    if not os.path.exists(p):
        raise FileNotFoundError(f'{p} is absent; run python reproduce.py --only {name}')
    return json.load(open(p))


def paired(a, b):
    t = sorted(set(a) & set(b))
    dl = np.array([b[x] for x in t]) - np.array([a[x] for x in t])
    p = float(wilcoxon(dl)[1]) if np.any(dl != 0) else None  # undefined if every delta is zero
    return t, dl, p


def _undef(dl, p):
    """Reason a Wilcoxon p is undefined (every paired delta zero), else None."""
    return None if p is not None else f'all {len(dl)} paired deltas are zero'


def contrast(ref, cur, label):
    t, dl, p = paired(ref, cur)
    row = {'n_paired': len(t), 'n_nonzero_deltas': int(np.count_nonzero(dl)),
           f'delta_vs_{label}': round(float(dl.mean()), 4),
           f'wilcoxon_p_vs_{label}': p,
           'improved': int((dl > 0).sum()),
           'moved_gt_0.05': int((np.abs(dl) > 0.05).sum()),
           'max_gain': round(float(dl.max()), 4),
           'max_loss': round(float(dl.min()), 4)}
    if p is None: row[f'wilcoxon_p_vs_{label}_undefined'] = _undef(dl, p)
    return row


def ladder():
    names = ['cell_1000', 'cell_1100', 'cell_1110', 'cell_1111']
    ds = {nm: _load(nm) for nm in names}
    ref = ds['cell_1000']['per_target']
    out, prev = {}, ref
    for nm in names[1:]:
        pt = ds[nm]['per_target']
        row = contrast(ref, pt, 'C0')
        shared = sorted(set(pt) & set(prev))
        row['step_vs_previous'] = round(
            float(np.mean([pt[x] - prev[x] for x in shared])), 4)
        out[nm] = row
        prev = pt
    return out


def factorial():
    cells = {}
    for p in sorted(glob.glob(f'{R}/cell_[01][01][01][01].json')):
        d = json.load(open(p))
        cells[d['arm'].split('_')[-1]] = d
    out = {}
    for i, fac in enumerate('MWAK'):
        pairs = [(a, b) for a in cells for b in cells
                 if a[i] == '1' and b[i] == '0'
                 and a[:i] + a[i + 1:] == b[:i] + b[i + 1:]]
        if pairs:
            out[fac] = dict(
                marginal=round(float(np.mean(
                    [cells[a]['macro_auroc'] - cells[b]['macro_auroc']
                     for a, b in pairs])), 4),
                n_contrasts=len(pairs))
    return out


def fewshot():
    base = _load('cell_1110')['per_target']
    out = {'vs_k0': {}, 'random': {}}
    for k, f in ((1, 'fewshot_k1'), (3, 'fewshot_k3'), (5, 'cell_1111'),
                 (10, 'fewshot_k10')):
        d = _load(f)
        t, dl, p = paired(base, d['per_target'])
        row = dict(delta_vs_k0=round(float(dl.mean()), 4), wilcoxon_p_vs_k0=p,
                   improved=int((dl > 0).sum()), n_paired=len(t),
                   n_nonzero_deltas=int(np.count_nonzero(dl)))
        if p is None: row['wilcoxon_p_vs_k0_undefined'] = _undef(dl, p)
        out['vs_k0'][str(k)] = row
    for k, bn in ((1, 'fewshot_k1'), (3, 'fewshot_k3'), (5, 'cell_1111'),
                  (10, 'fewshot_k10')):
        d, b = _load(f'fewshot_k{k}_random'), _load(bn)
        row = {}
        if b:
            t, dl, p = paired(b['per_target'], d['per_target'])
            row.update(delta_vs_band=round(float(dl.mean()), 4),
                       wilcoxon_p_vs_band=p, n_paired=len(t),
                       n_nonzero_deltas_band=int(np.count_nonzero(dl)))
            if p is None: row['wilcoxon_p_vs_band_undefined'] = _undef(dl, p)
        t0, dl0, p0 = paired(base, d['per_target'])
        row.update(delta_vs_k0=round(float(dl0.mean()), 4), wilcoxon_p_vs_k0=p0,
                   n_nonzero_deltas_k0=int(np.count_nonzero(dl0)))
        if p0 is None: row['wilcoxon_p_vs_k0_undefined'] = _undef(dl0, p0)
        out['random'][str(k)] = row
    return out


def representation():
    names = ('cell_1000', 'chemberta', 'morgan_chemberta', 'morgan_esm',
             'morgan_chemberta_esm', 'chemberta_p64', 'morgan_chemberta_p64',
             'morgan_esm_p64', 'morgan_chemberta_esm_p64')
    ds = [(nm, _load(nm)) for nm in names]
    ds = [(nm, d) for nm, d in ds if d]
    out, ref = {}, None
    for nm, d in ds:
        if ref is None:
            ref = d['per_target']
        else:
            t, dl, p = paired(ref, d['per_target'])
            out[nm] = dict(delta_vs_cell_1000=round(float(dl.mean()), 4),
                           wilcoxon_p=p, n_paired=len(t),
                           n_nonzero_deltas=int(np.count_nonzero(dl)))
            if p is None: out[nm]['wilcoxon_p_undefined'] = _undef(dl, p)
    return out


def main():
    out = f'{R}/contrasts.json'
    res = dict(ladder=ladder(), factorial=factorial(), fewshot=fewshot(),
               representation=representation(), _meta=dict(**versions()))
    json.dump(res, open(out, 'w'), indent=1)
    print('wrote', out, file=sys.stderr)


if __name__ == '__main__':
    main()
