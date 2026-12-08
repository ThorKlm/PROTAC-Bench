#!/usr/bin/env python
"""Paired contrasts over the target cohort, computed once from the arm
artefacts. Three products: results/contrasts.json (the ladder deltas against the
reference cell, the factorial marginals, and the few-shot deltas against k=0,
each a two-sided Wilcoxon signed-rank test on the per-target AUROCs);
results/multiplicity.json (the declared family of paired tests under Benjamini-
Hochberg FDR); and results/equivalence.json (the architecture-panel absence
claim as interval-based equivalence verdicts against a declared margin).
No model is fit; everything is recomputed from stored per-target AUROCs.
"""
import json, glob, os, sys
import numpy as np
sys.path.insert(0, '.')
from scipy.stats import wilcoxon, norm
from src.engine import versions

R = 'results'

# multiplicity: the false-discovery rate is the right control for a family of
# exploratory contrasts where some true effects are expected
MULT_LEVEL = 0.05
MULT_CITE = ('Benjamini & Hochberg, Controlling the False Discovery Rate, '
             'JRSS-B 1995, doi:10.1111/j.2517-6161.1995.tb02031.x')

# equivalence: the panel's absence claim judged against a declared smallest
# effect of interest, 0.02 AUROC being the smallest difference that would alter a
# practical held-out-target screening decision
REFERENCE = 'cell_1000'
PANEL = ('xgb_morgan', 'knn_morgan', 'chemberta', 'morgan_esm', 'gin', 'bond_mpnn')
SESOI_AUROC = 0.02
TOST_ALPHA = 0.05  # one-sided alpha of each TOST test (the 90% interval); a design constant
TOST_POWER = 0.80  # target power for the powered equivalence sample size; a design constant
EQ_BOOTSTRAP = 10000
EQ_SEED = 42  # a fixed design constant, not the run-seed list
EQ_CITE = ('Lakens 2017 doi:10.1177/1948550617697177; Lakens, Scheel & Isager '
           '2018 doi:10.1177/2515245918770963; Altman & Bland BMJ 1995 '
           'doi:10.1136/bmj.311.7003.485')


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


def bh(pvals):
    """Benjamini-Hochberg adjusted q-values, in input order."""
    p = np.asarray(pvals, float); m = len(p)
    order = np.argsort(p); ranks = np.empty(m, int); ranks[order] = np.arange(1, m + 1)
    q = p * m / ranks
    qs = np.minimum.accumulate((q[order])[::-1])[::-1]  # enforce monotonicity
    out = np.empty(m); out[order] = np.clip(qs, 0, 1)
    return out.tolist()


def multiplicity(ct):
    """The declared family of paired tests, unadjusted and FDR-adjusted. Reads
    the ladder and few-shot p-values from the in-memory contrasts and the non-
    kinase p-values from results/nonkinase.json."""
    nk = _load('nonkinase')
    fam = []
    for nm in ('cell_1100', 'cell_1110', 'cell_1111'):
        fam.append((f'ladder:{nm}_vs_C0', ct['ladder'][nm].get('wilcoxon_p_vs_C0')))
    fs = ct['fewshot']
    for k in ('1', '3', '5', '10'):
        fam.append((f'fewshot:k{k}_vs_k0', fs['vs_k0'][k].get('wilcoxon_p_vs_k0')))
    for k in ('1', '3', '5', '10'):
        fam.append((f'fewshot:k{k}_random_vs_band', fs['random'][k].get('wilcoxon_p_vs_band')))
    for k in ('1', '3', '5', '10'):
        fam.append((f'fewshot:k{k}_random_vs_k0', fs['random'][k].get('wilcoxon_p_vs_k0')))
    for cond, c in nk['conditions'].items():
        fam.append((f'nonkinase:{cond}_full_vs_morgan', c.get('wilcoxon_p')))
    defined = [(nm, p) for nm, p in fam if p is not None]
    qmap = {nm: q for (nm, _), q in zip(defined, bh([p for _, p in defined]))}
    rows = []
    for nm, p in fam:
        if p is None:
            rows.append(dict(comparison=nm, raw_p=None, q_value=None,
                             undefined='Wilcoxon p undefined (all paired deltas zero)'))
        else:
            rows.append(dict(comparison=nm, raw_p=round(float(p), 6),
                             q_value=round(float(qmap[nm]), 6),
                             significant_unadjusted=bool(p < MULT_LEVEL),
                             significant_adjusted=bool(qmap[nm] < MULT_LEVEL)))
    return dict(procedure='Benjamini-Hochberg FDR', level=MULT_LEVEL, citation=MULT_CITE,
                family_declared=len(fam), family_size_corrected=len(defined),
                family=rows, _meta=dict(sources=['results/contrasts.json',
                                                  'results/nonkinase.json'], **versions()))


def _eq_verdict(lo, hi, m):
    if lo > -m and hi < m: return 'equivalent'
    if lo > m or hi < -m: return 'different'
    return 'inconclusive'


def equivalence():
    """The architecture panel against the reference by an interval-based two-one-
    sided-tests rule: the 90% target-clustered bootstrap interval of the mean
    paired per-target AUROC difference placed against +/-SESOI."""
    ref = (_load(REFERENCE)).get('per_target')
    if not ref:
        raise ValueError(f'{R}/{REFERENCE}.json stores no per_target, so the '
                         f'reference for the equivalence comparison is unknown')
    rng = np.random.RandomState(EQ_SEED)
    rows = []
    for arm in PANEL:
        p = f'{R}/{arm}.json'
        pt = json.load(open(p)).get('per_target') if os.path.exists(p) else None
        if not pt:
            rows.append(dict(comparison=f'{arm}_vs_{REFERENCE}',
                             absent=f'{arm}.json is absent or stores no per_target'))
            continue
        tg = sorted(set(pt) & set(ref))
        dl = np.array([pt[t] - ref[t] for t in tg])
        boot = np.array([dl[rng.randint(0, len(dl), len(dl))].mean()
                         for _ in range(EQ_BOOTSTRAP)])
        lo, hi = float(np.percentile(boot, 5)), float(np.percentile(boot, 95))
        rows.append(dict(comparison=f'{arm}_vs_{REFERENCE}', n_targets=len(tg),
                         delta=round(float(dl.mean()), 4),
                         ci90=[round(lo, 4), round(hi, 4)],
                         verdict=_eq_verdict(lo, hi, SESOI_AUROC)))
    # panel resolution: interval width now and the target count at which the half-width equals the margin
    hws = [(r['ci90'][1] - r['ci90'][0]) / 2 for r in rows if 'ci90' in r]
    ns = [r['n_targets'] for r in rows if 'ci90' in r]
    needed = [int(np.ceil(n * (hw / SESOI_AUROC) ** 2)) for hw, n in zip(hws, ns)]
    resolution = (dict(n_comparisons=len(hws),
                       median_half_width=round(float(np.median(hws)), 4),
                       median_n_targets=int(np.median(ns)),
                       median_targets_needed=int(np.median(needed)),
                       formula='resolution target, no power term: n_needed = n*(half_width/sesoi)^2 '
                               'is the target count at which the bootstrap CI half-width equals the '
                               'sesoi (half-width ~ 1/sqrt(n))')
                  if hws else dict(absent='no resolvable panel comparison carries an interval'))
    # the properly powered equivalence sample size: the resolution target understates it by the omitted power term
    z_a, z_b = norm.ppf(1 - TOST_ALPHA), norm.ppf(1 - (1 - TOST_POWER) / 2)
    powered_needed = [int(np.ceil((z_a + z_b) ** 2 * (hw * n ** 0.5 / z_a) ** 2 / SESOI_AUROC ** 2))
                      for hw, n in zip(hws, ns)]
    powered_equivalence = (dict(name='powered TOST equivalence sample size',
                                median_targets_needed=int(np.median(powered_needed)),
                                alpha=TOST_ALPHA, power=TOST_POWER,
                                formula='n = (z_{1-alpha} + z_{1-beta/2})^2 * sigma^2 / sesoi^2',
                                assumptions='paired per-target differences approximately normal with '
                                            'true difference zero, two one-sided tests at alpha and '
                                            'power 1-beta, sigma from the half-width '
                                            '(half-width ~ z_{1-alpha}*sigma/sqrt(n))',
                                citation='Lakens 2017 doi:10.1177/1948550617697177')
                           if hws else dict(absent='no resolvable panel comparison carries an interval'))
    return dict(sesoi=SESOI_AUROC, resolution=resolution, powered_equivalence=powered_equivalence,
                sesoi_reason='smallest AUROC difference that would alter a practical '
                             'held-out-target screening decision',
                rule='90% target-clustered bootstrap interval of the mean paired '
                     'per-target AUROC difference against +/-sesoi (TOST at alpha=0.05)',
                reference=REFERENCE, n_bootstrap=EQ_BOOTSTRAP, bootstrap_seed=EQ_SEED,
                citation=EQ_CITE, comparisons=rows, _meta=dict(**versions()))


def main():
    res = dict(ladder=ladder(), factorial=factorial(), fewshot=fewshot(),
               _meta=dict(**versions()))
    for name, payload in (('contrasts', res), ('multiplicity', multiplicity(res)),
                          ('equivalence', equivalence())):
        out = f'{R}/{name}.json'
        json.dump(payload, open(out, 'w'), indent=1)
        print('wrote', out, file=sys.stderr)


if __name__ == '__main__':
    main()
