#!/usr/bin/env python
"""LOTO with compound-disjoint inner calibration.

Every curve here describes one fitted model per (seed, fold): the reference
forest fitted on the fit part of the fold's training rows, the calibrators
fitted on the held-back part. The raw curve is that model's own, not the
reference arm's, and the artefact says so under fitted_model.
"""
import json, sys, os
import numpy as np
from scipy.optimize import minimize_scalar
from sklearn.linear_model import LogisticRegression
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src.engine import versions, model_for, RF
from src.cohort import load, masks, usable, meta
from src.data_utils import compute_morgan
from src.seeds import CANONICAL
from sklearn.model_selection import StratifiedGroupKFold

EPS = 1e-6
SRC = "data/protac_bench.csv"
OUT = "results/calibration.json"
# the inner split: a probability calibrator must be fitted on predictions the
# model did not train on, so one part of the fold's training rows is held back
# for the calibrators and the forest is fitted on the rest. The reference arm
# (results/cell_1000.json) fits on all of them, so the model described here is
# not that arm's model -- stated under fitted_model in the artefact.
INNER_SPLITS = 5
# Platt scaling is an L2-penalised logistic regression; scikit-learn's default
# inverse penalty strength is passed explicitly so the regularisation the
# calibrator carries is declared rather than inherited
PLATT_C = 1.0

def logit(p): p = np.clip(p, EPS, 1 - EPS); return np.log(p / (1 - p))
def sig(z): return 1.0 / (1.0 + np.exp(-z))

def ece(p, y, bins=10):
    rows = reliability(p, y, bins)
    return float(sum(
        r["n"] / len(y) * abs(r["obs"] - r["mean_p"])
        for r in rows if r["n"]
    ))

def reliability(p, y, nb=10):
    """Per-bin prediction and observed frequency."""
    p, y = np.asarray(p), np.asarray(y)
    if p.shape != y.shape or not len(y) or not np.isfinite(p).all():
        raise ValueError("Invalid calibration inputs")
    if np.any((p < 0) | (p > 1)):
        raise ValueError("Probabilities outside [0, 1]")
    edge, out = np.linspace(0, 1, nb + 1), []
    for j, (lo, hi) in enumerate(zip(edge[:-1], edge[1:])):
        m = (p >= lo) & (p <= hi) if j == 0 else (p > lo) & (p <= hi)
        out.append({'lo': float(lo), 'hi': float(hi), 'n': int(m.sum()),
                    'mean_p': float(p[m].mean()) if m.sum() else None,
                    'obs': float(y[m].mean()) if m.sum() else None})
    return out

def fit_T(z, y):
    f = lambda T: np.mean(np.logaddexp(0, z/T) - y*z/T)
    result = minimize_scalar(f, bounds=(0.05, 20.0), method="bounded")
    if not result.success:
        raise RuntimeError("Temperature fit failed")
    return float(result.x)

def coverage_curve(p, y, covs=(1.0, 0.9, 0.8, 0.7, 0.5, 0.3, 0.1, 0.05)):
    """Metrics on the most-confident fraction, confidence being distance from
    0.5: positive rate, majority error, AUROC, Brier and error rate."""
    from sklearn.metrics import roc_auc_score
    conf = np.maximum(p, 1 - p); order = np.argsort(-conf, kind="stable")
    out = {}
    for c in covs:
        k = max(2, int(round(c * len(y))))
        idx = order[:k]
        pr = float(y[idx].mean())
        out[str(c)] = {'n': int(k), 'pos_rate': pr,
                       'majority_error': float(1 - max(pr, 1 - pr)),
                       'auroc': (float(roc_auc_score(y[idx], p[idx]))
                                 if len(np.unique(y[idx])) > 1 else None),
                       'brier': float(np.mean((p[idx] - y[idx]) ** 2)),
                       'error_rate': float(np.mean((p[idx] > 0.5) != (y[idx] > 0.5)))}
    return out

def main():
    c = load()
    X = compute_morgan(c["smi"])
    tg = [t for t in c["cohort"] if usable(t, c)]
    seeds = [str(s) for s in CANONICAL]
    per_seed = {}
    split_rows = []
    for s in seeds:
        raw, actual, temp, platt = [], [], [], []
        for t in tg:
            tr, te = masks(t, c)
            idx = np.flatnonzero(tr)
            fit, cal = next(StratifiedGroupKFold(
                n_splits=INNER_SPLITS, shuffle=True, random_state=int(s)
            ).split(X[idx], c["y"][idx], c["smi"][idx]))
            fit, cal = idx[fit], idx[cal]
            if any(len(np.unique(c["y"][i])) != 2 for i in (fit, cal)):
                raise ValueError(f"{t}: invalid calibration split")
            split_rows.append((len(idx), len(fit), len(cal)))
            model = model_for({}, int(s), RF).fit(X[fit], c["y"][fit])
            z = logit(model.predict_proba(X[cal])[:, 1])
            p = model.predict_proba(X[te])[:, 1]
            T = fit_T(z, c["y"][cal])
            lr = LogisticRegression(solver="lbfgs", C=PLATT_C).fit(
                z.reshape(-1, 1), c["y"][cal])
            if lr.n_iter_.max() >= lr.max_iter:
                raise RuntimeError("Platt fit did not converge")
            raw.append(p)
            actual.append(c["y"][te])
            temp.append(sig(logit(p)/T))
            platt.append(lr.predict_proba(logit(p).reshape(-1, 1))[:, 1])
        per_target = {
            t: {'n': int(len(actual[i])),
                'brier_raw': float(np.mean((raw[i] - actual[i]) ** 2)),
                'ece10_raw': ece(raw[i], actual[i]),
                'ece10_temperature': ece(temp[i], actual[i]),
                'ece10_platt': ece(platt[i], actual[i])}
            for i, t in enumerate(tg)
        }
        p_all, y_all, pt, pp = map(np.concatenate, (raw, actual, temp, platt))
        per_seed[s] = {'n': int(len(y_all)), 'n_targets': len(tg),
                       'per_target': per_target,
                       'brier_raw': float(np.mean((p_all - y_all) ** 2)),
                       'ece10_raw': ece(p_all, y_all), 'ece10_temperature': ece(pt, y_all),
                       'ece10_platt': ece(pp, y_all), 'coverage_raw': coverage_curve(p_all, y_all),
                       'reliability_raw': reliability(p_all, y_all),
                       'reliability_platt': reliability(pp, y_all)}
        print(s, {k: (round(v, 4) if isinstance(v, float) else v)
                  for k, v in per_seed[s].items() if not isinstance(v, (dict, list))}, flush=True)
    import statistics as st
    # the estimand and its uncertainty are separate fields: two estimands (pooled
    # row-weighted and target-macro), across-seed dispersion of each, and the
    # target-clustered standard error of the seed-averaged per-target values
    agg = {}
    for k in ('brier_raw', 'ece10_raw', 'ece10_temperature', 'ece10_platt'):
        pooled = [per_seed[s][k] for s in seeds]
        macro = [float(np.mean([per_seed[s]['per_target'][t][k] for t in tg]))
                 for s in seeds]
        by_target = np.array([np.mean([per_seed[s]['per_target'][t][k] for s in seeds])
                              for t in tg])
        agg[k] = {'pooled_row_weighted': sum(pooled) / len(pooled),
                  'pooled_seed_sd': st.stdev(pooled),
                  'target_macro': sum(macro) / len(macro),
                  'target_macro_seed_sd': st.stdev(macro),
                  'target_clustered_se':
                      float(by_target.std(ddof=1) / len(by_target) ** 0.5),
                  'n_targets': len(tg)}
    cov = {}
    for level in per_seed[seeds[0]]['coverage_raw']:
        rows = [per_seed[s]['coverage_raw'][level] for s in seeds]
        cov[level] = {'n': int(round(sum(r['n'] for r in rows) / len(rows)))}
        for k in ('pos_rate', 'error_rate', 'majority_error', 'auroc', 'brier'):
            vals = [r[k] for r in rows if r[k] is not None]
            cov[level][k] = (sum(vals) / len(vals)) if vals else None
    # which fitted model every curve and every scalar in this artefact describes
    tr_rows, fit_rows, cal_rows = (np.array(x) for x in zip(*split_rows))
    fitted_model = dict(
        model='the reference random forest (src.engine RF, src.engine.model_for '
              'at the seed) on Morgan features, fitted per (seed, fold) on the '
              'fit part of that fold\'s training rows',
        inner_split=f'StratifiedGroupKFold(n_splits={INNER_SPLITS}, shuffle=True, '
                    f'random_state=seed) over the fold\'s training rows, first '
                    f'split: grouped by canonical SMILES so no compound is in both '
                    f'parts, stratified on the label, both classes required in '
                    f'each part. The calibrators are fitted on the held-back part, '
                    f'which is why the forest is not fitted on the whole training '
                    f'set',
        n_fits=len(split_rows),
        training_rows_per_fold=dict(
            median=float(np.median(tr_rows)), min=int(tr_rows.min()),
            max=int(tr_rows.max())),
        fit_rows_per_fold=dict(median=float(np.median(fit_rows)),
                               min=int(fit_rows.min()), max=int(fit_rows.max())),
        calibrator_rows_per_fold=dict(median=float(np.median(cal_rows)),
                                      min=int(cal_rows.min()), max=int(cal_rows.max())),
        median_fit_fraction=float(np.median(fit_rows / tr_rows)),
        raw_curve='the predictions of this same fitted model on the held-out '
                  'target before any calibrator: brier_raw, ece10_raw, '
                  'reliability_raw and coverage_raw',
        calibrated_curves='temperature and Platt mappings of those same '
                          'predictions, each fitted on the calibrator part of the '
                          'same fold. Every raw-against-calibrated difference in '
                          'this artefact is therefore within one fitted model and '
                          'isolates the calibrator',
        platt_penalty=f'L2, inverse strength C={PLATT_C} on the single logit '
                      f'feature, refused unless lbfgs converges',
        not_the_reference_arm='this is not the calibration of results/cell_1000.json. '
                              'That arm fits one forest per fold on all of the '
                              'fold\'s training rows; no quantity in this artefact '
                              'describes that model, and the raw curve here is not '
                              'its calibration curve')
    json.dump({'condition': 'baseline (Morgan) LOTO predictions of the inner-split '
                            'fitted model declared under fitted_model',
               'protocol': 'LOTO with group-disjoint inner calibration',
               'fitted_model': fitted_model,
               'source': SRC, 'seeds': seeds, '_meta': dict(**versions(), source_meta=meta(c, CANONICAL)),
               'aggregate': agg, 'coverage_aggregate': cov, 'per_seed': per_seed},
              open(OUT, 'w'), indent=1)
    for k, v in agg.items():
        print(k, round(v['pooled_row_weighted'], 4), round(v['target_macro'], 4),
              round(v['target_clustered_se'], 4))
    print('wrote', OUT)

if __name__ == '__main__':
    main()
