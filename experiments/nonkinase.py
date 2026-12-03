#!/usr/bin/env python
"""Non-kinase subset robustness: does the LOTO ceiling hold without the
dominant protein families? Five subsets of the eligible targets (all, non-
kinase, kinase-only, no-bromodomain, no-kinase-no-bromodomain), each under
Morgan-only and Morgan+warhead-transfer+ADMET, at the canonical seeds.
Written to results/nonkinase.json.
"""
import json, os, sys, time
import numpy as np, pandas as pd
sys.path.insert(0, '.')
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import roc_auc_score
from scipy.stats import wilcoxon
from src.seeds import CANONICAL
from src.data_utils import compute_morgan, get_eligible_targets, load_admet
from src.features import compute_transfer_rate
from src.engine import versions

RF = dict(n_estimators=200, min_samples_leaf=3, max_features='sqrt',
          class_weight='balanced', n_jobs=-1)
DATA = 'data/protac_bench.csv'
OUT = 'results/nonkinase.json'

KINASE_TARGETS = {
    'P24941', 'P11802', 'P49336', 'P00533', 'P08581', 'P15056',
    'P06239', 'Q02750', 'P36888', 'P33981', 'P30530', 'Q08881',
    'Q16539', 'Q06187', 'Q07889', 'P36897', 'Q13422', 'P50750',
    'P49840', 'Q14004', 'Q5S007', 'Q9UM73', 'Q9NYV4', 'Q96SW2'}
BROMO_TARGETS = {'O60885', 'P25440', 'Q15059', 'Q9NWZ3', 'O60674', 'O60760'}


def _paired_p(a, b):
    """Wilcoxon p over nonzero paired deltas; undefined below five, by convention."""
    diff = np.asarray(a) - np.asarray(b)
    diff = diff[diff != 0]
    if len(diff) < 5:
        return None, int(len(diff))
    return float(wilcoxon(diff).pvalue), int(len(diff))


def _warhead_feats(FP, y, tr_idx, te_idx, k=10):
    tr = compute_transfer_rate(FP[tr_idx], FP[tr_idx], y[tr_idx], k=k).reshape(-1, 1)
    te = compute_transfer_rate(FP[te_idx], FP[tr_idx], y[tr_idx], k=k).reshape(-1, 1)
    return tr, te


def _eval(FP, admet, y, targets, eligible, seeds, full):
    out, dropped = {}, []
    for tgt in eligible:
        te = np.where(targets == tgt)[0]
        tr = np.where(targets != tgt)[0]
        if len(np.unique(y[te])) < 2:
            dropped.append(tgt)
            continue
        if full:
            trf, tef = _warhead_feats(FP, y, tr, te)
            Xtr = np.hstack([FP[tr], trf, admet[tr]])
            Xte = np.hstack([FP[te], tef, admet[te]])
        else:
            Xtr, Xte = FP[tr], FP[te]
        aucs = []
        for s in seeds:
            clf = RandomForestClassifier(random_state=s, **RF).fit(Xtr, y[tr])
            aucs.append(float(roc_auc_score(y[te], clf.predict_proba(Xte)[:, 1])))
        out[tgt] = float(np.mean(aucs))
    return out, dropped


def main():
    if not os.path.exists(DATA):
        raise FileNotFoundError(f'{DATA} is absent; the corpus is required.')
    df = pd.read_csv(DATA)
    targets = df.target_uniprot.astype(str).values
    y = df.label.values.astype(int)
    FP = compute_morgan(df.smiles.tolist())
    admet = load_admet()
    if np.isnan(admet).any():
        raise ValueError('admet has missing cells')
    elig = get_eligible_targets(df)
    subsets = {
        'C0_all': elig,
        'C1_nonkinase': [t for t in elig if t not in KINASE_TARGETS],
        'C2_kinaseonly': [t for t in elig if t in KINASE_TARGETS],
        'C3_nobromo': [t for t in elig if t not in BROMO_TARGETS],
        'C4_nokinase_nobromo': [t for t in elig
                                if t not in KINASE_TARGETS | BROMO_TARGETS]}
    t0, conditions = time.time(), {}
    seeds = [str(s) for s in CANONICAL]
    for name, targs in subsets.items():
        morgan, dropped = _eval(FP, admet, y, targets, targs, CANONICAL, full=False)
        full, _ = _eval(FP, admet, y, targets, targs, CANONICAL, full=True)
        common = sorted(set(morgan) & set(full))
        p, n_nz = _paired_p([full[t] for t in common], [morgan[t] for t in common])
        # the single-class drop is seed-independent, so every seed drops the same folds
        conditions[name] = dict(
            n_targets=len(targs),
            morgan_auroc=round(float(np.mean(list(morgan.values()))), 4),
            full_auroc=round(float(np.mean(list(full.values()))), 4),
            delta_full_vs_morgan=round(float(np.mean(
                [full[t] - morgan[t] for t in common])), 4),
            wilcoxon_p=(round(p, 4) if p is not None else None),
            wilcoxon_p_undefined=(None if p is not None
                                  else f'fewer than 5 nonzero paired deltas ({n_nz})'),
            n_nonzero_pairs=n_nz,
            n_targets_paired=len(common),
            n_folds_dropped={s: len(dropped) for s in seeds},
            folds_dropped={s: list(dropped) for s in seeds} if dropped else {})
        print(f'{name}: morgan {conditions[name]["morgan_auroc"]} '
              f'full {conditions[name]["full_auroc"]}', flush=True)
    c0 = conditions['C0_all']['morgan_auroc']
    for v in conditions.values():
        v['delta_vs_C0'] = round(v['morgan_auroc'] - c0, 4)
    res = dict(conditions=conditions,
               _meta=dict(seeds=list(CANONICAL), rf=RF, morgan_bits=2048, radius=2,
                          elapsed_min=round((time.time() - t0) / 60, 1), **versions()))
    json.dump(res, open(OUT, 'w'), indent=2)
    print('wrote', OUT, file=sys.stderr)


if __name__ == '__main__':
    main()
