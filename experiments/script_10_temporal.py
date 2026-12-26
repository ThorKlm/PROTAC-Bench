#!/usr/bin/env python
"""Temporal-prospective evaluation against data/temporal_prospective_folds.json.

Train on pub_year < 2023, test on pub_year == 2024, per-target macro over the
test targets that carry both classes, at the canonical seeds. The fold file is
the sole definition; absent it, a named error is raised.
"""
import json, os, sys, time
import numpy as np, pandas as pd
sys.path.insert(0, '.')
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import roc_auc_score
from src.seeds import CANONICAL
from src.data_utils import compute_morgan, MORGAN_BITS, MORGAN_RADIUS
from src.engine import versions, RF as BASE_RF, NJOBS

RF = dict(BASE_RF, n_jobs=NJOBS)
FOLD_FILE = 'data/temporal_prospective_folds.json'
OUT = 'results/temporal.json'


def main():
    if not os.path.exists(FOLD_FILE):
        raise FileNotFoundError(
            f'{FOLD_FILE} is absent. Rebuild it with '
            f'`python experiments/script_01_build_folds.py temporal` (needs '
            f'data/row_provenance.csv), or restore the released fold file.')
    df = pd.read_csv('data/protac_bench.csv')
    f = json.load(open(FOLD_FILE))
    tr, te = np.array(f['train_indices']), np.array(f['test_indices'])
    before = len(tr)
    tr = tr[~np.isin(df.smiles.to_numpy()[tr], df.smiles.to_numpy()[te])]
    X = compute_morgan(df.smiles.tolist())
    y = df.label.values.astype(int)
    tg = df.target_uniprot.astype(str).values
    if len(np.unique(y[tr])) != 2:
        raise ValueError("Invalid temporal training partition")
    t0, per_seed = time.time(), {}
    for s in CANONICAL:
        clf = RandomForestClassifier(random_state=s, **RF).fit(X[tr], y[tr])
        p = clf.predict_proba(X[te])[:, 1]
        d = {}
        for t in sorted(set(tg[te])):
            m = tg[te] == t
            if len(np.unique(y[te][m])) == 2:
                d[t] = float(roc_auc_score(y[te][m], p[m]))
        per_seed[str(s)] = d
        print(f'  seed {s}: macro {np.mean(list(d.values())):.4f} '
              f'over {len(d)} targets', flush=True)
    mac = [float(np.mean(list(v.values()))) for v in per_seed.values()]
    ev = sorted(set.intersection(*[set(v) for v in per_seed.values()]))
    if len(ev) < 2:
        raise ValueError("Fewer than two evaluable temporal targets")
    pt = np.array([np.mean([per_seed[str(s)][t] for s in CANONICAL]) for t in ev])
    out = dict(arm='temporal_prospective',
               macro_auroc=round(float(np.mean(mac)), 4),
               seed_sd=round(float(np.std(mac, ddof=1)), 4),
               per_target_sd=round(float(pt.std(ddof=1)), 4),
               target_se=round(float(pt.std(ddof=1) / len(pt) ** 0.5), 4),
               n_test_targets_total=len(set(tg[te])), n_test_targets_evaluable=len(ev),
               n_train_rows_before_exclusion=int(before),
               n_train_rows=int(len(tr)),
               per_target={t: float(v) for t, v in zip(ev, pt)}, n_test_rows=int(len(te)),
               per_seed_macro={str(s): round(m, 4) for s, m in zip(CANONICAL, mac)},
               # the raw per-seed per-target AUROCs every aggregate above is
               # computed from; nothing else records them
               per_seed=per_seed,
               _meta=dict(seeds=list(CANONICAL), rf=RF, morgan_bits=MORGAN_BITS, radius=MORGAN_RADIUS,
                          fold_file=FOLD_FILE,
                          elapsed_min=round((time.time() - t0) / 60, 1), **versions()))
    json.dump(out, open(OUT, 'w'), indent=2)
    print(f"macro {out['macro_auroc']} sd {out['seed_sd']} evaluable "
          f"{out['n_test_targets_evaluable']} of {out['n_test_targets_total']} "
          f"targets, {out['n_test_rows']} test rows")


if __name__ == '__main__':
    main()
