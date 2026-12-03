#!/usr/bin/env python
"""External-architecture comparison: a published external model (DegradeMaster)
against the fingerprint reference on the primary cohort, at the canonical seeds.

The external architecture ships neither in this repository nor as a pip
dependency; it needs its own dataset and pretrained weights under
data/external/degrademaster/ and emits per-target leave-one-target-out
predictions there. This experiment loads those predictions and aggregates them
into the engine's schema. Absent the dataset or weights, a named error is
raised. Written to results/architecture.json.
"""
import json, os, sys
import numpy as np
sys.path.insert(0, '.')
from src.seeds import CANONICAL

EXT_DIR = 'data/external/degrademaster'
WEIGHTS = f'{EXT_DIR}/weights.pt'
DATASET = f'{EXT_DIR}/dataset'
PREDICTIONS = f'{EXT_DIR}/loto_predictions.json'
OUT = 'results/architecture.json'


def _require():
    missing = [p for p in (DATASET, WEIGHTS) if not os.path.exists(p)]
    if missing:
        raise FileNotFoundError(
            'the external-architecture comparison (DegradeMaster) needs its '
            f'dataset and pretrained weights under {EXT_DIR}/; missing '
            f'{missing}. Neither is part of this release; obtain them from the '
            'DegradeMaster distribution and run its leave-one-target-out '
            f'inference to produce {PREDICTIONS}.')
    if not os.path.exists(PREDICTIONS):
        raise FileNotFoundError(
            f'{PREDICTIONS} is absent. Run DegradeMaster leave-one-target-out '
            f'inference over the primary cohort (seeds {CANONICAL}) to produce '
            'per-target predictions before aggregating.')


def main():
    from sklearn.metrics import roc_auc_score
    _require()
    preds = json.load(open(PREDICTIONS))  # {seed: {target: {y: [...], p: [...]}}}
    per_seed = {}
    for s in CANONICAL:
        byt = preds[str(s)]
        per_seed[str(s)] = {t: float(roc_auc_score(rec['y'], rec['p']))
                            for t, rec in byt.items()
                            if len(set(rec['y'])) > 1}
    mac = [float(np.mean(list(per_seed[str(s)].values()))) for s in CANONICAL]
    tg = sorted(set.intersection(*[set(per_seed[str(s)]) for s in CANONICAL]))
    pt = np.array([np.mean([per_seed[str(s)][t] for s in CANONICAL]) for t in tg])
    res = dict(arm='degrademaster', spec=dict(architecture='DegradeMaster'),
               macro_auroc=round(float(np.mean(mac)), 4),
               seed_sd=round(float(np.std(mac, ddof=1)), 4),
               per_target_sd=round(float(pt.std(ddof=1)), 4),
               target_se=round(float(pt.std(ddof=1) / len(pt) ** 0.5), 4),
               n_targets_paired=len(tg),
               per_seed_macro={str(s): round(m, 4) for s, m in zip(CANONICAL, mac)},
               per_target={t: round(float(a), 4) for t, a in zip(tg, pt)},
               _meta=dict(seeds=list(CANONICAL), source=PREDICTIONS,
                          weights=WEIGHTS, dataset=DATASET))
    json.dump(res, open(OUT, 'w'), indent=1)
    print('wrote', OUT, file=sys.stderr)


if __name__ == '__main__':
    main()
