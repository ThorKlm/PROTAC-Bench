"""Smoke test for the PROTAC-Bench reference arm.

Runs the reference arm (cell_1000) on two seeds and a small fold subset and
checks that the engine's accounting is present, carries the canonical seeds, and
never reports a dropped fold it cannot name. Standalone (python tests/test_smoke.py)
or under pytest; completes in well under a minute.
"""
import os
import sys
import math

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
os.chdir(ROOT)  # the suite addresses its inputs by paths relative to the repo root

from rdkit import RDLogger
RDLogger.DisableLog('rdApp.*')

from src.seeds import CANONICAL
from src.cohort import load, meta as cohort_meta
from src.data_utils import compute_morgan, load_admet_ai
from src.engine import run
from reproduce import _cell


def test_reference_arm_accounting():
    c = load()
    seeds = list(CANONICAL)[:2]                            # two seeds, from the canonical list
    folds = [(t, c['tg'] == t) for t in c['cohort'][:4]]   # a small fold subset
    X = compute_morgan(c['df'].smiles.tolist())
    Xa = load_admet_ai()
    res = run('cell_1000', _cell('1000'), c, X, Xa, seeds, store=False, folds=folds)

    for k in ('macro_auroc', 'seed_sd', 'per_target_sd', 'n_targets_paired',
              'n_folds_dropped', 'folds_dropped'):
        assert k in res, f'reference artefact is missing {k}'

    assert math.isfinite(res["macro_auroc"])
    assert 0.0 <= res["macro_auroc"] <= 1.0
    assert res["n_targets_paired"] == len(folds)
    assert set(res["per_target"]) == {t for t, _ in folds}
    assert all(
        math.isfinite(v) and 0.0 <= v <= 1.0
        for v in res["per_target"].values()
    )

    assert res['_meta']['seeds'] == seeds                  # recorded seeds are exactly those used
    assert cohort_meta(c, CANONICAL)['seeds'] == list(CANONICAL)

    for s, count in res['n_folds_dropped'].items():
        named = res['folds_dropped'].get(s, [])
        assert len(named) == count, f'seed {s}: {count} folds dropped but {len(named)} named'
        assert all(isinstance(nm, str) and nm for nm in named)


if __name__ == '__main__':
    test_reference_arm_accounting()
    print('smoke test passed')
