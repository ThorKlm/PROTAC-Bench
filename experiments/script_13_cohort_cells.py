"""Cohort cells for the primary protocol, ten canonical seeds, reference
configuration. Deduplication removes training rows whose canonical SMILES
appears in the held-out target; constituent exclusion removes training rows
whose UniProt label shares an accession with the held-out label. The cells vary
deduplication only: constituent exclusion is verified here to be the identity on
every fold of this corpus, at both deduplication settings, so a cell varying it
would repeat its pair."""
import json, time, numpy as np, pandas as pd
from collections import defaultdict
from joblib import Parallel, delayed
from rdkit import RDLogger
from sklearn.metrics import roc_auc_score
import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if __name__ != '__main__':
    raise ImportError('this module runs top-level work on import; run as a script')
from src.seeds import CANONICAL
from src.cohort import train_mask, usable_mask, CONSTITUENT_EFFECT
from src.engine import versions, model_for, RF, N_ESTIMATORS, MIN_SAMPLES_LEAF, CLASS_WEIGHT, NJOBS
from src.data_utils import compute_morgan, MORGAN_BITS, MORGAN_RADIUS
RDLogger.DisableLog('rdApp.*')
SEEDS = CANONICAL
OUT = 'results/cohort_cells.json'
df = pd.read_csv('data/protac_bench.csv')
folds = json.load(open('data/loto_folds.json'))
elig = sorted(folds if isinstance(folds, list) else folds.keys())
tg = df.target_uniprot.astype(str).values
smi = df.smiles.astype(str).values
y = df.label.values.astype(int)
cons = {t: frozenset(t.split('/')) for t in set(tg)}
composites = [t for t in elig if len(cons[t]) > 1]
print(f'cohorts: {len(elig)} folds, {len(elig) - len(composites)} single-target; '
      f'composites {composites}', flush=True)
X = np.ascontiguousarray(compute_morgan(df.smiles.tolist()))
c = dict(tg=tg, smi=smi, y=y, cons=cons)  # engine/cohort path operates on this corpus view
# the exclusion axis this grid does not vary: constituent exclusion is compared
# against its absence on every fold at both deduplication settings, and the cells
# below are published only because the comparison holds
identical = sum(bool((train_mask(tg == t, c, constituent=True, dedup=d)
                      == train_mask(tg == t, c, constituent=False, dedup=d)).all())
                for t in elig for d in (True, False))
if identical != 2 * len(elig):
    raise ValueError(f'constituent exclusion changes the training rows of '
                     f'{2 * len(elig) - identical} of {2 * len(elig)} '
                     f'(fold, dedup) pairs: the cells below no longer stand for '
                     f'both settings of it')
def one(t, s, dedup, excl):
    te = tg == t
    ex = dict(constituent=excl, dedup=dedup)
    if not usable_mask(te, c, **ex): return None
    tr = train_mask(te, c, **ex)
    clf = model_for({}, s, RF).fit(X[tr], y[tr])
    return (s, t, float(roc_auc_score(y[te], clf.predict_proba(X[te])[:, 1])),
            int(tr.sum()))
CELLS = [('dedup', dict(cohort=elig, dedup=True, excl=False)),
         ('retained', dict(cohort=elig, dedup=False, excl=False))]
out, t0 = {}, time.time()
for name, spec in CELLS:
    res = [r for r in Parallel(n_jobs=NJOBS)(
        delayed(one)(t, s, spec['dedup'], spec['excl'])
        for s in SEEDS for t in spec['cohort']) if r is not None]
    produced = {(s, t) for s, t, a, n in res}
    dropped = defaultdict(list)  # single-class test or train folds, per seed
    for s in SEEDS:
        for t in spec['cohort']:
            if (s, t) not in produced: dropped[str(s)].append(t)
    per_seed, ntr = defaultdict(dict), []
    for s, t, a, n in res:
        per_seed[str(s)][t] = a; ntr.append(n)
    tgts = sorted(set.intersection(*[set(v) for v in per_seed.values()]))
    macros = [float(np.mean([per_seed[s][t] for t in tgts])) for s in per_seed]
    pt = np.array([np.mean([per_seed[s][t] for s in per_seed]) for t in tgts])
    out[name] = dict(macro=round(float(np.mean(macros)), 4),
                     seed_sd=round(float(np.std(macros, ddof=1)), 4),
                     per_target_sd=round(float(pt.std(ddof=1)), 4),
                     target_se=round(float(pt.std(ddof=1) / len(pt) ** 0.5), 4),
                     n_targets=len(tgts), n_seeds=len(per_seed),
                     median_train_rows=int(np.median(ntr)),
                     n_folds_dropped={str(s): len(dropped.get(str(s), [])) for s in SEEDS},
                     folds_dropped={k: v for k, v in dropped.items() if v},
                     dedup=spec['dedup'], constituent_excluded=spec['excl'],
                     per_target={t: float(np.mean([per_seed[s][t] for s in per_seed]))
                                 for t in tgts},
                     per_seed_macro={s: float(np.mean([r[t] for t in tgts]))
                                     for s, r in per_seed.items()},
                     per_seed=dict(per_seed))
    o = out[name]
    print(f'{name:18s} macro={o["macro"]:.4f} seed_sd={o["seed_sd"]:.4f} '
          f'pt_sd={o["per_target_sd"]:.4f} tgt_se={o["target_se"]:.4f} '
          f'n={o["n_targets"]} [{(time.time()-t0)/60:.1f} min]', flush=True)
# written once, after every cell: an interrupted run leaves no file rather than
# a partial one, which reproduce.result() would accept as complete
out['_meta'] = dict(seeds=SEEDS, morgan_bits=MORGAN_BITS, radius=MORGAN_RADIUS,
                    varied='smiles_dedup',
                    composite_targets=composites,
                    constituent_exclusion_identical_pairs=identical,
                    constituent_exclusion_effect=CONSTITUENT_EFFECT,
                    trees=N_ESTIMATORS, min_samples_leaf=MIN_SAMPLES_LEAF,
                    class_weight=CLASS_WEIGHT,
                    elapsed_min=round((time.time() - t0) / 60, 1), **versions())
if sorted(k for k in out if k != '_meta') != sorted(n for n, _ in CELLS):
    raise ValueError(f'{sorted(k for k in out if k != "_meta")} cells were '
                     f'produced, not the declared {sorted(n for n, _ in CELLS)}')
with open(OUT, 'x') as f:
    json.dump(out, f, indent=2)
