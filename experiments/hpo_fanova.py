"""fANOVA parameter importance over the two HPO studies in the study directory.

Reads hpo_v2_seed0/1.db under the configured study directory (default
data/hpo_rerun; the deposited studies are no longer shipped) and, per study,
computes fANOVA importances
with Optuna's evaluator. The evaluator operates over the hyperparameters defined
in every completed trial; the conditional head-specific parameters (rf_*, xgb_*,
mlp_*, attn_*) are not jointly defined over an adaptively sampled study, so a
single importance share per dimension is not well posed for them and they fall
out of the attribution.

Because adaptive sampling makes the per-dimension shares study-dependent, the
artefact also records, per study, the full-model coefficient of determination of
a random-forest surrogate regressing the objective on all searched dimensions --
which is well defined -- and the importance orderings that hold across both
studies. The declared search ranges are recorded alongside the attributions. A
declared study the search has not yet created is recorded as an absence with its
reason, over the studies that are present. Written to results/hpo_fanova.json.
"""
import itertools, json, os, sys
import numpy as np, pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

import optuna
import optuna.distributions as od
from optuna.importance import get_param_importances, FanovaImportanceEvaluator
from sklearn.ensemble import RandomForestRegressor

from src.engine import versions

optuna.logging.set_verbosity(optuna.logging.WARNING)

# the two deposited study seeds that name the searches, not the run-seed list
from src.seeds import STUDY as SEEDS
# study directory chosen by reproduce.py --hpo-dir (PB_HPO_DIR); default the rerun dir
HPO_DIR = os.environ.get('PB_HPO_DIR', 'data/hpo_rerun')
DB = HPO_DIR + '/hpo_v2_seed{}.db'
OUT = 'results/hpo_fanova.json'
# fixes the fANOVA evaluator's internal forest; a single design constant
FANOVA_SEED = 42
# fixes the fANOVA surrogate forest; a design constant, not drawn from the run-seed list
SURROGATE_SEED = 0


def _present(seed):
    """A declared study present in the directory, or None so the caller records its
    absence by name (the live search may not have created it yet)."""
    db = DB.format(seed)
    return db if os.path.exists(db) else None


def _range(dist):
    if isinstance(dist, od.CategoricalDistribution):
        return dict(type='categorical', choices=list(dist.choices))
    if isinstance(dist, od.IntDistribution):
        return dict(type='int', low=dist.low, high=dist.high, log=dist.log)
    if isinstance(dist, od.FloatDistribution):
        return dict(type='float', low=dist.low, high=dist.high, log=dist.log)
    return dict(type=type(dist).__name__)


def declared_ranges(studies):
    out = {}
    for st in studies:
        for t in st.trials:
            for k, dist in t.distributions.items():
                out.setdefault(k, _range(dist))
    return out


def surrogate_r2(study):
    """Out-of-bag R^2 of a random-forest surrogate over all searched dimensions.
    Conditional-absent categoricals get an explicit 'absent' level; absent
    numerics are mean-filled with a present-indicator column."""
    rows, objs = [], []
    for t in study.trials:
        if t.state != optuna.trial.TrialState.COMPLETE or t.value is None:
            continue
        rows.append(dict(t.params))
        objs.append(t.value)
    df = pd.DataFrame(rows)
    y = np.asarray(objs, float)
    blocks = []
    for col in df.columns:
        s = df[col]
        if s.dropna().map(lambda x: isinstance(x, (int, float)) and not isinstance(x, bool)).all() \
                and s.dropna().size:
            x = pd.to_numeric(s, errors='coerce')
            present = x.notna().astype(float)
            block = pd.DataFrame({col: x.fillna(x.mean())})
            if present.min() < 1:
                block[f'{col}__present'] = present
            blocks.append(block)
        else:
            cat = s.where(s.notna(), other='absent').astype(str)
            blocks.append(pd.get_dummies(cat, prefix=col))
    X = pd.concat(blocks, axis=1).astype(float).values
    # random_state fixes the surrogate forest; SURROGATE_SEED is a declared design constant
    rf = RandomForestRegressor(n_estimators=400, oob_score=True,
                               random_state=SURROGATE_SEED, n_jobs=-1)
    rf.fit(X, y)
    return round(float(rf.oob_score_), 4), int(X.shape[1])


def consensus(importances):
    """Mean importance over parameters attributed in every study, and the ordered
    pairs (a ranks above b) that hold in both studies."""
    common = set.intersection(*[set(d) for d in importances.values()])
    mean_imp = {k: float(np.mean([importances[s][k] for s in importances]))
                for k in common}
    ranking = sorted(common, key=lambda k: -mean_imp[k])
    stable = []
    for a, b in itertools.combinations(ranking, 2):
        if all(importances[s][a] > importances[s][b] for s in importances):
            stable.append([a, b])
    return dict(mean_importance={k: round(mean_imp[k], 4) for k in ranking},
                ranking=ranking, stable_orderings=stable)


def main():
    os.makedirs('results', exist_ok=True)
    studies, absent = {}, []
    for s in SEEDS:
        db = _present(s)
        if db is None:
            absent.append(dict(seed=int(s), db=DB.format(s),
                               reason='study database absent in the directory: the '
                                      'search has not created this study yet'))
            continue
        studies[s] = optuna.load_study(study_name=f'hpo_v2_seed{s}',
                                       storage=f'sqlite:///{db}')
    if not studies:
        raise FileNotFoundError(f'no declared study (hpo_v2_seed{tuple(SEEDS)}) is '
                                f'present under {HPO_DIR}; fANOVA has nothing to read')
    evaluator = FanovaImportanceEvaluator(seed=FANOVA_SEED)

    per_study, importances = {}, {}
    for s, st in studies.items():
        imp = {k: round(float(v), 4)
               for k, v in get_param_importances(st, evaluator=evaluator).items()}
        importances[s] = imp
        r2, n_features = surrogate_r2(st)
        n_complete = sum(1 for t in st.trials
                         if t.state == optuna.trial.TrialState.COMPLETE)
        per_study[f'seed{s}'] = dict(
            n_completed=n_complete, fanova_importance=imp,
            ranking=sorted(imp, key=lambda k: -imp[k]),
            full_model_r2=r2, surrogate_n_features=n_features)
        print(f'  seed{s}: n={n_complete} R2={r2} top='
              f'{sorted(imp, key=lambda k: -imp[k])[:3]}', file=sys.stderr)

    res = dict(experiment='hpo_fanova',
               per_study=per_study,
               absent_studies=absent,
               consensus=consensus(importances),
               parameter_ranges=declared_ranges(studies.values()),
               _meta=dict(method='optuna FanovaImportanceEvaluator',
                          fanova_seed=FANOVA_SEED,
                          full_model='random-forest surrogate, out-of-bag R^2 over '
                                     'all searched dimensions',
                          databases=[DB.format(s) for s in studies], **versions()))
    json.dump(res, open(OUT, 'w'), indent=1, default=str)
    print('wrote', OUT, file=sys.stderr)


if __name__ == '__main__':
    main()
