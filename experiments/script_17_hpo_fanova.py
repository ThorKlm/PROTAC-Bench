"""fANOVA and surrogate statistics for both completed studies."""
import itertools, json, os, sys
import numpy as np, pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

import optuna
import optuna.distributions as od
from optuna.importance import get_param_importances, FanovaImportanceEvaluator
from sklearn.ensemble import RandomForestRegressor

from src.engine import versions, NJOBS
from experiments.script_15_hpo_search import read_study, STUDY_DIR

optuna.logging.set_verbosity(optuna.logging.WARNING)

# the two deposited study seeds that name the searches, not the run-seed list
from src.seeds import STUDY as SEEDS, CANONICAL
# the frozen study directory, digest-verified by reproduce.py before this runs
HPO_DIR = STUDY_DIR
DB = HPO_DIR + '/hpo_v2_seed{}.db'
OUT = 'results/hpo_fanova.json'
# fixes the fANOVA evaluator's internal forest; a single design constant
FANOVA_SEED = CANONICAL[0]
# fixes the fANOVA surrogate forest; a design constant, not drawn from the run-seed list
SURROGATE_SEED = SEEDS[0]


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
            x = pd.to_numeric(s, errors='raise')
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
                               random_state=SURROGATE_SEED, n_jobs=NJOBS)
    rf.fit(X, y)
    return round(float(rf.oob_score_), 4), int(X.shape[1])


def consensus(importances):
    """Mean importance over parameters attributed in every study, and the ordered
    pairs (a ranks above b) that hold in both studies."""
    common = set.intersection(*[set(d) for d in importances.values()])
    mean_imp = {k: float(np.mean([importances[s][k] for s in importances]))
                for k in common}
    ranking = sorted(common, key=lambda k: (-mean_imp[k], k))
    stable = []
    for a, b in itertools.combinations(ranking, 2):
        if all(importances[s][a] > importances[s][b] for s in importances):
            stable.append([a, b])
    return dict(mean_importance={k: round(mean_imp[k], 4) for k in ranking},
                ranking=ranking, stable_orderings=stable)


def main():
    os.makedirs('results', exist_ok=True)
    studies = {s: read_study(s, HPO_DIR) for s in SEEDS}
    per_study, importances = {}, {}
    for s, st in studies.items():
        complete = [
            t for t in st.trials
            if t.state == optuna.trial.TrialState.COMPLETE
        ]
        if len(complete) < 2:
            raise ValueError("Insufficient completed trials")
        names = [set(t.params) for t in complete]
        shared = sorted(set.intersection(*names))
        conditional = sorted(set.union(*names) - set(shared))
        # a parameter taking one value over every completed trial was never varied
        # and has no variance to attribute: it is excluded from the fANOVA input
        # rather than attributed a guaranteed zero
        single_level = sorted(k for k in shared
                              if len({t.params[k] for t in complete}) == 1)
        common = [k for k in shared if k not in single_level]
        if not common:
            raise ValueError("No common fANOVA parameters")
        imp = {
            k: float(v) for k, v in get_param_importances(
                st,
                evaluator=FanovaImportanceEvaluator(seed=FANOVA_SEED),
                params=common
            ).items()
        }
        importances[s] = imp
        r2, n_features = surrogate_r2(st)
        n_complete = sum(1 for t in st.trials
                         if t.state == optuna.trial.TrialState.COMPLETE)
        per_study[f'seed{s}'] = dict(
            n_completed=n_complete, fanova_importance=imp,
            shared_parameters=shared, fanova_parameters=common,
            single_level_parameters=single_level,
            single_level_excluded='searched at one level over every completed '
                                  'trial, so excluded from the fANOVA input',
            conditional_parameters=conditional,
            ranking=sorted(imp, key=lambda k: -imp[k]),
            full_model_r2=r2, surrogate_n_features=n_features)
        print(f'  seed{s}: n={n_complete} R2={r2} top='
              f'{sorted(imp, key=lambda k: -imp[k])[:3]}', file=sys.stderr)

    res = dict(experiment='hpo_fanova',
               per_study=per_study,
               consensus=consensus(importances),
               parameter_ranges=declared_ranges(studies.values()),
               _meta=dict(method='optuna FanovaImportanceEvaluator',
                          fanova_seed=FANOVA_SEED,
                          head_type_note='head_type is sampled only in the random '
                                         'phase; in the exploitation phase it is fixed '
                                         'by a round-robin schedule, so its importance '
                                         'partly encodes that schedule rather than the '
                                         'search distribution fANOVA assumes',
                          full_model='random-forest surrogate, out-of-bag R^2 over '
                                     'all searched dimensions',
                          databases=[DB.format(s) for s in studies], **versions()))
    json.dump(res, open(OUT, 'w'), indent=1, default=str)
    print('wrote', OUT, file=sys.stderr)


if __name__ == '__main__':
    main()
