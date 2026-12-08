"""Trial-population analysis of the hyperparameter search.

Reads the two Optuna studies (hpo_v2_seed0/1.db) under the configured study
directory (default data/hpo_rerun; the deposited studies are no longer shipped) so
both searches are covered uniformly. Summarises the trial population and the
maximum-over-trials inflation (the best trial's objective above the population
mean) per study and pooled, the per-head and per-flag marginals, and the target
cohort the search objective was scored on.
No model is fit and no search is run. The per-search head-type and warhead-transfer
frequencies and the top-fifty configuration overlap between searches are read from
the study directory's hpo_analysis.json and surfaced alongside the trial population.
Absent an input, a named error is raised. Written to results/hpo_trials.json.
"""
import json, math, os, sys
import numpy as np, pandas as pd
import optuna
sys.path.insert(0, '.')
from src.engine import versions

optuna.logging.set_verbosity(optuna.logging.WARNING)

# the two deposited study seeds that name the searches, not the run-seed list
from src.seeds import STUDY as SEEDS
# the random-startup count, read from the search module so search and analysis agree
from experiments.hpo_search import N_RANDOM
# the study directory is an explicit choice (reproduce.py --hpo-dir sets PB_HPO_DIR),
# recorded in the artefact; the documented default is the rerun dir the reader writes
HPO_DIR = os.environ.get('PB_HPO_DIR', 'data/hpo_rerun')
DB = HPO_DIR + '/hpo_v2_seed{}.db'
ANALYSIS = HPO_DIR + '/hpo_analysis.json'
OUT = 'results/hpo_trials.json'
CANDIDATE_MIN = 0.55    # pruning threshold below which a trial cannot be the maximum
TRIAL_SEED = 'hpo_seed * 1000 + trial.number'
FLAGS = ('warhead_transfer', 'e3_onehot', 'rdkit_desc', 'admet_features',
         'normalize', 'ternary_attention')
CONFIG_COLS = ('head_type', 'mol_encoder', 'prot_encoder', 'warhead_transfer',
               'fragment_mode', 'e3_onehot', 'rdkit_desc', 'admet_features',
               'normalize', 'ternary_attention')


def _bool(s):
    return s.astype(str).str.lower().isin(('true', '1'))


def _require(p, what):
    if not os.path.exists(p):
        raise FileNotFoundError(f'{p} is absent. It is {what} and ships with the '
                                f'deposit; it cannot be rebuilt without rerunning '
                                f'the full search.')


def load_trials():
    rows = []
    for s in SEEDS:
        db = DB.format(s)
        _require(db, f'the deposited study hpo_v2_seed{s}')
        st = optuna.load_study(study_name=f'hpo_v2_seed{s}',
                               storage=f'sqlite:///{db}')
        for t in st.trials:
            if t.state != optuna.trial.TrialState.COMPLETE or t.value is None:
                continue
            row = dict(trial_number=t.number, auroc=float(t.value), seed=s)
            row.update(t.params)
            rows.append(row)
    return pd.DataFrame(rows)


def population(v):
    v = np.asarray(v, float)
    n, mean, sd, mx = len(v), float(v.mean()), float(v.std(ddof=1)), float(v.max())
    return dict(n=n, mean=round(mean, 4), sd=round(sd, 4), max=round(mx, 4),
                inflation_max_above_mean=round(mx - mean, 4),
                expected_max=round(math.sqrt(2 * math.log(n)) * sd, 4))


def search_cohort():
    """The target cohort each trial was scored on, read from the studies' own
    per-trial records, so the search objective is interpretable against the
    evaluation protocols."""
    st = optuna.load_study(study_name=f'hpo_v2_seed{SEEDS[0]}',
                           storage=f'sqlite:///{DB.format(SEEDS[0])}')
    for t in st.trials:
        ua = t.user_attrs
        if 'per_target_aurocs' in ua:
            tg = sorted(ua['per_target_aurocs'])
            return dict(n_targets=int(ua.get('n_targets_evaluated', len(tg))),
                        targets=tg)
    raise ValueError(f'{DB.format(SEEDS[0])} records no per-trial target list, so '
                     f'the cohort the search objective was scored on is unknown')


def screening_record():
    """The screening subset, rule, count and stage-scale label from the study manifest."""
    st = optuna.load_study(study_name=f'hpo_v2_seed{SEEDS[0]}',
                           storage=f'sqlite:///{DB.format(SEEDS[0])}')
    return (st.user_attrs.get('search_space') or {}).get('screening')


def search_analysis():
    """Per-search head-type and warhead-transfer selection frequencies and the
    top-fifty configuration overlap between searches, read from the deposited
    analysis so these search-level findings surface in the trial population."""
    _require(ANALYSIS, 'the deposited per-search selection-frequency analysis')
    a = json.load(open(ANALYSIS))
    head_type, warhead = {}, {}
    for s in SEEDS:
        k = f'seed{s}'
        if f'head_type_{k}' in a:
            head_type[k] = a[f'head_type_{k}']
        if f'warhead_transfer_{k}' in a:
            warhead[k] = a[f'warhead_transfer_{k}']
    return dict(head_type_frequencies=head_type,
                warhead_transfer_frequencies=warhead,
                top50_config_overlap=a.get('cross_seed_consistency', {})
                .get('top50_config_overlap'),
                source=ANALYSIS)


def main():
    df = load_trials()

    rand = df.trial_number < N_RANDOM
    populations = dict(pooled=population(df.auroc))
    for s in SEEDS:
        populations[f'seed{s}'] = population(df.auroc[df.seed == s])
    populations['random_phase'] = population(df.auroc[rand])
    populations['tpe_phase'] = population(df.auroc[~rand])
    populations['candidate'] = population(df.auroc[rand & (df.auroc > CANDIDATE_MIN)])
    inflation = {k: populations[k]['inflation_max_above_mean'] for k in populations}

    best = df.loc[df.auroc.idxmax()]
    best_config = {c: (None if pd.isna(best[c]) else best[c]) for c in CONFIG_COLS}

    per_head = {}
    for h, g in df.groupby('head_type'):
        per_head[str(h)] = dict(n_trials=int(len(g)),
                                mean_auroc=round(float(g.auroc.mean()), 4),
                                max_auroc=round(float(g.auroc.max()), 4),
                                median_auroc=round(float(g.auroc.median()), 4))

    flag_marginals = {}
    for flag in FLAGS:
        on = _bool(df[flag])
        top50 = _bool(df.nlargest(50, 'auroc')[flag])
        flag_marginals[flag] = dict(
            n_on=int(on.sum()), n_off=int((~on).sum()),
            frac_on=round(float(on.mean()), 4),
            frac_on_top50=round(float(top50.mean()), 4),
            mean_auroc_on=round(float(df.auroc[on].mean()), 4) if on.any() else None,
            mean_auroc_off=round(float(df.auroc[~on].mean()), 4) if (~on).any() else None)
        mo, mf = flag_marginals[flag]['mean_auroc_on'], flag_marginals[flag]['mean_auroc_off']
        flag_marginals[flag]['delta_on_minus_off'] = (
            round(mo - mf, 4) if mo is not None and mf is not None else None)

    top = df.nlargest(10, 'auroc')
    top_configs = [dict(auroc=round(float(r.auroc), 4), seed=int(r.seed),
                        **{c: (None if pd.isna(r[c]) else r[c]) for c in CONFIG_COLS})
                   for _, r in top.iterrows()]

    res = dict(n_trials=int(len(df)),
               auroc_mean=round(float(df.auroc.mean()), 4),
               auroc_max=round(float(df.auroc.max()), 4),
               auroc_std=round(float(df.auroc.std(ddof=1)), 4),
               best_auroc=round(float(best.auroc), 4), best_config=best_config,
               populations=populations, inflation=inflation, per_head=per_head,
               flag_marginals=flag_marginals, top_configs=top_configs,
               search_cohort=search_cohort(),
               screening=screening_record(),
               search_analysis=search_analysis(),
               _meta=dict(seeds=list(SEEDS), trial_seed=TRIAL_SEED,
                          hpo_dir=HPO_DIR,
                          candidate_min=CANDIDATE_MIN,
                          n_random_per_study=N_RANDOM,
                          candidate_definition='random-phase trials above candidate_min',
                          per_study_n={f'seed{s}': int((df.seed == s).sum()) for s in SEEDS},
                          sources=[DB.format(s) for s in SEEDS], **versions()))
    json.dump(res, open(OUT, 'w'), indent=1, default=str)
    print('wrote', OUT, f'({res["n_trials"]} trials, best {res["best_auroc"]})',
          file=sys.stderr)


if __name__ == '__main__':
    main()
