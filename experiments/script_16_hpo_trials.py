"""Population statistics from both completed HPO studies."""
import json, math, sys
import numpy as np, pandas as pd
import optuna
sys.path.insert(0, '.')
from src.engine import versions
from experiments.script_15_hpo_search import read_study, STUDY_DIR

optuna.logging.set_verbosity(optuna.logging.WARNING)

# the two deposited study seeds that name the searches, not the run-seed list
from src.seeds import STUDY as SEEDS
# the frozen study directory, digest-verified by reproduce.py before this runs
HPO_DIR = STUDY_DIR
DB = HPO_DIR + '/hpo_v2_seed{}.db'
OUT = 'results/hpo_trials.json'
CANDIDATE_MIN = 0.55    # pruning threshold below which a trial cannot be the maximum
TRIAL_SEED = 'hpo_seed * 1000 + trial.number'
FLAGS = ('activity_transfer', 'e3_onehot', 'rdkit_desc', 'admet_ai_features',
         'normalize')
# the selection bias this statistic is not: see max_over_trials_spread
SELECTION_BIAS_REFERENCE = 'Cawley & Talbot 2010, JMLR 11:2079-2107'


def _bool(s):
    return s.astype(str).str.lower().isin(('true', '1'))


def _study(seed):
    return read_study(seed, HPO_DIR)


def load_studies():
    state_rows, value_rows = [], []
    for seed in SEEDS:
        for t in _study(seed).trials:
            phase = t.user_attrs["phase"]
            state_rows.append(dict(
                seed=seed, trial_number=t.number,
                state=t.state.name, phase=phase
            ))
            if t.state == optuna.trial.TrialState.COMPLETE:
                row = dict(
                    trial_number=t.number, auroc=float(t.value),
                    seed=seed, phase=phase, params=dict(t.params)
                )
                row.update(t.params)
                value_rows.append(row)

    values = pd.DataFrame(value_rows)
    for flag in FLAGS:
        if flag not in values:
            values[flag] = None
    return list(SEEDS), pd.DataFrame(state_rows), values


def state_counts(states):
    """Trial counts by Optuna state, pooled and per study, so pruned and failed
    trials are an explicit tally rather than silently dropped."""
    def tally(g):
        return {str(k): int(x) for k, x in g.state.value_counts().items()}
    out = dict(pooled=tally(states))
    for s in sorted(states.seed.unique()):
        out[f'seed{int(s)}'] = tally(states[states.seed == s])
    return out


def population(v, name):
    """Mean, sd and max of an objective population, labelled with the population it
    is computed over; no statistic of the maximum over trials is claimed here."""
    v = np.asarray(v, float)
    n = len(v)
    return dict(population=name, n=int(n),
                mean=round(float(v.mean()), 4) if n else None,
                sd=round(float(v.std(ddof=1)), 4) if n > 1 else None,
                max=round(float(v.max()), 4) if n else None)


def max_over_trials_spread(v, name):
    """How far the best trial of an objective population lies above its mean, with
    the closed-form extreme-value scale sqrt(2 ln n) * sd of an iid sample of the
    same size as a yardstick: valid only on an iid sample, so computed only on the
    complete unpruned random phase and reported with the count it used."""
    v = np.asarray(v, float)
    n = len(v)
    if n < 2:
        raise ValueError("Incomplete random-phase objective population")
    mean, sd, mx = float(v.mean()), float(v.std(ddof=1)), float(v.max())
    return dict(population=name, n=int(n), mean=round(mean, 4), sd=round(sd, 4),
                max=round(mx, 4), observed_max_above_mean=round(mx - mean, 4),
                gaussian_asymptotic_scale=round(math.sqrt(2 * math.log(n)) * sd, 4),
                statistic='the spread of the objective across the trials of this '
                          'population, each a distinct hyperparameter '
                          'configuration, measured as the maximum above the mean '
                          'and set beside the extreme-value scale an iid sample '
                          'of this size would show',
                not_selection_optimism='the trials differ in their '
                          'hyperparameters, so the maximum above the mean is a '
                          'difference between configurations, not the optimism '
                          'of a selected configuration against its own '
                          'out-of-sample value. No optimism of selection is '
                          'measured here or derived from this field',
                selection_bias_reference=SELECTION_BIAS_REFERENCE)


def search_cohort(seed):
    study = _study(seed)
    expected = set(study.user_attrs["search_space"]["screening"]["selected_targets"])
    for t in study.trials:
        if t.state == optuna.trial.TrialState.COMPLETE:
            ua = t.user_attrs
            tg = sorted(ua["per_target_aurocs"])
            n = int(ua["n_targets_evaluated"])
            dropped = int(ua["n_folds_dropped"])
            if set(tg) != expected or n != len(tg) or dropped != 0:
                raise ValueError(f"Incorrect screening cohort: {DB.format(seed)}")
            return dict(n_targets=n, n_folds_dropped=dropped, targets=tg)
    raise ValueError(f"No completed trial: {DB.format(seed)}")


def screening_record(seed):
    """The screening subset, rule, count and stage-scale label from a study manifest."""
    return _study(seed).user_attrs["search_space"]["screening"]


def search_description(seed, cohort):
    """What the search was, read from a study's own run_record and search-space
    manifest, never from a code constant; where the study and README disagree, the
    study is reported."""
    st = _study(seed)
    rr = st.user_attrs["run_record"]
    bud = rr["budget"]
    sam = rr["sampler"]
    pru = rr["pruner"]
    con = rr["concurrency"]
    scr = st.user_attrs["search_space"]["screening"]
    return dict(
        objective_cohort=dict(
            n_targets=cohort['n_targets'], n_folds=cohort['n_targets'],
            n_folds_dropped=cohort['n_folds_dropped'],
            definition='single-accession, constituent-excluded, SMILES-deduplicated '
                       'primary cohort, one LOTO fold per target'),
        seeds_per_trial=dict(value=1, source='one model seed per trial (hpo_seed*1000+trial.number)'),
        budget=dict(n_trials=bud['n_trials'], n_random=bud['n_random'],
                    n_exploitation=bud['n_exploitation']),
        n_workers=con['n_workers'],
        sampler=dict(startup=sam['startup'], exploitation=sam['exploitation'],
                     n_startup_trials=sam['n_startup_trials']),
        pruner=dict(name=pru['name'], n_warmup_steps=pru['n_warmup_steps'],
                    scope=pru['scope']),
        screening_active=scr['active'],
        features=st.user_attrs["search_space"]["features"],
        source=f'study run_record and search_space user-attrs of hpo_v2_seed{seed}')


def search_analysis(df, present):
    """Per-study head-type and activity-transfer selection frequencies and the
    top-fifty configuration overlap between studies, computed from the completed
    trials themselves (the deposited hpo_analysis.json left the release)."""
    head_type, warhead = {}, {}
    for s in present:
        g = df[df.seed == s]
        if not len(g):
            raise ValueError(f"Study {s} has no completed trials")
        head_type[f'seed{s}'] = {str(k): int(x) for k, x in g.head_type.value_counts().items()}
        warhead[f'seed{s}'] = round(float(_bool(g.activity_transfer).mean()), 4)
    if tuple(present) != tuple(SEEDS):
        raise ValueError("Both prescribed studies are required")
    tops = []
    for s in present:
        g = df[df.seed == s].nlargest(50, 'auroc')
        tops.append({
            json.dumps(params, sort_keys=True)
            for params in g["params"]
        })
    overlap = int(len(tops[0] & tops[1]))
    return dict(head_type_frequencies=head_type, activity_transfer_frequencies=warhead,
                top50_config_overlap=overlap,
                source='computed from the completed study trials')


def main():
    present, states, df = load_studies()

    rnd = df[df.phase == 'random']
    exp = df[df.phase == 'exploit']
    trial_population = [population(df.auroc, 'all_completed_pooled')]
    for s in present:
        trial_population.append(population(df.auroc[df.seed == s], f'all_completed_seed{s}'))
    trial_population.append(population(rnd.auroc, 'random_phase_completed'))
    trial_population.append(
        population(exp.auroc, 'exploitation_phase_completed')
    )
    cand = rnd[rnd.auroc > CANDIDATE_MIN]
    trial_population.append(population(cand.auroc, f'random_phase_candidates_above_{CANDIDATE_MIN}'))

    # the max-over-trials spread and its closed-form anchor only on the random phase
    spread = max_over_trials_spread(rnd.auroc, 'random_phase_completed')

    best = df.loc[df.auroc.idxmax()]
    best_config = best["params"]

    per_head = {}
    for h, g in df.groupby('head_type'):
        per_head[str(h)] = dict(n_trials=int(len(g)),
                                mean_auroc=round(float(g.auroc.mean()), 4),
                                max_auroc=round(float(g.auroc.max()), 4),
                                median_auroc=round(float(g.auroc.median()), 4))

    flag_marginals = {}
    for flag in FLAGS:
        applicable = df[flag].notna()
        on = applicable & _bool(df[flag])
        off = applicable & ~on
        top = df.nlargest(50, "auroc")[flag].dropna()
        flag_marginals[flag] = dict(
            n_on=int(on.sum()),
            n_off=int(off.sum()),
            n_not_applicable=int((~applicable).sum()),
            frac_on=float(on.sum()/applicable.sum()) if applicable.any() else None,
            frac_on_top50=float(_bool(top).mean()) if len(top) else None,
            mean_auroc_on=float(df.auroc[on].mean()) if on.any() else None,
            mean_auroc_off=float(df.auroc[off].mean()) if off.any() else None
        )
        mo, mf = flag_marginals[flag]['mean_auroc_on'], flag_marginals[flag]['mean_auroc_off']
        flag_marginals[flag]['delta_on_minus_off'] = (
            round(mo - mf, 4) if mo is not None and mf is not None else None)

    top = df.nlargest(10, 'auroc')
    top_configs = [
        dict(auroc=float(r.auroc), seed=int(r.seed),
             phase=r.phase, params=r.params)
        for _, r in top.iterrows()
    ]

    cohort = search_cohort(present[0])
    res = dict(n_completed=int(len(df)),
               completed_trials=[
                   dict(seed=int(r.seed), phase=r.phase, trial_number=int(r.trial_number),
                        auroc=float(r.auroc), params=r.params)
                   for _, r in df.iterrows()
               ],
               population_of_auroc_stats='all_completed_pooled',
               auroc_mean=round(float(df.auroc.mean()), 4),
               auroc_max=round(float(df.auroc.max()), 4),
               auroc_std=round(float(df.auroc.std(ddof=1)), 4) if len(df) > 1 else None,
               best_auroc=round(float(best.auroc), 4),
               best_population='all_completed_pooled', best_config=best_config,
               state_counts=state_counts(states),
               trial_population=trial_population,
               max_over_trials_spread=spread,
               per_head=per_head, flag_marginals=flag_marginals, top_configs=top_configs,
               search_cohort=cohort,
               screening=screening_record(present[0]),
               search_description=search_description(present[0], cohort),
               search_analysis=search_analysis(df, present),
               _meta=dict(seeds=list(SEEDS), studies_present=present,
                          trial_seed=TRIAL_SEED, hpo_dir=HPO_DIR,
                          candidate_min=CANDIDATE_MIN,
                          candidate_definition='random-phase trials above candidate_min',
                          phase_split='read from each trial recorded phase user-attr',
                          per_study_n={f'seed{s}': int((df.seed == s).sum()) for s in present},
                          sources=[DB.format(s) for s in present], **versions()))
    json.dump(res, open(OUT, 'w'), indent=1, default=str)
    print('wrote', OUT, f'({res["n_completed"]} completed trials, best {res["best_auroc"]})',
          file=sys.stderr)


if __name__ == '__main__':
    main()
