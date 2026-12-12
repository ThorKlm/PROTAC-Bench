"""Trial-population analysis of the hyperparameter search.

Reads the Optuna studies (hpo_v2_seed0/1.db) under the configured study directory
(default data/hpo_rerun) and reports only what the search itself records: the trial
population, its counts by state, the maximum-over-trials inflation of the complete
unpruned random phase with its closed-form extreme-value anchor, the per-head and
per-flag marginals, the target cohort the objective was scored on, and what the
search was (budget, workers, sampler, pruner, screening) read from the study
metadata. The random/exploitation split is read from each trial's recorded phase
tag, never inferred from the trial number. No model is fit and no search is run. A
declared study the search has not yet created is recorded as an absence with its
reason; a trial with no phase tag fails by name. Written to results/hpo_trials.json.
"""
import json, math, os, sys
import numpy as np, pandas as pd
import optuna
sys.path.insert(0, '.')
from src.engine import versions

optuna.logging.set_verbosity(optuna.logging.WARNING)

# the two deposited study seeds that name the searches, not the run-seed list
from src.seeds import STUDY as SEEDS
# the study directory is an explicit choice (reproduce.py --hpo-dir sets PB_HPO_DIR),
# recorded in the artefact; the documented default is the rerun dir the reader writes
HPO_DIR = os.environ.get('PB_HPO_DIR', 'data/hpo_rerun')
DB = HPO_DIR + '/hpo_v2_seed{}.db'
OUT = 'results/hpo_trials.json'
CANDIDATE_MIN = 0.55    # pruning threshold below which a trial cannot be the maximum
TRIAL_SEED = 'hpo_seed * 1000 + trial.number'
FLAGS = ('warhead_transfer', 'e3_onehot', 'rdkit_desc', 'admet_features',
         'normalize', 'ternary_attention')
CONFIG_COLS = ('head_type', 'mol_encoder', 'prot_encoder', 'warhead_transfer',
               'fragment_mode', 'e3_onehot', 'rdkit_desc', 'admet_features',
               'normalize', 'ternary_attention')
# the reference for the maximum-over-trials optimism the anchor and hpo_validate measure
OPTIMISM_REFERENCE = 'Cawley & Talbot 2010, JMLR 11:2079-2107'


def _bool(s):
    return s.astype(str).str.lower().isin(('true', '1'))


def _study(seed):
    return optuna.load_study(study_name=f'hpo_v2_seed{seed}',
                             storage=f'sqlite:///{DB.format(seed)}')


def load_studies():
    """Open every declared study present in the directory, recording any absent one
    by name; read each trial's state and recorded phase tag. A trial with no phase
    tag fails by name, since the random/exploitation split is read from the tag."""
    present, absent, state_rows, value_rows = [], [], [], []
    for s in SEEDS:
        db = DB.format(s)
        if not os.path.exists(db):
            absent.append(dict(seed=int(s), db=db,
                               reason='study database absent in the directory: the '
                                      'search has not created this study yet'))
            continue
        present.append(int(s))
        for t in _study(s).trials:
            phase = t.user_attrs.get('phase')
            if phase is None:
                raise ValueError(
                    f'hpo_v2_seed{s} trial {t.number} carries no phase user-attr; the '
                    f'random/exploitation split is read from the recorded phase tag, '
                    f'never inferred from the trial number')
            state_rows.append(dict(seed=int(s), trial_number=t.number,
                                   state=t.state.name, phase=phase))
            if t.state == optuna.trial.TrialState.COMPLETE and t.value is not None:
                row = dict(trial_number=t.number, auroc=float(t.value), seed=int(s),
                           phase=phase, exploit_head=t.user_attrs.get('exploit_head'))
                row.update(t.params)
                value_rows.append(row)
    if not present:
        raise FileNotFoundError(
            'no declared study (hpo_v2_seed' + '/'.join(str(s) for s in SEEDS) +
            f') is present under {HPO_DIR}; the search has written none yet')
    return present, absent, pd.DataFrame(state_rows), pd.DataFrame(value_rows)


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
    is computed over; no max-over-trials inflation is claimed here."""
    v = np.asarray(v, float)
    n = len(v)
    return dict(population=name, n=int(n),
                mean=round(float(v.mean()), 4) if n else None,
                sd=round(float(v.std(ddof=1)), 4) if n > 1 else None,
                max=round(float(v.max()), 4) if n else None)


def max_over_trials_inflation(v, name):
    """Maximum-over-trials inflation (max above mean) and its closed-form extreme-value
    anchor sqrt(2 ln n) * sd, valid only on an iid sample, so computed only on the
    complete unpruned random phase and reported with the count it used."""
    v = np.asarray(v, float)
    n = len(v)
    if n < 2:
        return dict(population=name, n=int(n), absent=True,
                    reason='fewer than two complete random-phase trials, so the '
                           'maximum-over-trials inflation and its closed-form anchor '
                           'are undefined')
    mean, sd, mx = float(v.mean()), float(v.std(ddof=1)), float(v.max())
    return dict(population=name, n=int(n), mean=round(mean, 4), sd=round(sd, 4),
                max=round(mx, 4), inflation_max_above_mean=round(mx - mean, 4),
                expected_max=round(math.sqrt(2 * math.log(n)) * sd, 4),
                reference=OPTIMISM_REFERENCE)


def search_cohort(seed):
    """The target cohort each trial was scored on, read from a study's own per-trial
    records; each target is one LOTO fold, so its count is the fold count."""
    for t in _study(seed).trials:
        ua = t.user_attrs
        if 'per_target_aurocs' in ua:
            tg = sorted(ua['per_target_aurocs'])
            return dict(n_targets=int(ua.get('n_targets_evaluated', len(tg))),
                        n_folds_dropped=int(ua.get('n_folds_dropped', 0)), targets=tg)
    raise ValueError(f'{DB.format(seed)} records no per-trial target list, so the '
                     f'cohort the search objective was scored on is unknown')


def screening_record(seed):
    """The screening subset, rule, count and stage-scale label from a study manifest."""
    return (_study(seed).user_attrs.get('search_space') or {}).get('screening')


def search_description(seed, cohort):
    """What the search was, read from a study's own run_record and search-space
    manifest, never from a code constant; where the study and README disagree, the
    study is reported."""
    st = _study(seed)
    rr = st.user_attrs.get('run_record') or {}
    bud = rr.get('budget') or {}
    sam = rr.get('sampler') or {}
    pru = rr.get('pruner') or {}
    con = rr.get('concurrency') or {}
    scr = (st.user_attrs.get('search_space') or {}).get('screening') or {}
    return dict(
        objective_cohort=dict(
            n_targets=cohort['n_targets'], n_folds=cohort['n_targets'],
            n_folds_dropped=cohort['n_folds_dropped'],
            definition='single-accession, constituent-excluded, SMILES-deduplicated '
                       'primary cohort, one LOTO fold per target'),
        seeds_per_trial=dict(value=1, source='study objective_comparability: one model '
                             'seed per trial (hpo_seed*1000+trial.number)'),
        budget=dict(n_trials=bud.get('n_trials'), n_random=bud.get('n_random'),
                    n_exploitation=bud.get('n_exploitation')),
        n_workers=con.get('n_workers'),
        sampler=dict(startup=sam.get('startup'), exploitation=sam.get('exploitation'),
                     n_startup_trials=sam.get('n_startup_trials')),
        pruner=dict(name=pru.get('name'), n_warmup_steps=pru.get('n_warmup_steps'),
                    scope=pru.get('scope')),
        screening_active=scr.get('active'),
        source=f'study run_record and search_space user-attrs of hpo_v2_seed{seed}')


def search_analysis(df, present):
    """Per-study head-type and warhead-transfer selection frequencies and the
    top-fifty configuration overlap between studies, computed from the completed
    trials themselves (the deposited hpo_analysis.json left the release)."""
    head_type, warhead = {}, {}
    for s in present:
        g = df[df.seed == s]
        if not len(g):
            continue
        head_type[f'seed{s}'] = {str(k): int(x) for k, x in g.head_type.value_counts().items()}
        warhead[f'seed{s}'] = round(float(_bool(g.warhead_transfer).mean()), 4)
    if len(present) >= 2:
        tops = []
        for s in present[:2]:
            g = df[df.seed == s].nlargest(50, 'auroc')
            tops.append({json.dumps({c: (None if pd.isna(r[c]) else r[c]) for c in CONFIG_COLS},
                                    sort_keys=True, default=str) for _, r in g.iterrows()})
        overlap = int(len(tops[0] & tops[1]))
    else:
        overlap = dict(absent=True, reason='fewer than two studies are present in the '
                       'directory, so the cross-study top-fifty overlap is undefined')
    return dict(head_type_frequencies=head_type, warhead_transfer_frequencies=warhead,
                top50_config_overlap=overlap,
                source='computed from the completed study trials')


def main():
    present, absent, states, df = load_studies()

    rnd = df[df.phase == 'random']
    exp = df[df.phase == 'exploit']
    trial_population = [population(df.auroc, 'all_completed_pooled')]
    for s in present:
        trial_population.append(population(df.auroc[df.seed == s], f'all_completed_seed{s}'))
    trial_population.append(population(rnd.auroc, 'random_phase_completed'))
    if len(exp):
        trial_population.append(population(exp.auroc, 'exploitation_phase_completed'))
    else:
        trial_population.append(dict(
            population='exploitation_phase_completed', n=0, absent=True,
            reason='the search has recorded no completed exploitation-phase trial yet; '
                   'it is still in the random phase'))
    cand = rnd[rnd.auroc > CANDIDATE_MIN]
    trial_population.append(population(cand.auroc, f'random_phase_candidates_above_{CANDIDATE_MIN}'))

    # the max-over-trials statistic and its closed-form anchor only on the random phase
    max_over_trials = max_over_trials_inflation(rnd.auroc, 'random_phase_completed')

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
                        phase=r.phase,
                        **{c: (None if pd.isna(r[c]) else r[c]) for c in CONFIG_COLS})
                   for _, r in top.iterrows()]

    cohort = search_cohort(present[0])
    res = dict(n_completed=int(len(df)),
               population_of_auroc_stats='all_completed_pooled',
               auroc_mean=round(float(df.auroc.mean()), 4),
               auroc_max=round(float(df.auroc.max()), 4),
               auroc_std=round(float(df.auroc.std(ddof=1)), 4) if len(df) > 1 else None,
               best_auroc=round(float(best.auroc), 4),
               best_population='all_completed_pooled', best_config=best_config,
               state_counts=state_counts(states),
               absent_studies=absent,
               trial_population=trial_population,
               max_over_trials=max_over_trials,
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
