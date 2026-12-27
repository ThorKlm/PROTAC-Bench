"""Expanded-cohort re-evaluation of the ten distinct selected configurations,
each with its paired difference against the reference arm.

The 52 primary targets this stage scores include the 15 the search objective was
scored on, so it re-evaluates the selected configurations on an expanded cohort
and is not an independent validation set. The prespecified secondary restricts
every quantity to the 37 targets the search never saw."""
import json, os, sys, time
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

import optuna
from sklearn.metrics import average_precision_score

from src.seeds import CANONICAL
from src.cohort import load, masks, usable, meta
from src.engine import versions
from experiments.script_15_hpo_search import read_study, STUDY_DIR
from experiments.script_15_hpo_search import (build_features, train_and_predict,
                                    transfer_morgan, required_matrices, auroc_defined, _MOL_LEVELS, _PROT_LEVELS,
                                    N_SCREENING)
from experiments.script_08_contrasts import (
    REFERENCE, FOLD_FILE, ARM_GENERATOR, EQ_BOOTSTRAP, CI_CITE, _load,
    arm_ci, family_unchanged, identity, incomparable, reference_contrast)
import torch

optuna.logging.set_verbosity(optuna.logging.WARNING)

from src.seeds import STUDY as SEEDS_SEARCHED
HPO_DIR = STUDY_DIR
N_TOP = 10
OUT = 'results/hpo_reevaluation.json'

# Frozen encoders included in the search.
SUPPORTED_MOL = frozenset(_MOL_LEVELS)
SUPPORTED_PROT = frozenset(_PROT_LEVELS)


class MissingEmbeddingMatrices(FileNotFoundError):
    """Raised when a top configuration needs embedding matrices that are absent."""


class FixedTrial:
    """Replays a stored parameter set through the suggest_* interface."""

    def __init__(self, params):
        self._p = dict(params)
        self.used = set()

    def _get(self, name):
        # a replayed configuration is exactly the stored one or an error, never a substituted bound
        if name not in self._p:
            raise KeyError(f'replayed configuration is missing parameter {name!r}; '
                           f'it cannot be reconstructed from the stored trial')
        self.used.add(name)
        return self._p[name]

    def suggest_categorical(self, name, choices):
        v = self._get(name)
        if v not in choices:
            raise ValueError(f"{name}: invalid choice {v}")
        return v

    def suggest_int(self, name, low, high):
        v = self._get(name)
        if not isinstance(v, int) or not low <= v <= high:
            raise ValueError(f"{name}: invalid integer {v}")
        return v

    def suggest_float(self, name, low, high, log=False):
        v = self._get(name)
        if not low <= v <= high:
            raise ValueError(f"{name}: invalid value {v}")
        return v

    def check_used(self):
        if self.used != set(self._p):
            raise ValueError(f"unused parameters: {set(self._p)-self.used}")


def load_trials():
    trials = []
    for s in SEEDS_SEARCHED:
        study = read_study(s, HPO_DIR)
        for t in study.trials:
            if t.state == optuna.trial.TrialState.COMPLETE:
                trials.append(dict(
                    hpo_seed=s, trial_number=t.number,
                    search_objective=float(t.value),
                    params=dict(t.params)
                ))
    return trials


def screening_targets():
    """The targets the search objective was scored on, read from the studies' own
    screening manifest. Both studies screen the same subset, which is asserted
    rather than assumed."""
    selected = [sorted(read_study(s, HPO_DIR)
                       .user_attrs['search_space']['screening']['selected_targets'])
                for s in SEEDS_SEARCHED]
    if len({tuple(x) for x in selected}) != 1:
        raise ValueError('the deposited studies screened different target '
                         'subsets, so no single screened set exists')
    if len(selected[0]) != N_SCREENING:
        raise ValueError(f'the studies screened {len(selected[0])} targets, not '
                         f'the declared {N_SCREENING}')
    return selected[0]


def partition(folds):
    """The screened and never-screened halves of the evaluated cohort, asserted to
    partition it."""
    screened = screening_targets()
    unscreened = sorted(set(folds) - set(screened))
    if (not set(screened) <= set(folds)
            or sorted(set(screened) | set(unscreened)) != sorted(folds)
            or set(screened) & set(unscreened)
            or len(screened) + len(unscreened) != len(folds)):
        raise ValueError(
            f'the {len(screened)} screened and {len(unscreened)} unscreened '
            f'targets do not partition the {len(folds)} evaluated targets')
    return screened, unscreened


def label_exposure(c, screened, unscreened):
    """Direct mask audit of what the screening stage saw of the never-screened
    targets: for every such target, how many of its labelled rows lie in the
    training set of at least one screened fold, measured from the fold masks
    themselves rather than inferred from the partition."""
    rows = {u: np.flatnonzero(c['tg'] == u) for u in unscreened}
    seen = {u: np.zeros(len(idx), bool) for u, idx in rows.items()}
    for t in screened:
        tr, _ = masks(t, c)
        for u, idx in rows.items():
            seen[u] |= tr[idx]
    per_target = {u: [int(seen[u].sum()), len(rows[u])] for u in unscreened}
    n_any = sum(1 for u in unscreened if seen[u].any())
    n_all = sum(1 for u in unscreened if seen[u].all())
    return dict(
        measurement='for each never-screened target, the labelled rows of that '
                    'target that lie in the training set of at least one of the '
                    'screened folds, taken from src.cohort.masks on the primary '
                    'cohort',
        n_unscreened_targets=len(unscreened),
        n_screened_folds=len(screened),
        n_targets_with_a_training_row=n_any,
        n_targets_with_every_row_in_training=n_all,
        n_rows=int(sum(v[1] for v in per_target.values())),
        n_rows_in_training=int(sum(v[0] for v in per_target.values())),
        per_target=per_target,
        per_target_key='target: [rows in the training set of at least one '
                       'screened fold, rows of that target]',
        implication='these targets were never scored by the search objective, so '
                    'the secondary carries less of the selection than the '
                    'full-cohort quantities above; their labels were not unseen, '
                    'since the screened folds trained on the rows counted here. '
                    'The secondary is a secondary analysis and not independent '
                    'validation, and no claim of independent validation rests on '
                    'it anywhere in this suite',
        constraint='the ten re-evaluated configurations are ranked and reported '
                   'in descending search objective and by nothing measured on '
                   'this cohort. Ranking or choosing them by their full-cohort '
                   'performance (reevaluated_auroc, or these secondary values) '
                   'would add a second selection layer over the targets they are '
                   'scored on; selection_unchanged() raises before anything is '
                   'written if the order is not the search objective\'s')


def selection_unchanged(configs):
    """Raise unless the configurations are ranked by the screening objective
    alone, which is the only quantity not measured on the re-evaluated cohort."""
    if [cfg['rank'] for cfg in configs] != list(range(1, len(configs) + 1)):
        raise ValueError('the configuration ranks are not 1..n in order')
    objectives = [cfg['search_objective'] for cfg in configs]
    if objectives != sorted(objectives, reverse=True):
        raise ValueError(
            'the configurations are not in descending search-objective order, so '
            'they have been ranked by something measured on the re-evaluated '
            'cohort (reevaluated_auroc or the unscreened secondary). That is a '
            'second selection layer over the targets these quantities are taken '
            'over and is not reported from here: rank by the search objective or '
            'report no ranking')


def unscreened_secondary(configs, unscreened, c, screened):
    """The prespecified secondary: every configuration restricted to the targets
    the search never scored, as the macro AUROC over them and the mean paired
    difference against the reference arm with the target-clustered interval of
    arm_ci, on a generator of its own. Descriptive: no configuration was selected
    on these targets and no hypothesis test is made on them."""
    ref = _load(REFERENCE)['per_target']
    missing = sorted(set(unscreened) - set(ref))
    if missing:
        raise ValueError(f'{REFERENCE} scores none of {missing}, so the secondary '
                         f'has no reference on them')
    for cfg in configs:
        pt = cfg['per_target']
        absent = sorted(set(unscreened) - set(pt))
        if absent:
            raise ValueError(f'rank {cfg["rank"]} scores none of {absent}')
        v = np.array([pt[t] for t in unscreened])
        dl = v - np.array([ref[t] for t in unscreened])
        if not np.isfinite(dl).all():
            raise ValueError(f'rank {cfg["rank"]}: nonfinite paired differences')
        name = (f'hpo_v2_seed{cfg["hpo_seed"]}_trial{cfg["trial_number"]}'
                f'_unscreened')
        seed, ivs = arm_ci(dl, name, f'unscreened_secondary.{name}')
        cfg['unscreened_secondary'] = dict(
            n_targets=len(v), macro_auroc=float(v.mean()),
            mean_paired_difference=float(dl.mean()),
            mean_paired_difference_ci95=ivs['ci95'], bootstrap_seed=seed)
    return dict(
        targets=list(unscreened), n_targets=len(unscreened),
        reference=REFERENCE,
        prespecified=True, used_for_selection=False,
        independent_validation=False,
        label_exposure=label_exposure(c, screened, unscreened),
        estimand='the macro AUROC over the targets the search never scored and, '
                 'against the reference arm on the same targets, the mean paired '
                 'per-target difference, from the unrounded per_target fields',
        rationale='the primary quantities of this artefact are taken over a '
                  'cohort that contains the screening targets, so the '
                  'configurations were ranked in part on targets they are scored '
                  'on again; these targets carry none of that ranking',
        interval=dict(method='the target-clustered percentile bootstrap declared '
                             'under intervals in results/contrasts.json, on the '
                             'per-configuration generator of arm_ci keyed on the '
                             'arm name with the _unscreened suffix, so it shares '
                             'no resampled folds with the all-target contrast',
                      levels=[95], n_bootstrap=EQ_BOOTSTRAP,
                      generator=ARM_GENERATOR, coverage='marginal',
                      simultaneous=False, multiplicity_adjusted=False,
                      citation=CI_CITE),
        multiplicity=dict(descriptive=True, tests=0, in_declared_family=False,
                          note='no hypothesis test is made on these differences '
                               'and none joins the eighteen-test '
                               'Benjamini-Hochberg family of '
                               'results/multiplicity.json'))


def top_configs(trials, n=N_TOP):
    """Top-n reproducible configurations by search objective, unique by parameter
    set."""
    seen, out = set(), []
    for t in sorted(trials, key=lambda x: x['search_objective'], reverse=True):
        key = json.dumps(t['params'], sort_keys=True)
        if key in seen:
            continue
        seen.add(key)
        out.append(t)
        if len(out) >= n:
            break
    if len(out) != n:
        raise ValueError(f"expected {n} configurations, found {len(out)}")
    return out


def check_matrices(configs):
    required = set()
    for cfg in configs:
        required.update(required_matrices(cfg['params']))
    absent = sorted(p for p in required if not os.path.exists(p))
    if absent:
        raise MissingEmbeddingMatrices(
            'the top HPO configurations need embedding matrices that are absent: '
            + ', '.join(absent)
            + '. Build each with experiments/script_02_build_embeddings.py '
              '(e.g. --model esm2_3b, --model molformer).')


def reevaluate_config(params, c, folds, seeds, device):
    """One configuration under all seeds on the primary cohort, aggregated in the
    engine's result schema."""
    trial = FixedTrial(params)
    trial.suggest_categorical('objective', ['binary'])
    trial.suggest_categorical('encoder_mode', ['frozen'])
    X, dims = build_features(trial, c['df'])
    y = c['y']
    use_wt = dims.get('use_activity_transfer', False)
    Xwh = transfer_morgan(c['df']['smiles'].values) if use_wt else None

    per_seed = {}
    for s in seeds:
        d = {}
        for t in folds:
            tr, te = masks(t, c)
            yte = y[te]
            transfer = (Xwh[tr], Xwh[te]) if use_wt else None
            prob = train_and_predict(trial, X[tr], y[tr], X[te], dims, s, device,
                                     c['smi'][tr], c['smi'][te], transfer)
            trial.check_used()
            d[t] = dict(auroc=float(auroc_defined(yte, prob)),
                        ap=float(average_precision_score(yte, prob)))
        per_seed[str(s)] = d

    mac = [float(np.mean([v['auroc'] for v in per_seed[str(s)].values()])) for s in seeds]
    aps = [float(np.mean([v['ap'] for v in per_seed[str(s)].values()])) for s in seeds]
    tg = sorted(set.intersection(*[set(per_seed[str(s)]) for s in seeds]))
    pt = np.array([np.mean([per_seed[str(s)][t]['auroc'] for s in seeds]) for t in tg])
    return dict(macro_auroc=float(np.mean(mac)),
                seed_sd=round(float(np.std(mac, ddof=1)), 4) if len(mac) > 1 else None,
                mean_ap=round(float(np.mean(aps)), 4),
                ap_seed_sd=round(float(np.std(aps, ddof=1)), 4) if len(aps) > 1 else None,
                per_target_sd=round(float(pt.std(ddof=1)), 4),
                target_se=round(float(pt.std(ddof=1) / len(pt) ** 0.5), 4),
                n_targets_evaluated=len(folds), n_seeds=len(seeds),
                n_targets_paired=len(tg),
                per_seed_macro={str(s): round(m, 4) for s, m in zip(seeds, mac)},
                per_target={t: float(v) for t, v in zip(tg, pt)},
                # the raw per-seed per-target auroc and ap cells; mean_ap and
                # ap_seed_sd have no other retained input
                per_seed=per_seed)


def configuration_contrasts(configs, m):
    """Each configuration against the reference arm by the rule of
    results/arm_contrasts.json: the same comparability, estimand, bootstrap and
    per-arm seeding, the arm name being the study and trial the configuration
    came from. Descriptive; outside the multiplicity family, asserted unchanged."""
    mult = _load('multiplicity')
    family_unchanged(mult)
    r = _load(REFERENCE)
    # load() and masks() above are the primary cohort on its default fold file
    ref, rid = r['per_target'], identity(r, 'primary', FOLD_FILE[None])
    for cfg in configs:
        name = f'hpo_v2_seed{cfg["hpo_seed"]}_trial{cfg["trial_number"]}'
        aid = identity(dict(per_target=cfg['per_target'], _meta=m), 'primary',
                       FOLD_FILE[None])
        cfg['reference_contrast'] = reference_contrast(
            dict(arm=name, reference=REFERENCE, kind='configuration'),
            name, cfg['per_target'], ref, rid, incomparable(aid, rid),
            f'hpo_reevaluation.{name}.mean_paired_difference')
    return dict(
        reference=REFERENCE, kind='configuration',
        kind_definition='the configuration is evaluated exactly as the reference '
                        '(cohort, fold file, target set, seed set) and differs in '
                        'what is fitted: the feature blocks, encoders, head and '
                        'hyperparameters under params, chosen by the search',
        rule='the estimand, the comparability rule and the interval method are '
             'those declared in results/arm_contrasts.json; a configuration that '
             'differs from the reference on cohort, fold file, target set or seed '
             'set has its difference withheld, with the differing values under '
             'withheld',
        arm_name='hpo_v2_seed<hpo_seed>_trial<trial_number>',
        interval=dict(levels=[95], n_bootstrap=EQ_BOOTSTRAP, generator=ARM_GENERATOR,
                      coverage='marginal', simultaneous=False,
                      multiplicity_adjusted=False, citation=CI_CITE),
        selection=f'the configurations are the {len(configs)} with the highest '
                  f'search objective, which was scored on {N_SCREENING} of the '
                  f'targets these differences are taken over; the differences and '
                  f'intervals are not adjusted for that selection',
        multiplicity=dict(descriptive=True, tests=0, in_declared_family=False,
                          declared_family_size=mult['family_declared']))


def main():
    os.makedirs('results', exist_ok=True)
    t0 = time.time()
    seeds = list(CANONICAL)
    c = load()
    folds = [t for t in c['cohort'] if usable(t, c)]
    if not torch.cuda.is_available():
        raise RuntimeError("HPO re-evaluation requires CUDA")
    device = torch.device('cuda')

    # the reference contrast's inputs, required before any configuration is fitted
    family_unchanged(_load('multiplicity'))
    _load(REFERENCE)

    trials = load_trials()
    configs = top_configs(trials)
    check_matrices(configs)
    screened, unscreened = partition(folds)

    out_configs = []
    for rank, cfg in enumerate(configs, 1):
        res = reevaluate_config(cfg['params'], c, folds, seeds, device)
        out_configs.append(dict(
            rank=rank, hpo_seed=cfg['hpo_seed'], trial_number=cfg['trial_number'],
            head_type=cfg['params'].get('head_type'),
            search_objective=float(cfg['search_objective']),
            reevaluated_auroc=res['macro_auroc'],
            params=cfg['params'], **res))
        print(f'  config {rank}/{len(configs)} ({cfg["params"].get("head_type")}): '
              f'search {cfg["search_objective"]:.4f} -> reevaluated '
              f'{res["macro_auroc"]:.4f}', file=sys.stderr)

    selection_unchanged(out_configs)

    # the comparability rule of results/arm_contrasts.json applied to the two stages:
    # the search objective and the reevaluated value do not share a target set or a
    # seed set, so their difference is withheld rather than reported as optimism
    screening_difference = dict(
        withheld=dict(
            targets=dict(search_objective=N_SCREENING, reevaluated=len(folds)),
            seeds=dict(search_objective=1, reevaluated=len(seeds))),
        reason='the search objective is a single-seed mean over the '
               f'{N_SCREENING} screening targets and the reevaluated value a '
               f'{len(seeds)}-seed mean over all {len(folds)} cohort targets, so '
               'their difference would confound selection over trials with the '
               'change of target set and of seed count; no mean difference is '
               'computed. The selection the ranking carries is recorded under '
               'reference_contrast.selection, whose differences are against the '
               'reference arm on this stage',
        n_configs=len(out_configs)
    )

    m = {**meta(c, seeds, n_folds=len(folds)), **versions(),
         'supported_mol_encoders': sorted(SUPPORTED_MOL),
         'supported_prot_encoders': sorted(SUPPORTED_PROT)}
    res = dict(experiment='hpo_reevaluation',
               studies=[f'hpo_v2_seed{s}' for s in SEEDS_SEARCHED],
               n_configs=len(out_configs), n_top=N_TOP, ordering='descending search objective',
               stage='expanded-cohort re-evaluation: the comparable ten-seed '
                     'reference-scale stage, taken over a cohort that contains the '
                     f'{N_SCREENING} screening targets, so it is not an independent '
                     'validation set and the margin it reports over the reference '
                     'carries the screening stage\'s selection. The search objective '
                     'recorded beside each configuration is the screening stage and is '
                     'not on this scale, so no difference between the two is reported '
                     '(screening_difference); the targets the search never scored are '
                     'reported separately (unscreened_secondary)',
               n_targets_evaluated=len(folds), n_seeds=len(seeds),
               n_screening_targets=len(screened),
               n_unscreened_targets=len(unscreened),
               screening_targets=list(screened),
               cohort_relation=f'the {len(folds)} re-evaluated targets are the '
                               f'{len(screened)} the search objective was scored '
                               f'on and the {len(unscreened)} it never scored, '
                               f'asserted to partition them',
               reference_contrast=configuration_contrasts(out_configs, m),
               unscreened_secondary=unscreened_secondary(out_configs, unscreened,
                                                         c, screened),
               configs=out_configs,
               screening_difference=screening_difference,
               _meta=m)
    json.dump(res, open(OUT, 'w'), indent=1)
    print('wrote', OUT, f'({len(out_configs)} configs, '
          f'{round((time.time() - t0) / 60, 1)} min)', file=sys.stderr)


if __name__ == '__main__':
    main()
