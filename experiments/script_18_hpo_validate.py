"""Full-cohort re-evaluation of the ten distinct selected configurations, each
with its paired difference against the reference arm."""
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
    family_unchanged, identity, incomparable, reference_contrast)
import torch

optuna.logging.set_verbosity(optuna.logging.WARNING)

from src.seeds import STUDY as SEEDS_SEARCHED
HPO_DIR = STUDY_DIR
N_TOP = 10
OUT = 'results/hpo_validate.json'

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


def validate_config(params, c, folds, seeds, device):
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
            f'hpo_validate.{name}.mean_paired_difference')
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

    out_configs = []
    for rank, cfg in enumerate(configs, 1):
        res = validate_config(cfg['params'], c, folds, seeds, device)
        out_configs.append(dict(
            rank=rank, hpo_seed=cfg['hpo_seed'], trial_number=cfg['trial_number'],
            head_type=cfg['params'].get('head_type'),
            search_objective=float(cfg['search_objective']),
            validated_auroc=res['macro_auroc'],
            params=cfg['params'], **res))
        print(f'  config {rank}/{len(configs)} ({cfg["params"].get("head_type")}): '
              f'search {cfg["search_objective"]:.4f} -> validated '
              f'{res["macro_auroc"]:.4f}', file=sys.stderr)

    # the comparability rule of results/arm_contrasts.json applied to the two stages:
    # the search objective and the validated value do not share a target set or a seed
    # set, so their difference is withheld rather than reported as optimism
    screening_difference = dict(
        withheld=dict(
            targets=dict(search_objective=N_SCREENING, validated=len(folds)),
            seeds=dict(search_objective=1, validated=len(seeds))),
        reason='the search objective is a single-seed mean over the '
               f'{N_SCREENING} screening targets and the validated value a '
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
    res = dict(experiment='hpo_validate',
               studies=[f'hpo_v2_seed{s}' for s in SEEDS_SEARCHED],
               n_configs=len(out_configs), n_top=N_TOP, ordering='descending search objective',
               stage='validation: the comparable ten-seed reference-scale stage; the search '
                     'objective recorded beside each configuration is the screening stage '
                     'and is not on this scale, so no difference between the two is '
                     'reported (screening_difference)',
               n_targets_evaluated=len(folds), n_seeds=len(seeds),
               reference_contrast=configuration_contrasts(out_configs, m),
               configs=out_configs,
               screening_difference=screening_difference,
               _meta=m)
    json.dump(res, open(OUT, 'w'), indent=1)
    print('wrote', OUT, f'({len(out_configs)} configs, '
          f'{round((time.time() - t0) / 60, 1)} min)', file=sys.stderr)


if __name__ == '__main__':
    main()
