"""Validate the top HPO configurations from a study directory.

Reads the two Optuna databases (hpo_v2_seed0/1.db) under the configured study
directory (PB_HPO_DIR, default data/hpo_rerun; the deposited studies are no longer
shipped), merges their completed trials, and extracts the top configurations by
search objective. Each configuration is re-evaluated on the primary 61-fold cohort
(deduplicated, constituent-excluded, single-accession) at the canonical seeds,
reconstructing its features and prediction head with experiments/script_15_hpo_search.py. The
artefact records the seeds, the cohort, the number of configurations, and for each
configuration its search objective (the primary-cohort LOTO AUROC over 61 targets it
was selected on), its validated value on the primary cohort in the schema the engine
emits, and their difference, with the mean difference over the validated set recorded
as the selection-induced optimism (the winner's curse): the direct empirical
counterpart of the closed-form max-over-trials anchor in experiments/script_16_hpo_trials.py. A
host without a CUDA device records the stage as an absence with its reason rather than
a number. The search objective is a single-seed, selection-biased point estimate
and is not comparable with the suite's ten-seed reference value; the validated value
here, re-evaluated at the ten canonical seeds in the engine schema, is the comparable
stage.

The embedding matrices each configuration needs are checked first; any absent one
raises MissingEmbeddingMatrices by name rather than failing obscurely. fANOVA is
computed by experiments/script_17_hpo_fanova.py, not here.
"""
import json, os, sys, time
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

import optuna
from sklearn.metrics import roc_auc_score, average_precision_score

from src.seeds import CANONICAL
from src.cohort import load, masks, usable, meta, DEFINITION
from src.engine import versions
from src.features import compute_transfer_rate
from experiments.script_15_hpo_search import (build_features, train_and_predict,
                                    warhead_morgan, required_matrices, auroc_defined)
import torch

optuna.logging.set_verbosity(optuna.logging.WARNING)

# the two deposited study seeds that name the searches, not the run-seed list
from src.seeds import STUDY as SEEDS_SEARCHED
# study directory chosen by reproduce.py --hpo-dir (PB_HPO_DIR); default the rerun dir
HPO_DIR = os.environ.get('PB_HPO_DIR', 'data/hpo_rerun')
DB = HPO_DIR + '/hpo_v2_seed{}.db'
N_TOP = 10
OUT = 'results/hpo_validate.json'

# encoders whose deposited matrices this reproduction can match. The ankh_large,
# prostt5 and prot_t5_xl matrices build_embeddings.py now produces are fresh builds,
# not the unrecorded-revision matrices the deposited trials used. So configurations
# selecting any of the three stay unreproducible and are passed over when choosing
# the top configurations.
SUPPORTED_MOL = frozenset(('morgan_1024_r2', 'morgan_2048_r2', 'maccs_167',
                           'rdkit_20', 'chemberta', 'molformer'))
SUPPORTED_PROT = frozenset(('none', 'esm2_8M', 'esm2_35M', 'esm2_150M',
                            'esm2_650M', 'esm2_3B'))


def reproducible(params):
    return (params.get('mol_encoder') in SUPPORTED_MOL
            and params.get('prot_encoder', 'none') in SUPPORTED_PROT)


class MissingEmbeddingMatrices(FileNotFoundError):
    """Raised when a top configuration needs embedding matrices that are absent."""


class FixedTrial:
    """Replays a stored parameter set through the suggest_* interface."""

    def __init__(self, params):
        self._p = dict(params)

    def _get(self, name):
        # a replayed configuration is exactly the stored one or an error, never a substituted bound
        if name not in self._p:
            raise KeyError(f'replayed configuration is missing parameter {name!r}; '
                           f'it cannot be reconstructed from the stored trial')
        return self._p[name]

    def suggest_categorical(self, name, choices):
        return self._get(name)

    def suggest_int(self, name, low, high):
        return self._get(name)

    def suggest_float(self, name, low, high, log=False):
        return self._get(name)

    def set_user_attr(self, *a, **k):
        pass


def load_trials():
    """Completed trials across the declared studies present in the directory; a
    declared study the search has not yet created is recorded as an absence with
    its reason, over the studies that are present."""
    trials, absent = [], []
    for s in SEEDS_SEARCHED:
        db = DB.format(s)
        if not os.path.exists(db):
            absent.append(dict(seed=int(s), db=db,
                               reason='study database absent in the directory: the '
                                      'search has not created this study yet'))
            continue
        study = optuna.load_study(study_name=f'hpo_v2_seed{s}',
                                  storage=f'sqlite:///{db}')
        for t in study.trials:
            if t.state == optuna.trial.TrialState.COMPLETE and t.value is not None:
                trials.append(dict(hpo_seed=s, trial_number=t.number,
                                   search_objective=float(t.value),
                                   params=dict(t.params)))
    if not trials:
        raise FileNotFoundError(
            f'no completed trial is present under {HPO_DIR} across hpo_v2_seed'
            f'{tuple(SEEDS_SEARCHED)}; the HPO validator has nothing to validate')
    return trials, absent


def top_configs(trials, n=N_TOP):
    """Top-n reproducible configurations by search objective, unique by parameter
    set."""
    seen, out = set(), []
    for t in sorted(trials, key=lambda x: x['search_objective'], reverse=True):
        if not reproducible(t['params']):
            continue
        key = json.dumps(t['params'], sort_keys=True)
        if key in seen:
            continue
        seen.add(key)
        out.append(t)
        if len(out) >= n:
            break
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
    X, dims = build_features(trial, c['df'])
    y = c['y']
    use_wt = dims.get('use_warhead_transfer', False)
    Xwh = warhead_morgan(c['df']['smiles'].values) if use_wt else None

    per_seed = {}
    for s in seeds:
        d = {}
        for t in folds:
            tr, te = masks(t, c)
            yte = y[te]
            X_tr, X_te = X[tr], X[te]
            if use_wt:
                a = compute_transfer_rate(Xwh[tr], Xwh[tr], y[tr], k=10)
                b = compute_transfer_rate(Xwh[te], Xwh[tr], y[tr], k=10)
                X_tr = np.column_stack([X_tr, a])
                X_te = np.column_stack([X_te, b])
            prob = train_and_predict(trial, X_tr, y[tr], X_te, dims, s, device)
            d[t] = dict(auroc=float(auroc_defined(yte, prob)),
                        ap=float(average_precision_score(yte, prob)))
        per_seed[str(s)] = d

    mac = [float(np.mean([v['auroc'] for v in per_seed[str(s)].values()])) for s in seeds]
    aps = [float(np.mean([v['ap'] for v in per_seed[str(s)].values()])) for s in seeds]
    tg = sorted(set.intersection(*[set(per_seed[str(s)]) for s in seeds]))
    pt = np.array([np.mean([per_seed[str(s)][t]['auroc'] for s in seeds]) for t in tg])
    return dict(macro_auroc=round(float(np.mean(mac)), 4),
                seed_sd=round(float(np.std(mac, ddof=1)), 4) if len(mac) > 1 else None,
                mean_ap=round(float(np.mean(aps)), 4),
                ap_seed_sd=round(float(np.std(aps, ddof=1)), 4) if len(aps) > 1 else None,
                per_target_sd=round(float(pt.std(ddof=1)), 4),
                target_se=round(float(pt.std(ddof=1) / len(pt) ** 0.5), 4),
                n_targets_evaluated=len(folds), n_seeds=len(seeds),  # 61 folds, full canonical list
                n_targets_paired=len(tg),
                per_seed_macro={str(s): round(m, 4) for s, m in zip(seeds, mac)},
                per_target={t: round(float(v), 4) for t, v in zip(tg, pt)})


def main():
    os.makedirs('results', exist_ok=True)
    t0 = time.time()
    seeds = list(CANONICAL)
    c = load()
    folds = [t for t in c['cohort'] if usable(t, c)]
    if not torch.cuda.is_available():
        # validation re-trains each configuration, so a host without CUDA records the absence by name rather than a fabricated number
        json.dump(dict(experiment='hpo_validate', absent=True,
                       reason='a CUDA device is required: the validation stage re-trains '
                              'each top configuration over the primary cohort at the ten '
                              'canonical seeds, and torch reports no CUDA device'),
                  open(OUT, 'w'), indent=1)
        print('hpo_validate recorded absent: no CUDA device', file=sys.stderr)
        return
    device = torch.device('cuda')

    trials, absent_studies = load_trials()
    configs = top_configs(trials)
    check_matrices(configs)

    out_configs = []
    for rank, cfg in enumerate(configs, 1):
        res = validate_config(cfg['params'], c, folds, seeds, device)
        out_configs.append(dict(
            rank=rank, hpo_seed=cfg['hpo_seed'], trial_number=cfg['trial_number'],
            head_type=cfg['params'].get('head_type'),
            search_objective=round(cfg['search_objective'], 4),
            validated_auroc=res['macro_auroc'],
            search_minus_validated=round(cfg['search_objective'] - res['macro_auroc'], 4),
            params=cfg['params'], **res))
        print(f'  config {rank}/{len(configs)} ({cfg["params"].get("head_type")}): '
              f'search {cfg["search_objective"]:.4f} -> validated '
              f'{res["macro_auroc"]:.4f}', file=sys.stderr)

    # the empirical counterpart of the closed-form max-over-trials anchor in hpo_trials
    diffs = [oc['search_minus_validated'] for oc in out_configs]
    selection_induced_optimism = dict(
        name="selection-induced optimism (the winner's curse): the search objective, a "
             'maximum selected over many single-seed trials, inflated above the honest '
             'validated value re-evaluated over the full cohort at the ten canonical seeds',
        mean_search_minus_validated=round(float(np.mean(diffs)), 4) if diffs else None,
        n_configs=len(diffs),
        empirical_counterpart_of='the closed-form maximum-over-trials anchor '
            'sqrt(2 ln n) * sd reported over the random phase by experiments/script_16_hpo_trials.py',
        reference='Cawley & Talbot 2010, JMLR 11:2079-2107')

    res = dict(experiment='hpo_validate',
               studies=[f'hpo_v2_seed{s}' for s in SEEDS_SEARCHED],
               n_configs=len(out_configs), n_top=N_TOP, ordering='descending search objective',
               stage='validation: the comparable ten-seed reference-scale stage; the search '
                     'objective it is measured against is the screening stage and is not on this scale',
               n_targets_evaluated=len(folds), n_seeds=len(seeds),
               absent_studies=absent_studies,
               configs=out_configs,
               selection_induced_optimism=selection_induced_optimism,
               _meta={**meta(c, seeds, n_folds=len(folds)), **versions(),
                      'supported_mol_encoders': sorted(SUPPORTED_MOL),
                      'supported_prot_encoders': sorted(SUPPORTED_PROT)})
    json.dump(res, open(OUT, 'w'), indent=1)
    print('wrote', OUT, f'({len(out_configs)} configs, '
          f'{round((time.time() - t0) / 60, 1)} min)', file=sys.stderr)


if __name__ == '__main__':
    main()
