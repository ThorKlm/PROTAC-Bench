#!/usr/bin/env python
"""The main table's fields, assembled from the artefacts of the same run.

One row per evaluated arm, each field read from a named artefact field so no
reported number is retyped: the macro AUROC, its target-clustered bootstrap
interval (or the recorded reason an arm carries none), the average precision of
the same predictions with its across-seed dispersion, the equivalence verdict
where the arm is in the declared panel, the seed count, the cohort it was
evaluated on with the number of folds scored, and the kind of arm with the query
set its AUROC was computed over, since the column holds zero-shot and
post-adaptation values alike. Nothing is computed here that an
artefact does not already hold; the only arithmetic is the agreement check
between the macro AUROC an arm reports and the one the interval was drawn
around, and the smallest and largest of the query-row counts the arm recorded
per (seed, target) cell. Written to results/main_table.json.
"""
import json, os, sys
sys.path.insert(0, '.')
from src.engine import versions

R = 'results'
OUT = f'{R}/main_table.json'

# every field of a row and the artefact field it is read from
FIELD_SOURCES = {
    'macro_auroc': 'results/<arm>.json macro_auroc',
    'mean_ap': 'results/<arm>.json mean_ap (the average precision of the same '
               'predictions, averaged as the macro AUROC is)',
    'ap_seed_sd': 'results/<arm>.json ap_seed_sd',
    'estimate': 'results/contrasts.json arms.<arm>.estimate (the unrounded mean '
                'of per_target the interval is drawn around)',
    'ci95': 'results/contrasts.json arms.<arm>.macro_auroc_ci95',
    'interval_withheld': 'results/contrasts.json arms.<arm>.interval_withheld, '
                         'with fold_min and fold_max, for an arm whose folds are '
                         'too few for a resampled interval',
    'n_units': 'results/contrasts.json arms.<arm>.n_units (resampled folds)',
    'n_folds_scored': 'results/<arm>.json n_targets_paired',
    'n_seeds': 'results/<arm>.json _meta.seeds',
    'cohort': 'results/<arm>.json _meta.cohort',
    'cohort_name': 'results/<arm>.json _meta.cohort_name, absent for the arms the '
                   'registry runs on the primary cohort alone',
    'n_cohort_targets': 'results/<arm>.json _meta.n_targets (the cohort '
                        'definition\'s target count)',
    'equivalence': 'results/equivalence.json comparisons[] delta, ci90 and '
                   'verdict, for the panel arms only',
    'kind': 'results/arm_contrasts.json contrasts.<arm>.kind, the reference arm '
            'itself labelled reference',
    'differs_from_reference': 'results/arm_contrasts.json '
                              'contrasts.<arm>.differs_in',
    'comparable_with_reference': 'results/arm_contrasts.json '
                                 'contrasts.<arm>.comparable',
    'fewshot_k': 'results/<arm>.json spec.k, 0 where the spec declares no k',
    'rows_scored': 'the rows of a held-out fold the arm\'s AUROC is computed '
                   'over, by fewshot_k',
    'n_query_rows': 'the smallest and largest of results/<arm>.json '
                    'per_seed.<seed>.<target>.n over every (seed, target) cell '
                    'of the arm: the query rows it scored, one count per cell '
                    'and for a few-shot arm a mean over that cell\'s repetitions',
    'n_query_rows_withheld': 'the reason an arm carries no n_query_rows, its '
                             'per_seed holding no row count',
    'n_shot_rows': 'results/<arm>.json spec.k, the rows moved into training per '
                   'repetition, for a few-shot arm only',
    'n_shot_compounds': 'the smallest and largest n_shot_compounds of results/'
                        '<arm>.json shot_rows over every (seed, fold, '
                        'repetition) record, for a few-shot arm only',
    'n_shot_query_rows': 'the smallest and largest n_query_rows of the same '
                         'shot_rows records: the fold rows left after every row '
                         'sharing a shot compound is removed, counted per '
                         'repetition rather than averaged per cell',
    'sensitivity': 'results/<arm>.json spec of every oat_ arm and of the '
                   'baseline arm of its model: the one-at-a-time registry of '
                   'the reference configuration, outside the per-arm rows',
    'n_shot_repetitions': 'the number of shot_rows records the arm holds and '
                          'how many of them it scored, the rest having been '
                          'dropped as unscorable',
}

# the query set a row's macro AUROC is computed over. A few-shot arm scores the
# remainder of the held-out fold after k of its rows move into training, so its
# value is a post-adaptation AUROC on a smaller query set and is not on the scale
# of a zero-shot row; the macro_auroc column carries both kinds, so the query set
# and the kind are recorded per row rather than left to the column header.
ROWS_SCORED = {
    0: 'every row of the held-out fold, scored by a model that saw none of them',
    'fewshot': 'the held-out fold less every row whose compound is one of the k '
               'rows moved into training, matched by canonical SMILES, so the '
               'query set loses at least k rows and more wherever a shot '
               'compound has further rows in the fold; averaged over '
               'repetitions: a post-adaptation value on a smaller query set'
}
# what the engine records of the shots themselves: src.engine.fold stores one
# shot_rows record per (seed, fold, repetition) carrying the selected pb_index,
# the distinct compounds among them and the query rows the removal leaves, so
# both ranges below are counted from the artefact and neither is bounded.
SHOT_SOURCE = ('results/<arm>.json shot_rows, one record per (seed, fold, '
               'repetition), including the repetitions the arm dropped')
# the baseline each one-at-a-time arm varies one key against, by its model: an
# XGBoost arm is a one-factor change against the panel's XGBoost arm and not
# against the random-forest reference
SENSITIVITY_BASELINES = {'rf': 'cell_1000', 'xgb': 'xgb_morgan'}

# the graph arms record one AUROC per (seed, target) and no row count with it
NO_ROW_COUNT = ('this arm records per_seed as one AUROC per (seed, target) and '
                'no row count beside it, so the query set it scored is not in '
                'the artefact and no count is substituted')


def load(name):
    p = f'{R}/{name}.json'
    if not os.path.exists(p):
        raise FileNotFoundError(p)
    d = json.load(open(p))
    if not isinstance(d, dict) or not d or d.get('absent'):
        raise ValueError(f'{p}: incomplete result')
    return d


# The quantities the manuscript reports from the artefacts no other step and no
# figure reads, each as (artefact, dotted field path). Before this block their
# numbers could only reach the manuscript by hand. The paths are resolved
# literally: an absent key raises by name and nothing is defaulted or skipped.
# An entry whose path ends in a sequence or mapping is emitted whole.
SUPPLEMENTARY = {
    'cohort_cells': [
        'dedup.macro', 'dedup.target_se', 'dedup.seed_sd', 'dedup.n_targets',
        'dedup.median_train_rows',
        'retained.macro', 'retained.target_se', 'retained.seed_sd',
        'retained.n_targets', 'retained.median_train_rows',
        '_meta.varied', '_meta.composite_targets',
        '_meta.constituent_exclusion_identical_pairs',
    ],
    'cohort_sensitivity': [
        'declared.gates', 'declared.n_targets', 'declared.macro_auroc',
        'declared.target_se', 'spread.macro_min', 'spread.macro_max',
        'spread.range',
    ] + [f'settings.{s}.{f}' for s in ('min_n_5', 'min_n_20', 'rate_005_095',
                                       'rate_02_08')
         for f in ('n_targets', 'macro_auroc', 'target_se',
                   'difference_from_declared', 'admitted_vs_declared',
                   'excluded_vs_declared')],
    'overlap': [f'{k}.{f}' for k in ('novel', 'seen')
                for f in ('macro', 'seed_sd', 'n_folds')]
               + ['_meta.min_subset_rows'],
    'plm_scaling': ['morgan_only.macro_auroc', 'morgan_only.target_se',
                    'morgan_only.n_targets_paired', '_meta.scales']
                   + [f'esm2_{s}.{f}' for s in ('8M', '35M', '150M', '650M', '3B')
                      for f in ('macro_auroc', 'target_se', 'emb_dim')],
    'similarity_sweep': ['_meta.thresholds']
                        + [f'{p}_{t}.{f}'
                           for p in ('random_cv', 'scaffold_cv', 'loto')
                           for t in ('retained', 'dedup')
                           for f in ('n', 'frac_ge')],
    'cross_publication': ['arms', 'arm_cohorts', 'random_targets_withheld',
                          'crosspub_minus_loto.point', 'crosspub_minus_loto.ci95',
                          'random_minus_crosspub.reason',
                          '_meta.n_targets', '_meta.n_targets_random',
                          '_meta.n_paired_folds', '_meta.n_bootstrap'],
    'temporal': ['macro_auroc', 'target_se', 'seed_sd', 'n_test_rows',
                 'n_train_rows', 'n_train_rows_before_exclusion',
                 'n_test_targets_total', 'n_test_targets_evaluable',
                 'n_test_targets_single_class', 'scoreability',
                 'n_rows_excluded_embargo_year', 'n_rows_excluded_no_pub_year'],
    'tpddb_dc50': ['macro_auroc', 'target_se', 'seed_sd', 'n_targets_paired',
                   'audit.retained', 'audit.active', 'audit.targets',
                   'audit.eligible_targets', 'audit.eligible_rows'],
}

# what this table still does not carry, stated rather than left to be noticed
HAND_TRANSCRIBED = (
    'the main table itself is typeset by hand from the rows and supplementary '
    'blocks of this artefact: this step emits every quantity, not the table '
    'markup. Beyond that, three classes of value are not emitted here and are '
    'read from their own artefacts, because they are a per-unit record rather '
    'than a reported quantity: the per-target, per-seed and per-fold cells of '
    'every arm (results/<arm>.json per_seed and per_target), the drawn values '
    'of the seven figures (results/figure_statistics.json, which the renderer '
    'checks is onto the figure set), and the per-trial hyperparameter records '
    '(results/hpo_trials.json and the digest-gated study databases). The '
    'multiplicity family, the equivalence panel, the protocol ladder, the '
    'factorial marginals, the arm contrasts and the corpus composition are '
    'reported from results/multiplicity.json, results/equivalence.json, '
    'results/contrasts.json, results/arm_contrasts.json and '
    'results/corpus.json, which the rows above already read or which carry '
    'their own declared field paths.')


def _field(d, path, name):
    """One dotted field of an artefact, or a named error. No default."""
    cur = d
    for i, key in enumerate(path.split('.')):
        if not isinstance(cur, dict) or key not in cur:
            raise KeyError(
                f'results/{name}.json carries no {path!r} (stopped at '
                f'{".".join(path.split(".")[:i + 1])!r}): the manuscript '
                f'reports this quantity, so a missing field is a changed '
                f'artefact and not an absent value. Re-derive SUPPLEMENTARY in '
                f'experiments/script_23_main_table.py.')
        cur = cur[key]
    return cur


def supplementary():
    """Every quantity of the artefacts no other step reads, with its source."""
    out = {}
    for name, paths in SUPPLEMENTARY.items():
        d = load(name)
        if len(paths) != len(set(paths)):
            raise ValueError(f'{name}: SUPPLEMENTARY names a field twice')
        out[name] = dict(
            source=f'results/{name}.json',
            quantities={p: dict(value=_field(d, p, name),
                                source=f'results/{name}.json {p}')
                        for p in paths})
    return dict(
        scope='the artefacts of the step registry that no other step and no '
              'figure reads: their numbers would otherwise reach the manuscript '
              'by hand. Every entry carries the artefact field path it was read '
              'from and nothing here is recomputed.',
        n_artefacts=len(out), n_quantities=sum(len(v['quantities'])
                                               for v in out.values()),
        artefacts=out, hand_transcribed=HAND_TRANSCRIBED)


def one_at_a_time(rows, specs):
    """The one-at-a-time sensitivity registry: every oat_ arm beside the
    baseline arm of its own model, with the specification key it changes and the
    two values of that key, so the sensitivity of the reference configuration to
    one factor at a time is read off arms already run.

    The baseline of an XGBoost arm is the XGBoost arm of the panel, not the
    random-forest reference: against the reference an XGBoost arm changes the
    model and every one of its parameters, and no single factor would be
    isolated. The keys are the representation axes of script_08's _axes, which
    fills every default, so an arm that states a default explicitly does not
    count as changing it; an arm whose name declares one factor and whose
    specification changes another number of them is a registry fault and
    raises."""
    from experiments.script_08_contrasts import _axes
    arms, combined = {}, {}
    for row in rows:
        arm = row['arm']
        if not arm.startswith('oat_'):
            continue
        model = specs[arm].get('model', 'rf')
        if model not in SENSITIVITY_BASELINES:
            raise ValueError(f'{arm}: model {model!r} has no declared baseline '
                             f'arm, so the factor it varies is not isolated')
        base = SENSITIVITY_BASELINES[model]
        (mine_protocol, mine), (base_protocol, theirs) = (
            _axes(specs[arm]), _axes(specs[base]))
        if mine_protocol != base_protocol:
            raise ValueError(f'{arm}: evaluated differently from {base} '
                             f'({mine_protocol} against {base_protocol}), so it '
                             f'varies no representation factor alone')
        changed = sorted(k for k in set(mine) | set(theirs)
                         if mine.get(k, 'absent') != theirs.get(k, 'absent'))
        entry = dict(
            baseline=base, macro_auroc=row['macro_auroc'],
            baseline_macro_auroc=next(r['macro_auroc'] for r in rows
                                      if r['arm'] == base),
            # 'absent' where the axis is not set at all, so a key the library
            # defaults is not reported as a null value
            varies={k: dict(arm=mine.get(k, 'absent'),
                            baseline=theirs.get(k, 'absent'))
                    for k in changed})
        (arms if len(changed) == 1 else combined)[arm] = entry
    off = {a: sorted(e['varies']) for a, e in combined.items()
           if a != 'oat_all_defaults'}
    if off or 'oat_all_defaults' not in combined:
        raise ValueError(
            f'the one-at-a-time registry holds {off or "no oat_all_defaults arm"}'
            f': every oat_ arm but oat_all_defaults must change exactly one '
            f'specification key against the baseline arm of its model')
    return dict(
        baselines=dict(SENSITIVITY_BASELINES),
        definition='each arm is the baseline specification of its model with one '
                   'key changed, evaluated on the same cohort, folds, targets '
                   'and seeds; varies gives that key with the arm\'s value and '
                   'the baseline\'s, and the two macro AUROCs are the rows\' own',
        n_one_at_a_time=len(arms), arms=arms,
        combined=dict(
            scope='arms changing more than one key at once, reported apart from '
                  'the one-at-a-time set because no single factor is isolated '
                  'in them',
            arms=combined),
        comparability='every arm here is comparable with its baseline on the '
                      'terms under comparability above; the paired difference '
                      'of each against the reference arm, where the two are '
                      'comparable, is in results/arm_contrasts.json and is not '
                      'repeated here',
        source='results/<arm>.json spec of each arm and of its baseline, and the '
               'macro_auroc of the rows above')


def main():
    contrasts, eq = load('contrasts'), load('equivalence')
    ac = load('arm_contrasts')
    arms = contrasts['arms']
    if ac['reference'] != eq['reference']:
        raise ValueError('results/arm_contrasts.json and results/equivalence.json '
                         'name different reference arms')
    kinds = {a: c['kind'] for a, c in ac['contrasts'].items()}
    comparable = {a: c['comparable'] for a, c in ac['contrasts'].items()}
    differs = {a: c['differs_in'] for a, c in ac['contrasts'].items()}
    unlisted = sorted(set(arms) - set(kinds) - {ac['reference']})
    if unlisted:
        raise ValueError(f'no arm_contrasts row for {unlisted}, so those rows '
                         f'would carry no kind')
    verdicts = {r['comparison'].removesuffix('_vs_' + eq['reference']): r
                for r in eq['comparisons']}
    unknown = sorted(set(verdicts) - set(arms))
    if unknown:
        raise ValueError(f'the equivalence panel names arms no level exists for: '
                         f'{unknown}')
    rows, specs = [], {}
    for arm, level in arms.items():
        d = load(arm)
        if d['macro_auroc'] != level['macro_auroc']:
            raise ValueError(
                f'{arm}: results/{arm}.json reports macro_auroc '
                f'{d["macro_auroc"]} and results/contrasts.json '
                f'{level["macro_auroc"]}; the table would quote two values')
        for field in ('mean_ap', 'ap_seed_sd'):
            if field not in d:
                raise ValueError(f'{arm}: results/{arm}.json carries no {field}, '
                                 f'so the table would report AUROC alone for it')
        m = d['_meta']
        row = dict(arm=arm, macro_auroc=d['macro_auroc'],
                   mean_ap=d['mean_ap'], ap_seed_sd=d['ap_seed_sd'],
                   estimate=level['estimate'], n_units=level['n_units'],
                   n_folds_scored=d['n_targets_paired'],
                   n_seeds=len(m['seeds']), cohort=m['cohort'],
                   n_cohort_targets=m['n_targets'])
        if 'cohort_name' in m:
            row['cohort_name'] = m['cohort_name']
        specs[arm] = d.get('spec') or {}
        k = int(specs[arm].get('k', 0) or 0)
        row['fewshot_k'] = k
        row['rows_scored'] = ROWS_SCORED['fewshot' if k else 0]
        # the query set the row's AUROC was computed over, as the arm recorded it
        # per target and per seed: one count for a zero-shot arm, a range for a
        # few-shot arm, whose count is a mean over the repetitions of a cell
        cells = [cell for seed in d['per_seed'].values()
                 for cell in seed.values()]
        if all(isinstance(cell, dict) and 'n' in cell for cell in cells):
            counts = [cell['n'] for cell in cells]
            row['n_query_rows'] = dict(min=min(counts), max=max(counts))
        else:
            row['n_query_rows_withheld'] = NO_ROW_COUNT
        if k:
            row['n_shot_rows'] = k
            shots = [rec for seed in d['shot_rows'].values()
                     for fold in seed.values() for rec in fold]
            if not shots:
                raise ValueError(f'{arm}: fewshot_k is {k} but results/{arm}.json '
                                 f'records no shot_rows, so the shot compounds '
                                 f'and query rows it drew are not in the artefact')
            compounds = [rec['n_shot_compounds'] for rec in shots]
            queries = [rec['n_query_rows'] for rec in shots]
            row['n_shot_compounds'] = dict(min=min(compounds), max=max(compounds))
            row['n_shot_query_rows'] = dict(min=min(queries), max=max(queries))
            row['n_shot_repetitions'] = dict(
                recorded=len(shots), scored=sum(rec['scored'] for rec in shots))
        if arm == ac['reference']:
            row['kind'] = 'reference'
        else:
            row['kind'] = kinds[arm]
            row['comparable_with_reference'] = comparable[arm]
            row['differs_from_reference'] = differs[arm]
        # an arm carries either the interval or the recorded reason it has none
        if 'macro_auroc_ci95' in level:
            row['ci95'] = level['macro_auroc_ci95']
            row['bootstrap_seed'] = level['bootstrap_seed']
        else:
            row['interval_withheld'] = level['interval_withheld']
            row['fold_min'], row['fold_max'] = level['fold_min'], level['fold_max']
        if arm in verdicts:
            v = verdicts[arm]
            row['equivalence'] = dict(
                reference=eq['reference'], delta=v['delta'], ci90=v['ci90'],
                verdict=v['verdict'], n_targets=v['n_targets'])
        rows.append(row)

    if SENSITIVITY_BASELINES['rf'] != ac['reference']:
        raise ValueError(f'the sensitivity baseline of the forest arms is '
                         f'{SENSITIVITY_BASELINES["rf"]} and the reference arm '
                         f'is {ac["reference"]}')
    sensitivity = one_at_a_time(rows, specs)
    judged = [r for r in rows if 'equivalence' in r]
    tally = {verdict: sum(r['equivalence']['verdict'] == verdict for r in judged)
             for verdict in ('equivalent', 'inconclusive', 'different')}
    res = dict(
        rows=rows, n_rows=len(rows),
        order='the ARMS registry order of reproduce.py, each arm on every cohort '
              'it is registered for, then the two graph arms, as results/'
              'contrasts.json lists them under arms',
        interval=dict(
            level=95,
            method='the target-clustered percentile bootstrap declared under '
                   'intervals in results/contrasts.json; ci95 here is that '
                   'artefact\'s arms.<arm>.macro_auroc_ci95 verbatim',
            withheld='an arm whose folds are too few for a resampled interval '
                     'carries interval_withheld with fold_min and fold_max '
                     'instead of ci95, and no interval is substituted'),
        equivalence=dict(
            reference=eq['reference'], sesoi=eq['sesoi'], rule=eq['rule'],
            n_judged=len(judged), verdicts=tally,
            scope='the declared architecture panel only; every other arm carries '
                  'no verdict field because no equivalence comparison was made '
                  'for it',
            regime_scope=eq['training_regimes']['scope']),
        scoring=dict(
            rows_scored=ROWS_SCORED,
            shots=SHOT_SOURCE,
            average_precision='mean_ap is the average precision of the same '
                              'predictions the row\'s macro AUROC is taken over, '
                              'aggregated the same way: the mean over the arm\'s '
                              'scored folds, then over seeds, with ap_seed_sd its '
                              'across-seed dispersion. It is reported beside '
                              'AUROC because it is the prevalence-sensitive view '
                              'of the same ranking and is not comparable across '
                              'folds of differing positive rate, which AUROC is',
            kind_definition=ac['kind_definition'],
            comparability=ac['comparability'],
            header_note='macro_auroc is not one estimand across rows: a row with '
                        'fewshot_k above zero reports a post-adaptation AUROC '
                        'over the query set rows_scored names, and a row at '
                        'fewshot_k zero reports a zero-shot AUROC over every row '
                        'of the held-out fold. Two rows are comparable only on '
                        'the terms under comparability; kind and '
                        'differs_from_reference say how each row differs from '
                        'the reference arm'),
        sensitivity=sensitivity,
        supplementary=supplementary(),
        field_sources=FIELD_SOURCES,
        provenance='every field is read from the artefact named in '
                   'field_sources; nothing in this table is recomputed from the '
                   'per-target values and nothing is rounded here. n_query_rows '
                   'is the minimum and maximum of the per-cell counts the arm '
                   'recorded, the only aggregation performed here',
        _meta=dict(sources=['results/contrasts.json', 'results/equivalence.json',
                            'results/arm_contrasts.json',
                            'results/<arm>.json for every arm listed',
                            *(f'results/{n}.json' for n in SUPPLEMENTARY)],
                   **versions()))
    json.dump(res, open(OUT, 'w'), indent=1)
    print(f'wrote {OUT}: {len(rows)} arms, {len(judged)} with an equivalence '
          f'verdict {tally}, {res["supplementary"]["n_quantities"]} '
          f'supplementary quantities over '
          f'{res["supplementary"]["n_artefacts"]} artefacts', file=sys.stderr)


if __name__ == '__main__':
    main()
