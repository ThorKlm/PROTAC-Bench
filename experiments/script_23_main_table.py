#!/usr/bin/env python
"""The main table's fields, assembled from the artefacts of the same run.

One row per evaluated arm, each field read from a named artefact field so no
reported number is retyped: the macro AUROC, its target-clustered bootstrap
interval (or the recorded reason an arm carries none), the equivalence verdict
where the arm is in the declared panel, the seed count, the cohort it was
evaluated on with the number of folds scored, and the kind of arm with the query
set its AUROC was computed over, since the column holds zero-shot and
post-adaptation values alike. Nothing is computed here that an
artefact does not already hold; the only arithmetic is the agreement check
between the macro AUROC an arm reports and the one the interval was drawn
around. Written to results/main_table.json.
"""
import json, os, sys
sys.path.insert(0, '.')
from src.engine import versions

R = 'results'
OUT = f'{R}/main_table.json'

# every field of a row and the artefact field it is read from
FIELD_SOURCES = {
    'macro_auroc': 'results/<arm>.json macro_auroc',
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
                   'over, by fewshot_k; the count itself is per target and per '
                   'seed in results/<arm>.json per_seed.<seed>.<target>.n, which '
                   'this table does not aggregate',
}

# the query set a row's macro AUROC is computed over. A few-shot arm scores the
# remainder of the held-out fold after k of its rows move into training, so its
# value is a post-adaptation AUROC on a smaller query set and is not on the scale
# of a zero-shot row; the macro_auroc column carries both kinds, so the query set
# and the kind are recorded per row rather than left to the column header.
ROWS_SCORED = {
    0: 'every row of the held-out fold, scored by a model that saw none of them',
    'fewshot': 'the held-out fold less the k rows moved into training, averaged '
               'over repetitions: a post-adaptation value on a smaller query set'
}


def load(name):
    p = f'{R}/{name}.json'
    if not os.path.exists(p):
        raise FileNotFoundError(p)
    d = json.load(open(p))
    if not isinstance(d, dict) or not d or d.get('absent'):
        raise ValueError(f'{p}: incomplete result')
    return d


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
    rows = []
    for arm, level in arms.items():
        d = load(arm)
        if d['macro_auroc'] != level['macro_auroc']:
            raise ValueError(
                f'{arm}: results/{arm}.json reports macro_auroc '
                f'{d["macro_auroc"]} and results/contrasts.json '
                f'{level["macro_auroc"]}; the table would quote two values')
        m = d['_meta']
        row = dict(arm=arm, macro_auroc=d['macro_auroc'],
                   estimate=level['estimate'], n_units=level['n_units'],
                   n_folds_scored=d['n_targets_paired'],
                   n_seeds=len(m['seeds']), cohort=m['cohort'],
                   n_cohort_targets=m['n_targets'])
        if 'cohort_name' in m:
            row['cohort_name'] = m['cohort_name']
        k = int(d.get('spec', {}).get('k', 0) or 0)
        row['fewshot_k'] = k
        row['rows_scored'] = ROWS_SCORED['fewshot' if k else 0]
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
                  'for it'),
        scoring=dict(
            rows_scored=ROWS_SCORED,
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
        field_sources=FIELD_SOURCES,
        provenance='every field is read from the artefact named in '
                   'field_sources; nothing in this table is recomputed from the '
                   'per-target values and nothing is rounded here',
        _meta=dict(sources=['results/contrasts.json', 'results/equivalence.json',
                            'results/arm_contrasts.json',
                            'results/<arm>.json for every arm listed'],
                   **versions()))
    json.dump(res, open(OUT, 'w'), indent=1)
    print(f'wrote {OUT}: {len(rows)} arms, {len(judged)} with an equivalence '
          f'verdict {tally}', file=sys.stderr)


if __name__ == '__main__':
    main()
