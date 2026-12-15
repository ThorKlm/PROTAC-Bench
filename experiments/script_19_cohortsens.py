"""Declared sensitivity analysis over the cohort eligibility gates.

The primary cohort gates (min_n=10, activity rate in [0.1, 0.9]) are the suite's
one load-bearing arbitrary choice: they decide which of the 173 targets become
evaluable, and the minimum row count sits at the per-target density median. This
script holds the reference arm fixed (Morgan 2048 radius 2, random forest, the
full canonical seed list) and varies the gates one factor at a time, so the
reference value can be read against the gates it rests on. The primary definition
in src/cohort.py is unchanged and remains the default everywhere; the declared
setting itself is reused from results/cell_1000.json, not recomputed.

Each setting evaluates a different set of targets, so the differences are
descriptive: no paired statistic or equivalence test applies across settings.

Run one setting per invocation (its name as the sole argument) to cache it, then
run with no argument to assemble results/cohort_sensitivity.json from the cache.
"""
import json, os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if __name__ != '__main__':
    raise ImportError('this module runs top-level work on import; run as a script')
from src.seeds import CANONICAL
from src.cohort import load, DEFINITION
from src.engine import run
from src.data_utils import compute_morgan, load_admet, MORGAN_BITS, MORGAN_RADIUS

SEEDS = CANONICAL
OUT = 'results/cohort_sensitivity.json'
PARTS = 'results/cohort_sensitivity_parts'  # per-setting cache so a long run resumes and survives a stop
DECLARED = 'results/cell_1000.json'  # the committed reference arm over the primary cohort, reused
EQUIVALENCE = 'results/equivalence.json'  # the equivalence panel, read for the suite's reported resolution
REF_SPEC = dict(morgan=True, warhead=False, admet=False, k=0, reps=5)  # the reference cell_1000 configuration
# one factor varied at a time; the held factor stays at the declared value
SETTINGS = [('min_n_5', dict(min_n=5, min_rate=0.1, max_rate=0.9)),
            ('min_n_20', dict(min_n=20, min_rate=0.1, max_rate=0.9)),
            ('rate_005_095', dict(min_n=10, min_rate=0.05, max_rate=0.95)),
            ('rate_02_08', dict(min_n=10, min_rate=0.2, max_rate=0.8))]


def compute(name, gates, X, Xa, dec_macro, dec_set):
    c = load(gates=gates)
    res = run(name, REF_SPEC, c, X, Xa, SEEDS, out=None, store=False)
    part = dict(
        gates=gates, n_targets=len(c['cohort']),
        macro_auroc=res['macro_auroc'], target_se=res['target_se'],
        per_target_sd=res['per_target_sd'], seed_sd=res['seed_sd'],
        difference_from_declared=round(res['macro_auroc'] - dec_macro, 4),
        elapsed_min=res['elapsed_min'], n_targets_paired=res['n_targets_paired'],
        admitted_vs_declared=sorted(set(c['cohort']) - dec_set),  # targets this setting adds
        excluded_vs_declared=sorted(dec_set - set(c['cohort'])),  # declared targets it drops
        per_seed_macro=res['per_seed_macro'])
    json.dump(part, open(f'{PARTS}/{name}.json', 'w'), indent=1)
    print(f'{name}: gates {gates} n_targets {part["n_targets"]} macro {part["macro_auroc"]} '
          f'target_se {part["target_se"]} diff {part["difference_from_declared"]} '
          f'elapsed {part["elapsed_min"]}m', flush=True)
    return part


def assemble(dec, dec_macro, dec_cohort):
    median_half_width = json.load(open(EQUIVALENCE))['resolution']['median_half_width']
    settings = {nm: json.load(open(f'{PARTS}/{nm}.json')) for nm, _ in SETTINGS}
    macros = [dec_macro] + [s['macro_auroc'] for s in settings.values()]
    spread = round(max(macros) - min(macros), 4)
    out = dict(
        _meta=dict(
            analysis='cohort_eligibility_gate_sensitivity', seeds=list(SEEDS),
            reference_arm='cell_1000', reference_spec=REF_SPEC,
            morgan_bits=MORGAN_BITS, radius=MORGAN_RADIUS,
            primary_definition=DEFINITION, primary_unchanged=True,
            primary_note='the primary cohort definition is unchanged and remains the default everywhere; '
                         'these gates are varied only for this analysis',
            non_paired_note='each setting evaluates a different set of targets, so the differences are '
                            'descriptive; no equivalence test or paired statistic applies across settings',
            resolution_median_half_width=median_half_width),
        declared=dict(
            gates=dict(min_n=DEFINITION['min_n'], min_rate=DEFINITION['min_rate'],
                       max_rate=DEFINITION['max_rate']),
            n_targets=len(dec_cohort), macro_auroc=dec_macro,
            target_se=float(dec['target_se']), per_target_sd=float(dec['per_target_sd']),
            seed_sd=float(dec['seed_sd']), source=DECLARED + ' (committed, reused not recomputed)',
            difference_from_declared=0.0),
        settings=settings,
        spread=dict(macro_min=round(min(macros), 4), macro_max=round(max(macros), 4),
                    range=spread, resolution_median_half_width=median_half_width,
                    stable_at_resolution=bool(spread <= median_half_width)))
    json.dump(out, open(OUT, 'w'), indent=1)
    print(f'wrote {OUT}: {len(settings)} settings, declared reused; spread {spread} '
          f'vs resolution {median_half_width} stable={out["spread"]["stable_at_resolution"]}', flush=True)


os.makedirs(PARTS, exist_ok=True)
dec = json.load(open(DECLARED))
dec_macro = float(dec['macro_auroc'])
base = load()  # the declared primary cohort and the shared corpus view
dec_cohort = base['cohort']
dec_set = set(dec_cohort)
requested = sys.argv[1:] or [nm for nm, _ in SETTINGS]
gates_by_name = dict(SETTINGS)
todo = [nm for nm in requested if not os.path.exists(f'{PARTS}/{nm}.json')]
if todo:
    X = np.ascontiguousarray(compute_morgan(list(base['smi'])))  # Morgan 2048 r2, built once per run
    Xa = load_admet()
    for nm in todo:
        compute(nm, gates_by_name[nm], X, Xa, dec_macro, dec_set)
if all(os.path.exists(f'{PARTS}/{nm}.json') for nm, _ in SETTINGS):
    assemble(dec, dec_macro, dec_cohort)
else:
    print('cache incomplete; rerun remaining settings before assembly', flush=True)
