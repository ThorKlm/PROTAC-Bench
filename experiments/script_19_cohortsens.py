"""Reference sensitivity to cohort eligibility gates."""
import json, os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if __name__ != '__main__':
    raise ImportError('this module runs top-level work on import; run as a script')
from src.seeds import CANONICAL
from src.cohort import load, DEFINITION, GATES
from src.engine import run
from src.data_utils import compute_morgan, MORGAN_BITS, MORGAN_RADIUS
from reproduce import ARMS

SEEDS = CANONICAL
OUT = 'results/cohort_sensitivity.json'
REF_ARM = 'cell_1000'
DECLARED = f'results/{REF_ARM}.json'  # the committed reference arm over the primary cohort, reused
# the reference configuration is the registry's own entry, not a copy of it
REF_SPEC = next(spec for nm, spec, *_ in ARMS if nm == REF_ARM)
# one factor varied at a time, around the declared gates: min_n alone, or the
# activity-rate pair, which is one factor with two bounds
SETTINGS = [('min_n_5', dict(GATES, min_n=5)),
            ('min_n_20', dict(GATES, min_n=20)),
            ('rate_005_095', dict(GATES, min_rate=0.05, max_rate=0.95)),
            ('rate_02_08', dict(GATES, min_rate=0.2, max_rate=0.8))]
for _name, _gates in SETTINGS:
    _moved = {k for k, v in _gates.items() if v != GATES[k]}
    if not _moved or not (_moved <= {'min_n'} or _moved <= {'min_rate', 'max_rate'}):
        raise ValueError(f'{_name} is not a one-factor variation of {GATES}')


def compute(name, gates, X, Xa, dec_macro, dec_set):
    c = load(gates=gates)
    res = run(name, REF_SPEC, c, X, Xa, SEEDS, out=None, store=False)
    macro = float(np.mean(list(res["per_target"].values())))
    part = dict(
        gates=gates, n_targets=len(c['cohort']),
        macro_auroc=macro, target_se=res['target_se'],
        per_target_sd=res['per_target_sd'], seed_sd=res['seed_sd'],
        difference_from_declared=macro - dec_macro,
        elapsed_min=res['elapsed_min'], n_targets_paired=res['n_targets_paired'],
        admitted_vs_declared=sorted(set(c['cohort']) - dec_set),  # targets this setting adds
        excluded_vs_declared=sorted(dec_set - set(c['cohort'])),  # declared targets it drops
        per_seed_macro=res['per_seed_macro'],
        # the per-target values macro_auroc, per_target_sd and target_se are
        # computed from; without them no reported figure here is checkable
        per_target=res['per_target'],
        # the unrounded seed x target cells, so seed_sd is rebuilt exactly and
        # not from the four-decimal per_seed_macro
        per_seed=res['per_seed'])
    print(f'{name}: gates {gates} n_targets {part["n_targets"]} macro {part["macro_auroc"]} '
          f'target_se {part["target_se"]} diff {part["difference_from_declared"]} '
          f'elapsed {part["elapsed_min"]}m', flush=True)
    return part


def assemble(dec, dec_macro, dec_cohort, settings):
    macros = [dec_macro] + [s['macro_auroc'] for s in settings.values()]
    spread = max(macros) - min(macros)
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
            descriptive=True),
        declared=dict(
            gates=dict(min_n=DEFINITION['min_n'], min_rate=DEFINITION['min_rate'],
                       max_rate=DEFINITION['max_rate']),
            n_targets=len(dec_cohort), macro_auroc=dec_macro,
            target_se=float(dec['target_se']), per_target_sd=float(dec['per_target_sd']),
            seed_sd=float(dec['seed_sd']), source=DECLARED + ' (same-run reference)',
            difference_from_declared=0.0),
        settings=settings,
        spread=dict(macro_min=round(min(macros), 4), macro_max=round(max(macros), 4),
                    range=spread))
    json.dump(out, open(OUT, 'w'), indent=1)
    print(f"Wrote {OUT}: {len(settings)} settings, spread {spread}", flush=True)


dec = json.load(open(DECLARED))
dec_macro = float(np.mean(list(dec["per_target"].values())))
base = load()
dec_cohort = base["cohort"]
X = np.ascontiguousarray(compute_morgan(list(base["smi"])))
settings = {
    nm: compute(nm, gates, X, None, dec_macro, set(dec_cohort))
    for nm, gates in SETTINGS
}
assemble(dec, dec_macro, dec_cohort, settings)
