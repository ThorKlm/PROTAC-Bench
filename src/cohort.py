"""Evaluation cohort for PROTAC-Bench: one definition, imported by every runner.

Folds are the LOTO-eligible targets carrying a single UniProt accession. For
each fold the training rows exclude any row whose target label shares an
accession with the held-out label, and any row whose SMILES occurs among the
held-out target's rows, since a compound assayed against several targets
otherwise appears in both splits with only its annotation differing.
"""
import json
import numpy as np
import pandas as pd

DEFINITION = dict(cohort='loto_single_accession', min_n=10, min_rate=0.1,
                  max_rate=0.9, constituent_excluded=True, smiles_dedup=True)

# the eligibility gates of DEFINITION on their own, as load(gates=...) and
# get_eligible_targets take them: imported wherever a runner needs the declared
# gates, so no script retypes them
GATES = {k: DEFINITION[k] for k in ('min_n', 'min_rate', 'max_rate')}

CONSTITUENT_EFFECT = ('the accession rule removes a training row only when its target '
                      'shares an accession with a held-out target without being that '
                      'target. With composite_targets empty it is the identity on every '
                      'fold held out by target, so on those folds this cohort differs '
                      'from the exclusions-off cohort by SMILES deduplication alone; it '
                      'removes rows on a fold whose held-out set spans several targets, '
                      'which here is the three E3-ligase folds, CRBN, VHL and a '
                      'residual Other group, where the arm sets constituent=False')

# The measurement behind CONSTITUENT_EFFECT, per E3-defined fold: the training
# rows the accession rule leaves, and the rows left without it, at the suite's
# deduplication setting. reproduce.preflight() re-measures and compares these, so
# the effect is a checked number rather than prose alone.
CONSTITUENT_EFFECT_E3_ROWS = dict(CRBN=(272, 1241), Other=(1961, 2974),
                                  VHL=(558, 2037))

def load(data='data/protac_bench.csv', folds='data/loto_folds.json', gates=None):
    df = pd.read_csv(data)
    tg = df.target_uniprot.astype(str).values
    smi = df.smiles.astype(str).values
    y = df.label.values.astype(int)
    if gates is None:
        f = json.load(open(folds))
        eligible = sorted(f if isinstance(f, list) else f.keys())
    else:
        from src.data_utils import get_eligible_targets  # gates varied only for the declared sensitivity analysis
        eligible = get_eligible_targets(df, **gates)
    cons = {t: frozenset(t.split('/')) for t in set(tg)}
    cohort = [t for t in eligible if len(cons[t]) == 1]
    return dict(df=df, tg=tg, smi=smi, y=y, cons=cons, cohort=cohort,
                eligible=eligible, gates=gates)

def composite_targets(c):
    """Corpus targets whose label carries more than one accession: the targets on
    which the accession rule can remove a row a held-out mask would keep."""
    return sorted(t for t, a in c['cons'].items() if len(a) > 1)

def train_mask(te, c, constituent=True, dedup=True, family=False):
    """Training rows for an arbitrary held-out mask.

    Both exclusions are relative to the held-out set rather than to a single
    label, so any target-based fold family gets them. They are flags because
    the accession rule is meaningful only when the held-out set is defined by
    target: on an E3-defined fold it holds out rows from most targets and would
    remove nearly the whole training set, inverting the design of the analysis.
    """
    tr = ~te
    if constituent:
        held = frozenset().union(*(c['cons'][u] for u in set(c['tg'][te]))) \
            if te.any() else frozenset()
        tr = ~np.isin(c['tg'], [u for u, a in c['cons'].items() if a & held])
    if dedup:
        tr = tr & ~np.isin(c['smi'], c['smi'][te])
    if family:
        from src.families import FAMILY_MAP
        groups = np.array([FAMILY_MAP[t] for t in c['tg']])
        held = set(groups[te])
        if len(held) != 1 or "Other" in held:
            raise ValueError("Invalid held-out family")
        tr &= ~np.isin(groups, list(held))
    return tr

def masks(t, c, **kw):
    """Training and test row masks for fold t: the single-target special case."""
    te = c['tg'] == t
    return train_mask(te, c, **kw), te

def usable_mask(te, c, **kw):
    tr = train_mask(te, c, **kw)
    return (len(np.unique(c['y'][te])) > 1) and (len(np.unique(c['y'][tr])) > 1)

def usable(t, c, **kw):
    return usable_mask(c['tg'] == t, c, **kw)

def folds_from_file(c, path, key='test_indices'):
    """Folds from a released fold file whose entries list row indices.

    A negative index selects from the end of the corpus under NumPy and would
    hold out a row the file does not name, a repeated index is a held-out set
    that is not what it lists, and an index beyond the corpus is a fold file
    written against another corpus. All three are refused by name."""
    d = json.load(open(path))
    n = len(c['tg'])
    out = []
    for nm, v in d.items():
        if nm == '_meta': continue
        idx = np.asarray(v[key] if isinstance(v, dict) else v, int)
        if (idx < 0).any():
            raise ValueError(f'{path}: fold {nm} holds negative row indices '
                             f'{sorted(set(idx[idx < 0].tolist()))}')
        if (idx >= n).any():
            raise ValueError(f'{path}: fold {nm} holds row indices at or beyond '
                             f'the {n} corpus rows: '
                             f'{sorted(set(idx[idx >= n].tolist()))}')
        if len(set(idx.tolist())) != len(idx):
            seen, repeated = set(), set()
            for i in idx.tolist():
                (repeated if i in seen else seen).add(i)
            raise ValueError(f'{path}: fold {nm} holds duplicate row indices '
                             f'{sorted(repeated)}')
        te = np.zeros(n, bool)
        te[idx] = True
        out.append((nm, te))
    return out

def folds_e3(c):
    e = c['df'].e3_type.astype(str).values
    return [(g, e == g) for g in sorted(set(e))]

def meta(c, seeds, split=None, n_folds=None, exclusions=None, cohort_name=None):
    m = dict(seeds=list(seeds), n_targets=len(c['cohort']), **DEFINITION,
             composite_targets=composite_targets(c),
             constituent_exclusion_effect=CONSTITUENT_EFFECT)
    if c.get('gates'): m.update(c['gates'])  # record varied gates; DEFINITION stays the primary default
    if split: m['cohort'] = split
    if cohort_name: m['cohort_name'] = cohort_name
    if n_folds is not None: m['n_folds'] = n_folds
    if exclusions is not None:
        m['constituent_excluded'] = bool(exclusions.get('constituent', True))
        m['smiles_dedup'] = bool(exclusions.get('dedup', True))
    if exclusions is not None and exclusions.get('family'):
        m['family_excluded'] = True
    return m
