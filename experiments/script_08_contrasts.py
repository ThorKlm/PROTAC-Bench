#!/usr/bin/env python
"""Paired contrasts over the target cohort, computed once from the arm
artefacts. Four products: results/contrasts.json (the ladder deltas against the
reference cell, the factorial marginals, and the few-shot deltas against k=0,
each a two-sided Wilcoxon signed-rank test on the per-target AUROCs, and, with
the family-subset deltas, the protocol-ladder contrast and every arm's own macro
AUROC, each carrying a
marginal target-clustered bootstrap interval declared under `intervals`);
results/multiplicity.json (the declared family of paired tests under Benjamini-
Hochberg FDR); results/equivalence.json (the architecture-panel absence
claim as interval-based equivalence verdicts against a declared margin); and
results/arm_contrasts.json (every registered arm against the reference arm as
a descriptive paired difference with its interval, withheld where the two are
not comparable; outside the multiplicity family).
No model is fit; everything is recomputed from stored per-target AUROCs.
"""
import hashlib, json, glob, os, sys
import numpy as np
sys.path.insert(0, '.')
from scipy.stats import wilcoxon, norm
from src.engine import versions, RF, XGB, KNN_K
from src.data_utils import MORGAN_BITS, MORGAN_RADIUS
from src.seeds import CANONICAL

R = 'results'

# multiplicity: the false-discovery rate is the right control for a family of
# exploratory contrasts where some true effects are expected
MULT_LEVEL = 0.05
# the declared family: 2 ladder steps + 4 few-shot k contrasts + 4 banded-vs-random
# + 4 random-vs-k0 + 4 non-kinase family subsets. Asserted in multiplicity() so an
# arm-set change fails loudly instead of silently renumbering every q-value, which
# depends on the family size through the Benjamini-Hochberg rank.
MULT_FAMILY_SIZE = 18
# C0_all is the all-target reference row of the family-subset analysis and is the
# same paired test as ladder:cell_1110_vs_C0 -- the same difference vector over the
# same 52 targets, so the same p to the last digit. It is reported in
# results/nonkinase.json and is not counted a second time in this family.
MULT_NONKINASE_EXCLUDED = ('C0_all',)
MULT_CITE = ('Benjamini & Hochberg, Controlling the False Discovery Rate, '
             'JRSS-B 1995, doi:10.1111/j.2517-6161.1995.tb02031.x')

# equivalence: the panel's absence claim judged against a declared smallest
# effect of interest, 0.02 AUROC being the smallest difference that would alter a
# practical held-out-target screening decision
REFERENCE = 'cell_1000'
PANEL = ('xgb_morgan', 'knn_morgan', 'chemberta', 'morgan_esm', 'gin', 'bond_mpnn')
SESOI_AUROC = 0.02
TOST_ALPHA = 0.05  # one-sided alpha of each TOST test (the 90% interval); a design constant
TOST_POWER = 0.80  # target power for the powered equivalence sample size; a design constant
# the non-zero true difference of the declared planning scenario, in AUROC; a design
# constant, declared rather than taken from the observed deltas
DECLARED_DIFFERENCE = 0.01
EQ_BOOTSTRAP = 10000
EQ_SEED = CANONICAL[0]
# the matched pairs each factorial marginal averages over, given the fourteen
# released cells: 0000 and 0001 select no feature block and do not exist, so the
# M, T and A factors pair six times and K seven. Asserted in factorial() so a cell
# change fails instead of silently redefining a marginal.
FACTORIAL_CONTRASTS = dict(M=6, T=6, A=6, K=7)
# interval levels, in percent, read off one set of resamples: 95 is the usual
# two-sided level of an effect interval, 90 is the level of the equivalence panel
CI_LEVELS = (95, 90)
CI_CITE = ('Davison & Hinkley, Bootstrap Methods and their Application, CUP 1997, '
           'doi:10.1017/CBO9780511802843; Field & Welsh, Bootstrapping clustered data, '
           'JRSS-B 2007, 69(3):369-390, doi:10.1111/j.1467-9868.2007.00593.x; Efron & '
           'Tibshirani, An Introduction to the Bootstrap, Chapman & Hall 1993; Cameron, '
           'Gelbach & Miller, Rev. Econ. Stat. 2008, 90(3):414-427, '
           'doi:10.1162/rest.90.3.414; Benjamini & Yekutieli, JASA 2005, '
           '100(469):71-81, doi:10.1198/016214504000001907')
# an arm whose folds are too few for a resampled interval to be more than their
# range: the three E3-ligase folds of cross_e3 (CRBN, VHL and a residual Other
# group) have ten distinct resampled means, and at the 95% level the percentile
# interval of those is the smallest and the largest of the three values. Such an arm reports its fold values and
# their minimum and maximum, labelled descriptive, carries no interval and
# consumes no draw.
DESCRIPTIVE_ARMS = ('cross_e3',)
# arm contrasts: what a registered arm must share with the reference before a
# paired difference is computed. The fold source of the ARMS registry, named as
# the file the folds are read from.
FOLD_FILE = {None: 'data/loto_folds.json', 'retained': 'data/loto_folds.json',
             'lofo': 'data/lofo_folds.json',
             'e3': 'none: one fold per recruited-ligase group of the corpus, '
                   'CRBN, VHL and a residual Other'}
# how an arm's interval is seeded (arm_seed, arm_ci), as declared in the artefacts
ARM_GENERATOR = ('one numpy.random.RandomState per arm, seeded with bootstrap_seed as '
                 'recorded beside the interval: the first four bytes, big-endian, of '
                 'the SHA-256 digest of the UTF-8 string "<base>:<arm>", <base> being '
                 f'{EQ_SEED} and <arm> the name the arm is keyed under, drawing '
                 'rng.randint(0, n, n) once per resample. The seed depends on the '
                 'arm name alone, so an interval is unchanged by adding, removing or '
                 'reordering other arms; an arm\'s intervals in different artefacts '
                 'share its seed and so its resampled folds')
CI_ORDER = []  # the labels of the shared-generator intervals, in the order they consumed it
# the protocol ladder: the four rungs results/figures/protocol_ladder.pdf draws,
# contrasted as paired per-target differences. script_05's one() scores a target
# over its rows pooled out of fold and the two leave-one-target-out rungs hold
# out every row of the target, so the four rungs score the same rows of the same
# targets; protocol_ladder() asserts that from the recorded row counts before
# differencing. Per head: the two cross-validation rungs of the protocols
# artefact, then the exclusions-off and the primary leave-one-target-out arm.
PROTOCOL_RUNGS = ('random_cv', 'scaffold_cv', 'loto_retained', 'loto_primary')
PROTOCOL_CV_KEY = dict(random_cv='random_retained', scaffold_cv='scaffold_retained')
PROTOCOL_LADDER = dict(
    rf=('protocols', 'retained', 'cell_1000'),
    xgb=('protocols_xgb', 'xgb_morgan__retained', 'xgb_morgan'))
# a head carries a ladder only where all four rungs exist as artefacts; the heads
# of the remaining protocols artefacts are named with the missing rung rather
# than left out of the block, and are read from the artefacts on disk so a new
# head cannot be omitted silently
LADDER_UNAVAILABLE = ('no exclusions-off leave-one-target-out arm is registered '
                      'for this head, so the loto_retained rung does not exist '
                      'and no ladder is computed; the head\'s two '
                      'cross-validation rungs and its primary leave-one-target-'
                      'out arm are reported in their own artefacts')
# the two endpoints of the span the manuscript quotes as the protocol gap
PROTOCOL_SPAN = ('random_cv', 'loto_primary')
EQ_CITE = ('Lakens 2017 doi:10.1177/1948550617697177; Lakens, Scheel & Isager '
           '2018 doi:10.1177/2515245918770963; Altman & Bland BMJ 1995 '
           'doi:10.1136/bmj.311.7003.485')


def _load(name):
    p = f'{R}/{name}.json'
    if not os.path.exists(p):
        raise FileNotFoundError(p)
    return json.load(open(p))


# the two pair-count cut-offs scipy 1.18.1's method="auto" turns on, both on the
# length of the full paired vector: above EXACT_MAX_PAIRS it is asymptotic
# whatever the vector holds, and at or below PERMUTATION_MAX_PAIRS a vector the
# exact branch cannot take is resolved by exhaustive sign permutation, 2**n
# outcomes being below the permutation default's 9999 resamples there.
EXACT_MAX_PAIRS = 50
PERMUTATION_MAX_PAIRS = 13

# the paired test every family member is, declared once: both defaults are
# passed explicitly at the call site so neither is read off a library default
WILCOXON = ('two-sided paired Wilcoxon signed-rank test over the per-target '
            'differences, scipy.stats.wilcoxon at method="auto" and '
            'zero_method="wilcox". Zero differences are discarded from the '
            'statistic, so its effective n is at most n_paired, but they are '
            'not discarded from the branch decision: scipy 1.18.1 resolves '
            'method="auto" on the full paired vector, and a zero difference '
            'disqualifies the exact branch exactly as a tie does. Above 50 '
            'pairs it is asymptotic whatever the vector holds; at or below 50 '
            'it is exact when the vector carries neither a zero nor a tie among '
            'the absolute differences, an exhaustive sign permutation when it '
            'carries one and the vector is at most 13 pairs long, and '
            'asymptotic otherwise. At the 52 primary targets every contrast is '
            'therefore asymptotic unconditionally; the four target-family '
            'subsets of results/nonkinase.json, at 32, 20, 49 and 29 pairs, are '
            'the family members that can take another branch. Which of the three '
            'each contrast used is recorded beside it as wilcoxon_resolution, '
            'and a p-value is not comparable across regimes as a test '
            'statistic, only as a p-value')


def paired(a, b):
    t = sorted(set(a) & set(b))
    if len(t) < 2:
        raise ValueError("Fewer than two paired targets")
    dl = np.array([b[x] for x in t]) - np.array([a[x] for x in t])
    if not np.isfinite(dl).all():
        raise ValueError("Nonfinite paired differences")
    p = (float(wilcoxon(dl, method='auto', zero_method='wilcox')[1])
         if np.any(dl != 0) else None)  # undefined if every delta is zero
    return t, dl, p


def _resolution(dl):
    """How scipy.stats.wilcoxon at method="auto" resolved this comparison, by
    the rule WILCOXON states, with the counts it turns on. None where every
    difference is zero and no test was made.

    Both cut-offs are on the length of the full paired vector, zero differences
    included, because scipy tests d.shape[-1] before any zero is dropped; and a
    zero difference disqualifies the exact branch exactly as a tie does, because
    scipy requires neither ties nor zeros for it (scipy/stats/_wilcoxon.py,
    _wilcoxon_iv and _wilcoxon_nd, 1.18.1). The non-zero count is reported
    beside them because it is the effective n of the statistic, not of the
    branch. tests/test_validation.py checks each branch against the library."""
    n = int(len(dl))
    d = dl[dl != 0]
    if not len(d):
        return None
    tied = bool(len(np.unique(np.abs(d))) != len(d))
    zeros = n - int(len(d))
    if n > EXACT_MAX_PAIRS:
        method = 'asymptotic'
    elif not tied and not zeros:
        method = 'exact'
    elif n <= PERMUTATION_MAX_PAIRS:
        method = 'exhaustive permutation'
    else:
        method = 'asymptotic'
    return dict(n_pairs=n, n_differences=int(len(d)), n_zero_differences=zeros,
                tied_absolute_differences=tied, method=method)


def _undef(dl, p):
    """Reason a Wilcoxon p is undefined (every paired delta zero), else None."""
    return None if p is not None else f'all {len(dl)} paired deltas are zero'


def _ci(D, rng, label):
    """Marginal percentile intervals of the target-clustered bootstrap that
    equivalence() uses: targets resampled with replacement, the same resampled
    targets applied to both arms of a contrast, the point estimator recomputed on
    each resample. D is one row of per-target values (or paired differences), or
    one row per matched cell pair with NaN where a pair lacks a target."""
    D = np.atleast_2d(np.asarray(D, float))
    n = D.shape[1]
    if np.isfinite(D).all():
        v = D.mean(axis=0)
        boot = np.array([v[rng.randint(0, n, n)].mean() for _ in range(EQ_BOOTSTRAP)])
    else:
        # pairs with unequal target sets: each pair's mean over its own resampled
        # targets, then the mean over pairs, which is the marginal's estimator
        boot = np.empty(EQ_BOOTSTRAP)
        for i in range(EQ_BOOTSTRAP):
            S = D[:, rng.randint(0, n, n)]
            k = np.isfinite(S).sum(axis=1)
            if not k.all():
                raise ValueError(f'{label}: a resample left a matched pair with no target')
            boot[i] = (np.nansum(S, axis=1) / k).mean()
    return {f'ci{lv}': [float(np.percentile(boot, (100 - lv) / 2)),
                        float(np.percentile(boot, 100 - (100 - lv) / 2))]
            for lv in CI_LEVELS}


def _with_ci(row, key, D, rng, label):
    row.update({f'{key}_{lv}': iv for lv, iv in _ci(D, rng, label).items()})
    CI_ORDER.append(label)
    return row


def arm_seed(name):
    """The bootstrap seed of a named arm, a function of the name and EQ_SEED
    alone: the first four bytes, big-endian, of the SHA-256 digest of the UTF-8
    string '<EQ_SEED>:<name>'."""
    return int.from_bytes(
        hashlib.sha256(f'{EQ_SEED}:{name}'.encode()).digest()[:4], 'big')


def arm_ci(D, name, label):
    """_ci on the arm's own generator, RandomState(arm_seed(name)), so the
    interval does not depend on which other arms exist or on their order."""
    seed = arm_seed(name)
    return seed, _ci(D, np.random.RandomState(seed), label)


def contrast(ref, cur, label, rng, name):
    t, dl, p = paired(ref, cur)
    row = {'n_paired': len(t), 'n_nonzero_deltas': int(np.count_nonzero(dl)),
           f'delta_vs_{label}': round(float(dl.mean()), 4),
           f'wilcoxon_p_vs_{label}': p,
           'improved': int((dl > 0).sum()),
           'moved_gt_0p05': int((np.abs(dl) > 0.05).sum()),
           'max_gain': round(float(dl.max()), 4),
           'max_loss': round(float(dl.min()), 4)}
    row[f'wilcoxon_p_vs_{label}_resolution'] = _resolution(dl)
    if p is None: row[f'wilcoxon_p_vs_{label}_undefined'] = _undef(dl, p)
    return _with_ci(row, f'delta_vs_{label}', dl, rng, name)


def ladder(rng):
    names = ['cell_1000', 'cell_1100', 'cell_1110']
    ds = {nm: _load(nm) for nm in names}
    ref = ds['cell_1000']['per_target']
    out, prev = {}, ref
    for nm in names[1:]:
        pt = ds[nm]['per_target']
        row = contrast(ref, pt, 'C0', rng, f'ladder.{nm}.delta_vs_C0')
        shared = sorted(set(pt) & set(prev))
        row['step_vs_previous'] = round(
            float(np.mean([pt[x] - prev[x] for x in shared])), 4)
        if prev is ref:  # the first step is the delta against the reference itself
            row.update({f'step_vs_previous_ci{lv}': row[f'delta_vs_C0_ci{lv}']
                        for lv in CI_LEVELS})
        else:
            _with_ci(row, 'step_vs_previous', [pt[x] - prev[x] for x in shared],
                     rng, f'ladder.{nm}.step_vs_previous')
        out[nm] = row
        prev = pt
    return out


def _protocol_rungs(head):
    """The four rungs of one head: per rung the seed-averaged per-target AUROC
    and the rows it scored per target, over the primary arm's targets."""
    proto, retained_arm, primary_arm = PROTOCOL_LADDER[head]
    seeds = [str(s) for s in CANONICAL]
    per_seed = _load(proto)['per_seed']
    arms = {'loto_retained': _load(retained_arm), 'loto_primary': _load(primary_arm)}
    targets = sorted(arms['loto_primary']['per_target'])
    if len(targets) < 2:
        raise ValueError(f'protocol_ladder.{head}: fewer than two paired targets')
    values, rows, source = {}, {}, {}
    for rung, key in PROTOCOL_CV_KEY.items():
        per = per_seed[key]
        if sorted(per) != sorted(seeds):
            raise ValueError(f'protocol_ladder.{head}.{rung}: seed set is not the '
                             f'canonical one')
        values[rung] = {t: float(np.mean([per[s]['per_target'][t] for s in seeds]))
                        for t in targets}
        rows[rung] = {t: {per[s]['n_per_target'][t] for s in seeds} for t in targets}
        source[rung] = f'results/{proto}.json per_seed.{key}'
    for rung, d in arms.items():
        if [str(s) for s in d['_meta']['seeds']] != seeds:
            raise ValueError(f'protocol_ladder.{head}.{rung}: seed set is not the '
                             f'canonical one')
        if sorted(d['per_target']) != targets:
            raise ValueError(f'protocol_ladder.{head}.{rung}: target set differs '
                             f'from the primary arm it is contrasted with')
        values[rung] = {t: d['per_target'][t] for t in targets}
        rows[rung] = {t: {d['per_seed'][s][t]['n'] for s in seeds} for t in targets}
    source['loto_retained'] = f'results/{retained_arm}.json per_target'
    source['loto_primary'] = f'results/{primary_arm}.json per_target'
    # commensurability: every rung scores the same number of rows of a target, at
    # every seed, so the differences below are paired over the rows as well as
    # over the targets
    for t in targets:
        counts = set().union(*(rows[r][t] for r in PROTOCOL_RUNGS))
        if len(counts) != 1:
            raise ValueError(
                f'protocol_ladder.{head}: target {t} is scored over '
                f'{sorted(counts)} rows by the four rungs, so they are not the '
                f'same evaluation and no paired difference is computed')
    return targets, values, source, {t: min(rows['loto_primary'][t]) for t in targets}


def protocol_ladder():
    """The protocol contrast: each adjacent step of the ladder and each rung
    against the first, as the mean paired per-target difference with the
    target-clustered interval of arm_ci, one generator per contrast. A
    difference is later rung minus earlier, so a drop down the ladder is
    negative. No hypothesis test is made, so nothing here joins the declared
    multiplicity family of results/multiplicity.json."""
    out = {}
    for head in PROTOCOL_LADDER:
        targets, values, source, n_rows = _protocol_rungs(head)

        def difference(a, b, key):
            dl = np.array([values[b][t] - values[a][t] for t in targets])
            if not np.isfinite(dl).all():
                raise ValueError(f'protocol_ladder.{head}.{key}: nonfinite '
                                 f'paired differences')
            seed, ivs = arm_ci(dl, f'protocol_ladder.{head}.{key}',
                               f'protocol_ladder.{head}.{key}')
            return dict(earlier_rung=a, later_rung=b, n_targets=len(dl),
                        mean_paired_difference=float(dl.mean()),
                        n_improved=int((dl > 0).sum()),
                        **{f'mean_paired_difference_{lv}': iv
                           for lv, iv in ivs.items()},
                        bootstrap_seed=seed)

        first = PROTOCOL_RUNGS[0]
        out[head] = dict(
            rungs={r: dict(source=source[r], n_targets=len(targets),
                           macro_auroc=float(np.mean(list(values[r].values()))),
                           per_target=values[r])
                   for r in PROTOCOL_RUNGS},
            n_rows_scored_per_target=n_rows,
            n_rows_scored=int(sum(n_rows.values())),
            steps={f'{b}_vs_{a}': difference(a, b, f'{b}_vs_{a}')
                   for a, b in zip(PROTOCOL_RUNGS, PROTOCOL_RUNGS[1:])},
            cumulative={r: difference(first, r, f'{r}_vs_{first}')
                        for r in PROTOCOL_RUNGS[1:]})
    heads_on_disk = {('rf' if os.path.basename(p) == 'protocols.json'
                      else os.path.basename(p)[len('protocols_'):-len('.json')])
                     for p in glob.glob(f'{R}/protocols*.json')}
    return dict(
        heads=out,
        heads_without_a_ladder={h: LADDER_UNAVAILABLE
                                for h in sorted(heads_on_disk - set(PROTOCOL_LADDER))},
        rungs=list(PROTOCOL_RUNGS),
        rung_definition=dict(
            random_cv='five-fold stratified random cross-validation over the '
                      'whole corpus, each target scored over its rows pooled out '
                      'of fold (experiments/script_05_protocols.py one())',
            scaffold_cv='the same, over Murcko-scaffold folds',
            loto_retained='leave-one-target-out on the exclusions-off retained '
                          'cohort',
            loto_primary='leave-one-target-out on the primary cohort, which '
                         'differs from retained by SMILES deduplication of the '
                         'training rows'),
        commensurability='the four rungs score the same rows of the same targets '
                         'and differ in what the model trained on; the row count '
                         'per target is asserted equal across the rungs at every '
                         'seed before any difference is computed, and the target '
                         'sets and seed sets are asserted equal',
        sign='later rung minus earlier rung, so a drop down the ladder is '
             'negative; n_improved counts the targets on which the later rung is '
             'the higher',
        declared_span=dict(
            endpoints=list(PROTOCOL_SPAN),
            field=f'heads.<head>.cumulative.{PROTOCOL_SPAN[1]}',
            note='the span the manuscript quotes as the protocol gap, reported '
                 'once under cumulative rather than a second time here'),
        interval=dict(
            method='the target-clustered percentile bootstrap declared under '
                   'intervals in results/contrasts.json, the same estimator and '
                   'the same levels',
            levels=list(CI_LEVELS), n_bootstrap=EQ_BOOTSTRAP,
            generator=ARM_GENERATOR, coverage='marginal', simultaneous=False,
            multiplicity_adjusted=False, citation=CI_CITE),
        multiplicity=dict(
            descriptive=True, tests=0, in_declared_family=False,
            note='a protocol contrast: no hypothesis test is made on these '
                 'differences and none is added to the Benjamini-Hochberg family '
                 'of results/multiplicity.json, whose size is asserted unchanged '
                 'where that family is built'),
        kind='protocol')


def factorial(rng):
    cells = {}
    for p in sorted(glob.glob(f'{R}/cell_[01][01][01][01].json')):
        d = json.load(open(p))
        cells[d['arm'].split('_')[-1]] = d
    out = {}
    if len(cells) != 14:
        raise ValueError("Incomplete factorial design")
    # the four cell bit positions, in order: M morgan, T activity transfer,
    # A the admet_ai block (the six-endpoint ADMET-AI 2.0.1 predicted
    # properties), K few-shot. The bit strings and the design are unchanged.
    for i, fac in enumerate('MTAK'):
        pairs = [(a, b) for a in cells for b in cells
                 if a[i] == '1' and b[i] == '0'
                 and a[:i] + a[i + 1:] == b[:i] + b[i + 1:]]
        if len(pairs) != FACTORIAL_CONTRASTS[fac]:
            raise ValueError(
                f'factor {fac} pairs into {len(pairs)} matched contrasts, not the '
                f'declared {FACTORIAL_CONTRASTS[fac]}: the cell set changed, so the '
                f'marginal is no longer the average the declaration describes.')
        if pairs:
            dls = [dict(zip(*paired(
                cells[a]['matched_zero_shot_per_target']
                if fac == 'K' else cells[b]['per_target'],
                cells[a]['per_target'])[:2])) for a, b in pairs]
            out[fac] = dict(
                marginal=round(float(np.mean(
                    [np.mean(list(d.values())) for d in dls])), 4),
                n_contrasts=len(pairs))
            # the resampling units are the targets any matched pair holds
            tg = sorted(set().union(*dls))
            out[fac]['n_targets'] = len(tg)
            _with_ci(out[fac], 'marginal',
                     [[d.get(t, np.nan) for t in tg] for d in dls],
                     rng, f'factorial.{fac}.marginal')
    return out


def fewshot(rng):
    out = {
        'vs_k0': {}, 'random': {},
        'comparison': 'matched-query gains; strategies compared by target'
    }
    for k, f in ((1, 'fewshot_k1'), (3, 'fewshot_k3'), (5, 'cell_1111'),
                 (10, 'fewshot_k10')):
        d = _load(f)
        t, dl, p = paired(d['matched_zero_shot_per_target'], d['per_target'])
        row = dict(delta_vs_k0=round(float(dl.mean()), 4), wilcoxon_p_vs_k0=p,
                   improved=int((dl > 0).sum()), n_paired=len(t),
                   n_nonzero_deltas=int(np.count_nonzero(dl)))
        row['wilcoxon_p_vs_k0_resolution'] = _resolution(dl)
        if p is None: row['wilcoxon_p_vs_k0_undefined'] = _undef(dl, p)
        out['vs_k0'][str(k)] = _with_ci(row, 'delta_vs_k0', dl, rng,
                                        f'fewshot.vs_k0.{k}.delta_vs_k0')
    for k, bn in ((1, 'fewshot_k1'), (3, 'fewshot_k3'), (5, 'cell_1111'),
                  (10, 'fewshot_k10')):
        d, b = _load(f'fewshot_k{k}_random'), _load(bn)
        t, dl, p = paired(b['matched_gain_per_target'], d['matched_gain_per_target'])
        row = dict(delta_vs_band=round(float(dl.mean()), 4),
                   wilcoxon_p_vs_band=p, n_paired=len(t),
                   n_nonzero_deltas_band=int(np.count_nonzero(dl)))
        row['wilcoxon_p_vs_band_resolution'] = _resolution(dl)
        if p is None:
            row['wilcoxon_p_vs_band_undefined'] = _undef(dl, p)
        _with_ci(row, 'delta_vs_band', dl, rng, f'fewshot.random.{k}.delta_vs_band')
        t0, dl0, p0 = paired(d['matched_zero_shot_per_target'], d['per_target'])
        row.update(delta_vs_k0=round(float(dl0.mean()), 4), wilcoxon_p_vs_k0=p0,
                   n_nonzero_deltas_k0=int(np.count_nonzero(dl0)))
        row['wilcoxon_p_vs_k0_resolution'] = _resolution(dl0)
        if p0 is None: row['wilcoxon_p_vs_k0_undefined'] = _undef(dl0, p0)
        out['random'][str(k)] = _with_ci(row, 'delta_vs_k0', dl0, rng,
                                         f'fewshot.random.{k}.delta_vs_k0')
    return out


def family_subsets(rng):
    """Intervals for the family-subset deltas results/nonkinase.json reports, over
    the targets that artefact lists for each condition. The all-target row is the
    ladder's cell_1110 delta and carries that interval there, not a second one."""
    nk = _load('nonkinase')['conditions']
    a, b = _load(REFERENCE)['per_target'], _load('cell_1110')['per_target']
    out = {}
    for cond, c in nk.items():
        if cond in MULT_NONKINASE_EXCLUDED:
            continue
        dl = np.array([b[t] - a[t] for t in c['targets']])
        if float(dl.mean()) != c['delta_full_vs_morgan']:
            raise ValueError(f'{cond}: the listed targets do not reproduce the '
                             f'delta results/nonkinase.json reports')
        out[cond] = _with_ci(
            dict(n_targets=len(dl), delta_full_vs_morgan=float(dl.mean())),
            'delta_full_vs_morgan', dl, rng, f'nonkinase.{cond}.delta_full_vs_morgan')
    return out


def arm_levels():
    """Each arm's own macro AUROC with its interval, on the arm's own generator
    (arm_ci): every engine artefact the registry declares, then the two graph
    arms. The resampling unit is the arm's held-out fold, whatever it holds out:
    a target, a family, a recruited-ligase group."""
    from reproduce import ARMS, COHORTS, DUAL_COHORT, _artefact
    stems = [_artefact(name, c[0]) for name, *_ in ARMS
             for c in (COHORTS if name in DUAL_COHORT else COHORTS[:1])]
    out = {}
    for stem in (*stems, 'gin', 'bond_mpnn'):
        d = _load(stem)
        v = np.array([d['per_target'][t] for t in sorted(d['per_target'])])
        # macro_auroc is this mean rounded to four decimals; anything further
        # apart means per_target is not what the reported macro was taken over
        if abs(float(v.mean()) - d['macro_auroc']) > 1e-4:
            raise ValueError(f'{stem}: per_target does not reproduce macro_auroc')
        row = dict(macro_auroc=d['macro_auroc'], estimate=float(v.mean()),
                   n_units=len(v))
        if stem in DESCRIPTIVE_ARMS:
            out[stem] = dict(
                row, summary='descriptive',
                fold_values={t: d['per_target'][t] for t in sorted(d['per_target'])},
                fold_min=float(v.min()), fold_max=float(v.max()),
                interval_withheld=f'{len(v)} folds: fold_min and fold_max are the '
                                  f'smallest and largest of the fold values above, '
                                  f'a description of those folds and not a '
                                  f'confidence interval at any level')
            continue
        seed, ivs = arm_ci(v, stem, f'arms.{stem}.macro_auroc')
        out[stem] = dict(row, **{f'macro_auroc_{lv}': iv for lv, iv in ivs.items()},
                         bootstrap_seed=seed)
    return out


def interval_method():
    """The declaration every interval in results/contrasts.json is read under.
    Called last, so `order` is the complete sequence of shared-generator draws."""
    return dict(
        method='percentile interval of a target-clustered bootstrap, the one the '
               'equivalence panel uses: the held-out folds (targets) are resampled '
               'with replacement, as many draws as there are folds, and the point '
               'estimator is recomputed on each resample -- the mean over folds of '
               'the seed-averaged per-fold AUROC for an arm, of its paired '
               'difference for a contrast, and for a factorial marginal the mean '
               'over matched cell pairs of each pair\'s mean paired difference',
        paired_difference_convention='the cluster is resampled once and the same '
               'resampled clusters, with their multiplicities, are applied to both '
               'arms, which is the same thing as resampling the per-cluster paired '
               'differences; the arms are never resampled independently, and '
               'nothing is resampled within a cluster (seeds are averaged first)',
        interval='percentile: the (100-level)/2 and 100-(100-level)/2 percentiles '
                 'of the resampled estimates, numpy.percentile linear interpolation; '
                 'no bias correction, no studentisation',
        levels=list(CI_LEVELS),
        levels_note='both levels are read off the same resamples. ci95 is the '
                    'interval reported with an effect; ci90 is given only so an '
                    'effect can be set beside the 90% intervals of '
                    'results/equivalence.json, and is not a second test',
        n_bootstrap=EQ_BOOTSTRAP, bootstrap_seed=EQ_SEED,
        generator='numpy.random.RandomState(bootstrap_seed), one shared by the '
                  'ladder, factorial, few-shot and family-subset intervals, '
                  'drawing rng.randint(0, n, n) once per resample and consumed by '
                  'those intervals in the sequence listed under order; the '
                  'intervals under arms and under protocol_ladder are not on it '
                  '(arm_generator), nor are '
                  'those of results/equivalence.json, which are on the same '
                  'per-arm generator, so neither is changed by these',
        order=list(CI_ORDER),
        arm_generator=ARM_GENERATOR,
        reconstruction='from the per_target (and, for few-shot contrasts, '
                       'matched_zero_shot_per_target and matched_gain_per_target) '
                       'fields of the arm artefacts, targets in sorted order, and '
                       'for the family subsets the targets listed in '
                       'results/nonkinase.json; point estimates beside the intervals '
                       'are rounded to four decimals where they were before, the '
                       'intervals are not rounded',
        coverage='marginal', simultaneous=False, multiplicity_adjusted=False,
        multiplicity_relation='each interval is a marginal interval for its own '
               'parameter at its stated level. It is not a simultaneous interval: '
               'no joint coverage over the intervals reported here is claimed. It '
               'is not adjusted for the Benjamini-Hochberg family of '
               'results/multiplicity.json either, and it is not the false '
               'coverage-statement rate interval of Benjamini & Yekutieli 2005 '
               '(level 1 - R*q/m for the R selected of m), which is the interval '
               'that would be dual to that procedure. The q-value answers whether '
               'a contrast is a discovery when the false discovery rate over the '
               'whole declared family is held at the level; the interval answers '
               'how large this one effect plausibly is. Neither implies the other: '
               'an interval excluding zero is not q below the level, nor the '
               'reverse. An interval is reported for every effect whether or not '
               'its test is significant, so no interval is selected on its '
               'p-value; a reader who attends only to the significant ones should '
               'expect less than nominal coverage among them',
        test_relation='the interval is not the inversion of the Wilcoxon signed-'
               'rank test beside it even before adjustment: the test is a rank '
               'test of symmetry of the paired differences about zero, the '
               'interval is for their mean',
        unit_note='n is the number of resampled folds and is recorded beside each '
                  'interval (n_paired, n_targets or n_units). The folds are '
                  'targets, except families for lofo and recruited-ligase groups for '
                  'cross_e3. A percentile cluster-bootstrap interval is too narrow '
                  'when clusters are few (Cameron, Gelbach & Miller 2008 treat 5 '
                  'to 30 as few), so the interval over the lofo families is to be '
                  'read with that caution. cross_e3 has three folds and carries no '
                  'interval: its fold values and their minimum and maximum are '
                  'given as a description (summary: descriptive), because three '
                  'folds admit ten distinct resampled means, of which the two '
                  'extremes carry 1/27 of the mass each, so at the 95% level the '
                  'percentile interval of three resampled values is exactly their '
                  'range. The dependence between folds '
                  'recorded under unit_assumption in results/equivalence.json '
                  'applies to these intervals as it does to those',
        citation=CI_CITE)


def _axes(spec):
    """The specification on its two kinds of axis, defaults filled in: how an arm
    is evaluated, and what is fitted. A graph arm (spec None) is a different
    model on a different molecular input under the reference protocol."""
    if spec is None:
        return dict(fewshot_k=0, shots=None, reps=None), None
    k = spec.get('k', 0)
    model = spec.get('model', 'rf')
    params = ({**RF, **spec.get('rf', {})} if model == 'rf'
              else {**XGB, **spec.get('xgb', {})} if model == 'xgb'
              else dict(n_neighbors=KNN_K, metric='jaccard'))
    return (dict(fewshot_k=k, shots=spec.get('shots', 'band') if k else None,
                 reps=spec.get('reps', 5) if k else None),
            dict(morgan=spec.get('morgan', True),
                 **{f: spec.get(f, False)
                    for f in ('transfer', 'admet_ai', 'chemberta', 'esm')},
                 radius=spec.get('radius', MORGAN_RADIUS),
                 nbits=spec.get('nbits', MORGAN_BITS), model=model,
                 **{f'{model}.{key}': v for key, v in params.items() if key != 'n_jobs'}))


def family_unchanged(mult):
    """Raise unless the multiplicity family is the declared eighteen tests: a
    descriptive contrast makes no test, so none joins the family."""
    if not (mult['family_declared'] == len(mult['family']) == MULT_FAMILY_SIZE == 18):
        raise ValueError('the declared multiplicity family is no longer 18 tests')


def identity(d, cname, fold_file):
    """What an artefact must share with the reference before a paired difference
    is computed: cohort, fold file, target set and seed set."""
    m = d['_meta']
    if m.get('cohort_name', cname) != cname:
        raise ValueError(f'artefact cohort {m["cohort_name"]!r} is not the '
                         f'registered {cname!r}')
    return dict(
        cohort=dict(name=cname, definition=m['cohort'],
                    constituent_excluded=m['constituent_excluded'],
                    smiles_dedup=m['smiles_dedup'],
                    family_excluded=bool(m.get('family_excluded', False))),
        fold_file=fold_file, targets=sorted(d['per_target']),
        seeds=list(m['seeds']))


def incomparable(aid, rid):
    """The identity keys on which arm and reference differ, with both values;
    empty when the paired difference may be computed."""
    reasons = {}
    for key in ('cohort', 'fold_file', 'seeds'):
        if aid[key] != rid[key]:
            reasons[key] = dict(arm=aid[key], reference=rid[key])
    if aid['targets'] != rid['targets']:
        a, r = set(aid['targets']), set(rid['targets'])
        reasons['targets'] = dict(n_arm=len(a), n_reference=len(r),
                                  arm_only=sorted(a - r), reference_only=sorted(r - a))
    return reasons


def reference_contrast(row, name, pt, ref, rid, reasons, label):
    """Complete a contrast row: the withheld reasons, or the mean paired
    per-target difference, arm minus reference, with its interval (arm_ci)."""
    row['comparable'] = not reasons
    if reasons:
        row['withheld'] = reasons
        return row
    dl = np.array([pt[t] - ref[t] for t in rid['targets']])
    if not np.isfinite(dl).all():
        raise ValueError(f'{name}: nonfinite paired differences')
    seed, ivs = arm_ci(dl, name, label)
    row.update(n_targets=len(dl), mean_paired_difference=float(dl.mean()),
               mean_paired_difference_ci95=ivs['ci95'], bootstrap_seed=seed)
    return row


def arm_contrasts(mult):
    """Every registered arm against the reference arm: the mean paired per-target
    AUROC difference, arm minus reference, with the target-clustered bootstrap
    interval of _ci, each arm on its own generator (arm_ci). One rule for all
    arms. A difference is computed only where arm and reference share the cohort,
    the fold file, the target set and the seed set; otherwise it is withheld and
    the reason recorded, and nothing is computed on an intersection."""
    from reproduce import ARMS, COHORTS, DUAL_COHORT, GRAPH_ARMS, _artefact
    family_unchanged(mult)
    registered = {}
    for name, spec, src, split in ARMS:
        for cname, csrc, cexcl, _ in (COHORTS if name in DUAL_COHORT else
                                      (('primary', src, spec.get('exclusions', {}), split),)):
            registered[_artefact(name, cname)] = (
                cname, FOLD_FILE[csrc], dict(spec, exclusions=cexcl) if cexcl else spec)
    # the graph arms run on the primary cohort and folds (script_07)
    registered.update({g: ('primary', FOLD_FILE[None], None) for g in GRAPH_ARMS})

    def read(stem):
        cname, fold_file, spec = registered[stem]
        d = _load(stem)
        return d['per_target'], identity(d, cname, fold_file), _axes(spec)

    ref, rid, (rprot, rrep) = read(REFERENCE)
    out = {}
    for stem in registered:
        if stem == REFERENCE:
            continue
        pt, aid, (prot, represent) = read(stem)
        reasons = incomparable(aid, rid)
        differs = dict(
            protocol=[k for k in ('cohort', 'fold_file') if k in reasons]
                     + [k for k in prot if prot[k] != rprot[k]],
            representation=(['model', 'molecular_graph_input'] if represent is None
                            else sorted(k for k in set(represent) | set(rrep)
                                        if represent.get(k, 'absent') != rrep.get(k, 'absent'))))
        out[stem] = reference_contrast(
            dict(arm=stem, reference=REFERENCE,
                 kind='protocol' if differs['protocol'] else 'representation',
                 differs_in=differs),
            stem, pt, ref, rid, reasons, f'arm_contrasts.{stem}.mean_paired_difference')
    return dict(
        reference=REFERENCE,
        estimand='mean over targets of the seed-averaged per-target AUROC of the '
                 'arm minus that of the reference, from the unrounded per_target '
                 'fields of the two artefacts, targets in sorted order',
        comparability='a difference is computed only when arm and reference have '
                      'the same cohort (its name, definition and training-row '
                      'exclusions), the same fold file, the same target set and '
                      'the same seed set. An arm that differs on any of these has '
                      'its difference withheld, with the differing values under '
                      'withheld; no difference is computed on a partial '
                      'intersection of targets or seeds',
        kind_definition=dict(
            protocol='the arm is evaluated differently from the reference: another '
                     'cohort or fold file, or few-shot scoring (k rows of each '
                     'held-out fold moved into training and the remainder scored). '
                     'The difference is not an effect of what was fitted, and where '
                     'differs_in.representation is also non-empty the two are '
                     'confounded and neither is isolated',
            representation='the arm is evaluated exactly as the reference and '
                           'differs only in what is fitted: feature blocks, Morgan '
                           'geometry, the model or its parameters'),
        interval=dict(
            method='the target-clustered percentile bootstrap declared under '
                   'intervals in results/contrasts.json: targets resampled with '
                   'replacement, the same resampled targets applied to arm and '
                   'reference, the mean recomputed on each resample',
            levels=[95], n_bootstrap=EQ_BOOTSTRAP,
            levels_note='the 95% interval only. The 90% intervals of the panel '
                        'arms are those of results/equivalence.json, drawn there '
                        'on the same per-arm generator and so from the same '
                        'resampled folds, and are not repeated here',
            generator=ARM_GENERATOR, coverage='marginal', simultaneous=False,
            multiplicity_adjusted=False, citation=CI_CITE),
        multiplicity=dict(
            descriptive=True, tests=0, in_declared_family=False,
            declared_family_size=mult['family_declared'],
            note='no hypothesis test is made on these contrasts and none is added '
                 'to the Benjamini-Hochberg family of results/multiplicity.json, '
                 'whose size is asserted unchanged here. The intervals are marginal '
                 'and unadjusted; the panel arms also appear in '
                 'results/equivalence.json, whose verdicts are the declared '
                 'analysis of those arms'),
        contrasts=out, _meta=dict(**versions()))


def bh(pvals):
    """Benjamini-Hochberg adjusted q-values, in input order."""
    p = np.asarray(pvals, float); m = len(p)
    order = np.argsort(p); ranks = np.empty(m, int); ranks[order] = np.arange(1, m + 1)
    q = p * m / ranks
    qs = np.minimum.accumulate((q[order])[::-1])[::-1]  # enforce monotonicity
    out = np.empty(m); out[order] = np.clip(qs, 0, 1)
    return out.tolist()


def multiplicity(ct):
    """The declared family of paired tests, unadjusted and FDR-adjusted. Reads
    the ladder and few-shot p-values from the in-memory contrasts and the non-
    kinase p-values from results/nonkinase.json."""
    nk = _load('nonkinase')
    fam = []
    for nm in ('cell_1100', 'cell_1110'):
        fam.append((f'ladder:{nm}_vs_C0', ct['ladder'][nm]['wilcoxon_p_vs_C0']))
    fs = ct['fewshot']
    for k in ('1', '3', '5', '10'):
        fam.append((f'fewshot:k{k}_vs_k0', fs['vs_k0'][k]['wilcoxon_p_vs_k0']))
    for k in ('1', '3', '5', '10'):
        fam.append((f'fewshot:k{k}_random_vs_band', fs['random'][k]['wilcoxon_p_vs_band']))
    for k in ('1', '3', '5', '10'):
        fam.append((f'fewshot:k{k}_random_vs_k0', fs['random'][k]['wilcoxon_p_vs_k0']))
    excluded = []
    for cond, c in nk['conditions'].items():
        if cond in MULT_NONKINASE_EXCLUDED:
            excluded.append(dict(comparison=f'nonkinase:{cond}_full_vs_morgan',
                                 raw_p=c['wilcoxon_p'],
                                 reason='the same paired test as ladder:cell_1110_vs_C0 '
                                        '(identical difference vector); reported in '
                                        'results/nonkinase.json, not counted twice here'))
            continue
        fam.append((f'nonkinase:{cond}_full_vs_morgan', c['wilcoxon_p']))
    if len(fam) != MULT_FAMILY_SIZE:
        raise ValueError(
            f'the declared multiplicity family holds {len(fam)} tests, not the '
            f'declared {MULT_FAMILY_SIZE}: the arm set changed, so every q-value '
            f'would be renumbered. Re-derive the family and update '
            f'MULT_FAMILY_SIZE before reporting q-values.')
    defined = [(nm, p) for nm, p in fam if p is not None]
    qmap = {nm: q for (nm, _), q in zip(defined, bh([p for _, p in defined]))}
    rows = []
    for nm, p in fam:
        if p is None:
            rows.append(dict(comparison=nm, raw_p=None, q_value=None,
                             undefined='Paired Wilcoxon statistic undefined'))
        else:
            rows.append(dict(comparison=nm, raw_p=float(p),
                             q_value=float(qmap[nm]),
                             significant_unadjusted=bool(p < MULT_LEVEL),
                             significant_adjusted=bool(qmap[nm] < MULT_LEVEL)))
    return dict(procedure='Benjamini-Hochberg FDR', level=MULT_LEVEL, citation=MULT_CITE,
                test=WILCOXON,
                scope='ladder, few-shot and non-kinase paired Wilcoxon tests, less the '
                      'non-kinase rows listed under family_excluded as duplicates of a '
                      'test already in the family; the equivalence '
                      'TOSTs and the factorial marginals are reported outside this family and '
                      'are not adjusted within it',
                family_declared=len(fam), family_size_corrected=len(defined),
                family=rows, family_excluded=excluded,
                intervals_note='the intervals beside these contrasts in '
                               'results/contrasts.json are marginal and unadjusted: '
                               'they are not simultaneous and not adjusted to this '
                               'family, and a q-value here is not a statement '
                               'about any of them (see intervals there)',
                _meta=dict(sources=['results/contrasts.json',
                                    'results/nonkinase.json'], **versions()))


# the fold the training-regime counts below are measured on, named by a rule so
# it does not depend on which targets the cohort holds
REGIME_FOLD_RULE = ('the first of the reference arm\'s scored targets in sorted '
                    'order, on the primary cohort')
# how each panel arm is trained, as implemented. The forest arms fit every
# training row of the fold under balanced class weights; the graph arms hold one
# part in GRAPH_TRAIN.inner_splits of those rows back for early stopping and
# minimise an unweighted loss; the boosted arm fits every row unweighted.
REGIMES = {
    'cell_1000': ('forest', 'balanced: sklearn class_weight="balanced"'),
    'xgb_morgan': ('boosted', 'none: the XGBoost arm sets no scale_pos_weight'),
    'knn_morgan': ('neighbour', 'none: the Tanimoto kNN minimises no loss'),
    'chemberta': ('forest', 'balanced: sklearn class_weight="balanced"'),
    'morgan_esm': ('forest', 'balanced: sklearn class_weight="balanced"'),
    'gin': ('graph', 'none: binary_cross_entropy_with_logits, unweighted'),
    'bond_mpnn': ('graph', 'none: binary_cross_entropy_with_logits, unweighted')}


def training_regimes():
    """The panel's training regimes as numbers on one fold: the rows each arm
    fits, the rows it holds back for inner validation, and its class weighting.
    The forest and boosted arms take the fold's training mask whole; the graph
    arms' counts are read from the split they actually used."""
    from src.cohort import load, masks
    c = load()
    fold = sorted(_load(REFERENCE)['per_target'])[0]
    n_train = int(masks(fold, c)[0].sum())
    seed = str(CANONICAL[0])
    arms = {}
    for arm, (regime, weighting) in REGIMES.items():
        if regime == 'graph':
            rows = _load(arm)['inner_split_rows'][seed]
            if fold not in rows:
                raise ValueError(f'{arm} records no inner split for fold {fold}, '
                                 f'so its training rows there are unknown')
            r = rows[fold]
            if r['train_rows'] != n_train:
                raise ValueError(
                    f'{arm} trained on {r["train_rows"]} rows of fold {fold} and '
                    f'the reference on {n_train}: the arms are not on the same '
                    f'fold and the regimes are not comparable')
            fit, held = r['fit_rows'], r['inner_validation_rows']
        else:
            fit, held = n_train, 0
        arms[arm] = dict(regime=regime, training_rows=n_train, fit_rows=fit,
                         inner_validation_rows=held, class_weighting=weighting)
    return dict(
        fold=fold, fold_rule=REGIME_FOLD_RULE, seed=CANONICAL[0],
        arms=arms,
        asymmetry='the arms of this panel are not trained alike: the forest arms '
                  'fit every training row of the fold under balanced class '
                  'weights, the graph arms fit the fold\'s training rows less the '
                  'part they hold back for early stopping and minimise an '
                  'unweighted loss, and the boosted arm fits every row '
                  'unweighted. The counts above are that difference on one fold',
        scope='a verdict here is about the implemented recipes, this training '
              'regime and this feature map at this cohort size, and not about the '
              'architectures in general: an architecture trained under another '
              'regime is not what was compared')


def _eq_verdict(lo, hi, m):
    if lo > -m and hi < m: return 'equivalent'
    if lo > m or hi < -m: return 'different'
    return 'inconclusive'


def equivalence():
    """The architecture panel against the reference by an interval-based two-one-
    sided-tests rule: the 90% target-clustered bootstrap interval of the mean
    paired per-target AUROC difference placed against +/-SESOI. Each comparison
    is drawn on the arm's own generator (arm_ci), so a panel interval does not
    depend on which other arms are in the panel or on their order."""
    ref = (_load(REFERENCE)).get('per_target')
    if not ref:
        raise ValueError(f'{R}/{REFERENCE}.json stores no per_target, so the '
                         f'reference for the equivalence comparison is unknown')
    rows = []
    for arm in PANEL:
        p = f'{R}/{arm}.json'
        pt = json.load(open(p)).get('per_target') if os.path.exists(p) else None
        if not pt or set(pt) != set(ref):
            raise ValueError(f"{arm}: missing or mismatched equivalence targets")
        tg = sorted(set(pt) & set(ref))
        dl = np.array([pt[t] - ref[t] for t in tg])
        seed, ivs = arm_ci(dl, arm, f'equivalence.{arm}_vs_{REFERENCE}.ci90')
        lo, hi = ivs['ci90']
        rows.append(dict(comparison=f'{arm}_vs_{REFERENCE}', n_targets=len(tg),
                         delta=float(dl.mean()),
                         paired_sd=float(dl.std(ddof=1)),
                         ci90=[lo, hi], bootstrap_seed=seed,
                         verdict=_eq_verdict(lo, hi, SESOI_AUROC)))
    hws = [(r["ci90"][1] - r["ci90"][0]) / 2 for r in rows]
    ns = [r["n_targets"] for r in rows]
    needed = [
        int(np.ceil(n * (hw / SESOI_AUROC) ** 2))
        for hw, n in zip(hws, ns)
    ]
    # the smallest symmetric margin the observed interval of each comparison falls
    # inside: an observed quantity, not a planning estimate
    supported = [max(abs(r["ci90"][0]), abs(r["ci90"][1])) for r in rows]
    attainable = [bool(hw < SESOI_AUROC) for hw in hws]
    resolution = dict(
        n_comparisons=len(rows),
        median_half_width=float(np.median(hws)),
        half_width_per_comparison=hws,
        median_n_targets=int(np.median(ns)),
        median_targets_needed=int(np.median(needed)),
        targets_needed_per_comparison=needed,
        formula="n * (half_width / sesoi)^2",
        equivalence_attainable_per_comparison=attainable,
        n_equivalence_attainable=int(sum(attainable)),
        attainability_note="evaluated per comparison: an interval wider than the "
                           "equivalence band cannot fall inside it, so where a "
                           "comparison is false no equivalent verdict is reachable for "
                           "that arm at its cohort size whatever its point estimate. "
                           "The median half-width is a summary and is not a test of "
                           "attainability for any arm",
        smallest_margin_supported_per_comparison=supported,
        median_smallest_margin_supported=float(np.median(supported)),
        smallest_margin_supported_formula="max(|ci90_lo|, |ci90_hi|)",
        smallest_margin_supported_note="the smallest symmetric margin this comparison's "
                                       "observed 90% interval already falls inside; an "
                                       "observed quantity for this cohort, distinct from "
                                       "the power-based planning margin under "
                                       "powered_equivalence"
    )
    za = norm.ppf(1 - TOST_ALPHA)
    zb = norm.ppf(1 - (1 - TOST_POWER) / 2)
    powered_needed = [
        max(2, int(np.ceil(
            ((za + zb) * r["paired_sd"] / SESOI_AUROC) ** 2
        )))
        for r in rows
    ]
    # the same planning relation solved for the margin at the cohort actually held
    resolvable = [float((za + zb) * r["paired_sd"] / np.sqrt(r["n_targets"]))
                  for r in rows]
    # Julious Eq. (3.20): at a non-zero assumed difference beta no longer splits, so
    # z_beta replaces z_beta_over_2 and the margin shrinks by the assumed difference.
    # The scenario is declared, not read off the observed deltas.
    zb1 = norm.ppf(TOST_POWER)
    shifted = [
        None if DECLARED_DIFFERENCE >= SESOI_AUROC else
        max(2, int(np.ceil(((za + zb1) * r["paired_sd"]
                            / (SESOI_AUROC - DECLARED_DIFFERENCE)) ** 2)))
        for r in rows
    ]
    powered_equivalence = dict(
        median_targets_needed=int(np.median(powered_needed)),
        targets_needed_per_comparison=powered_needed,
        alpha=TOST_ALPHA, power=TOST_POWER,
        formula="((z_alpha + z_beta_over_2) * paired_sd / sesoi)^2",
        assumed_difference=0.0,
        approximation="normal-theory planning approximation, not an exact power "
                      "calculation: z quantiles stand in for the exact paired-t "
                      "distribution, whose requirement this script does not compute "
                      "(Julious 2004 doi:10.1002/sim.1783)",
        min_resolvable_margin_powered=float(np.median(resolvable)),
        min_resolvable_margin_powered_per_comparison=resolvable,
        min_resolvable_margin_powered_formula="(z_alpha + z_beta_over_2) * paired_sd / "
                                              "sqrt(n_targets)",
        min_resolvable_margin_powered_note="a power-based planning estimate: the margin "
                                           "at which this design would reach the target "
                                           "power under the normal approximation. It is "
                                           "not the smallest margin the observed interval "
                                           "supports, which is recorded separately as "
                                           "resolution.smallest_margin_supported_per_comparison",
        at_declared_difference=dict(
            assumed_difference=DECLARED_DIFFERENCE,
            per_comparison=shifted,
            median_targets_needed=(None if any(v is None for v in shifted)
                                   else int(np.median(shifted))),
            formula="((z_alpha + z_beta) * paired_sd / (sesoi - assumed_difference))^2",
            citation="Julious 2004, Statistics in Medicine 23(12):1921-1986, "
                     "doi:10.1002/sim.1783, Eq. (3.20)",
            note="a declared planning scenario at a non-zero true difference, chosen "
                 "before the comparison and not read off the observed deltas, which "
                 "would be post hoc. Normal-theory approximation as above, not exact "
                 "power. Undefined where assumed_difference >= sesoi"),
        unit_assumption="the paired tests and these calculations treat the per-target "
                        "values as exchangeable independent units. They are not: under "
                        "leave-one-target-out a separate model is fitted per fold, and "
                        "those folds share nearly all of their training rows, so the "
                        "per-target values come from heavily overlapping fits of one "
                        "corpus; targets also cluster by family, warhead and E3 ligand. "
                        "The bootstrap resamples targets and is a genuine cluster "
                        "resampling, but paired_sd estimated across non-independent "
                        "targets is not an unbiased input to a power formula that "
                        "assumes independence, so the required-n figures are, if "
                        "anything, optimistic (Demsar, JMLR 2006, 7:1-30)"
    )
    return dict(sesoi=SESOI_AUROC, resolution=resolution,
                training_regimes=training_regimes(),
                powered_equivalence=powered_equivalence,
                sesoi_reason='smallest AUROC difference that would alter a practical '
                             'held-out-target screening decision',
                rule='90% target-clustered bootstrap interval of the mean paired '
                     'per-target AUROC difference against +/-sesoi',
                reference=REFERENCE, n_bootstrap=EQ_BOOTSTRAP,
                generator=ARM_GENERATOR,
                multiplicity_adjusted=False,
                citation=EQ_CITE, comparisons=rows, _meta=dict(**versions()))


def main():
    # one generator for the contrast intervals of results/contrasts.json, consumed
    # in the order the dict below is built; each arm interval and each equivalence
    # comparison is on the arm's own (arm_ci)
    rng = np.random.RandomState(EQ_SEED)
    res = dict(ladder=ladder(rng), factorial=factorial(rng), fewshot=fewshot(rng),
               nonkinase=family_subsets(rng), arms=arm_levels(),
               protocol_ladder=protocol_ladder())
    res.update(intervals=interval_method(), _meta=dict(**versions()))
    mult = multiplicity(res)
    for name, payload in (('contrasts', res), ('multiplicity', mult),
                          ('equivalence', equivalence()),
                          ('arm_contrasts', arm_contrasts(mult))):
        out = f'{R}/{name}.json'
        json.dump(payload, open(out, 'w'), indent=1)
        print('wrote', out, file=sys.stderr)


if __name__ == '__main__':
    main()
