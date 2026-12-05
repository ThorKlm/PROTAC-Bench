#!/usr/bin/env python
"""Regenerate PROTAC-Bench artefacts and emit the reproduction document.

One invocation runs every experiment and renders results/reproduce_<UTC>.txt:
one header per experiment, written as ``*** <number>: <experiment name> ***``,
followed by the raw fields read from that experiment's artefact. A plain run
recomputes every artefact; --resume skips an experiment whose artefact already
exists. A missing artefact at render time is an error. --print-only rebuilds the
document from the artefacts on disk.
"""
import argparse, json, os, subprocess, sys
import numpy as np

R, L = 'results', []
def w(s=''): L.append(s)
def head(d): w(); w(f'*** @@: {d} ***')

# artefacts not written by experiments/<stem>.py and not produced by a registered arm
RECOVER = {'gin.json': 'python reproduce.py --resume',
           'dmpnn.json': 'python reproduce.py --resume',
           'provenance.json': 'python experiments/build_embeddings.py',
           'protocols.json': 'python experiments/protocols.py rf',
           'protocols_xgb.json': 'python experiments/protocols.py xgb',
           'protocols_gin.json': 'python experiments/protocols.py gin',
           'protocols_dmpnn.json': 'python experiments/protocols.py dmpnn'}

# Passes whose result the released corpus genuinely cannot support. Each entry
# gives the human reason and a predicate that confirms the required input is in
# fact absent from the release. An absence is honoured -- rendered as one named
# absence line and skipped in the sweep -- only while its predicate holds; if the
# input is present the same failure is a real defect and still aborts, so no
# genuine failure is weakened.
def _no_source_column():
    import pandas as pd
    cols = set(pd.read_csv('data/protac_bench.csv', nrows=0).columns)
    return not (cols & {'source', 'source_db', 'constituent_source', 'database'})

DATA_ABSENCES = {
    'stats': dict(
        reason='source composition and the within-source residual need a '
               'constituent source column; data/protac_bench.csv has none, so the '
               'ribes/protacdb boundary is not derivable from the release',
        missing=_no_source_column),
}

def absence(label):
    """Reason string if label's input is a confirmed released-data absence, else None."""
    ab = DATA_ABSENCES.get(label)
    return ab['reason'] if ab and ab['missing']() else None

def g(p):
    """Read an artefact, naming the command that regenerates it when absent."""
    try:
        with open(p) as f:
            return json.load(f)
    except FileNotFoundError:
        base = os.path.basename(p)
        stem = base.rsplit('.', 1)[0]
        stem = stem[:-len('_predictions')] if stem.endswith('_predictions') else stem
        script = f'experiments/{stem}.py'
        cmd = (RECOVER.get(base) or (f'python {script}' if os.path.exists(script)
               else f'python reproduce.py --only {stem}'))
        raise FileNotFoundError(f'{p} is absent; run {cmd}') from None

def v(x, n=4): return round(float(x), n) if isinstance(x, (int, float)) else x
def pv(x):
    if x is None: return 'undefined'  # an undefined test is never printed as a number
    x = float(x)
    return f'{x:.2e}' if x < 1e-4 else round(x, 4)

BASE, PARAMS = {}, ('cohort', 'min_n', 'min_rate', 'max_rate',
                   'constituent_excluded', 'smiles_dedup', 'model', 'model_params', 'morgan_bits',
                   'radius', 'git_commit', 'python', 'numpy', 'sklearn')
def meta(d, base=False):
    # the cohort block states the definition once; later blocks print only what
    # deviates from it
    m = d.get('_meta') or d.get('meta') or {}
    if m.get('seeds') and (base or list(m['seeds']) != list(BASE.get('seeds', ()))):
        w('seeds ' + ','.join(str(x) for x in m['seeds']))
    if 'n_targets' in m and (base or m['n_targets'] != BASE.get('n_targets')):
        w(f'n_targets {m["n_targets"]}')
    if 'n_folds' in m: w(f'n_folds {m["n_folds"]}')
    for k in PARAMS:
        if k in m and (base or m[k] != BASE.get(k)):
            x = m[k]
            w(f'{k} ' + (','.join(f'{a}={b}' for a, b in x.items() if a != 'n_jobs')
                         if isinstance(x, dict) else str(x)))
    if base: BASE.update(m)

def agg(d):
    if d.get('spec'): w('spec ' + ','.join(f'{k}={x}' for k, x in d['spec'].items()))
    for k in ('macro_auroc', 'seed_sd', 'mean_ap', 'ap_seed_sd',
              'per_target_sd', 'target_se'):
        if k in d and d[k] is not None: w(f'{k} {v(d[k])}')
    if d.get('per_seed_macro'):
        w('per_seed_macro ' + ','.join(f'{k}={v(x)}' for k, x in d['per_seed_macro'].items()))

def flat(d, pre=''):
    out = []
    for k, x in d.items():
        if isinstance(x, dict): out += flat(x, f'{pre}{k}.').split(',') if x else []
        else: out.append(f'{pre}{k}={x}')
    return ','.join(out)

LADDER = [('cell_1000', 'reference, Morgan 2048 radius 2, random forest'),
          ('cell_1100', 'plus warhead transfer rate'),
          ('cell_1110', 'plus seven ADMET scores'),
          ('cell_1111', 'plus five labelled shots')]


# core blocks

def block_cohort(n):
    d = g(f'{R}/cell_1000.json'); head('cohort definition'); meta(d, base=True)
    c = g(f'{R}/corpus.json')
    w(f'n_rows {c["n_rows"]}'); w(f'n_unique_targets {c["n_unique_targets"]}')
    w(f'n_unique_smiles {c["n_unique_smiles"]}')
    w(f'activity_rate {v(c["activity_rate"])}')
    w('e3_type ' + ','.join(f'{k}={x}' for k, x in c['e3_type'].items()))
    for cn, stem in (('primary', 'cell_1000'), ('retained', 'retained_65')):
        a = g(f'{R}/{stem}.json'); am = a['_meta']  # both co-primary cohorts, one block
        w(f'cohort {cn} label {am.get("cohort")} n_folds {am.get("n_folds")} '
          f'constituent_excluded {am.get("constituent_excluded")} '
          f'smiles_dedup {am.get("smiles_dedup")} macro_auroc {v(a["macro_auroc"])}')
    return n + 1

def block_ladder(n):
    ct = g(f'{R}/contrasts.json')['ladder']
    ref = None
    for name, desc in LADDER:
        d = g(f'{R}/{name}.json')
        head(desc); meta(d); agg(d)
        if ref is None:
            ref = name
        else:
            c = ct[name]
            w(f'n_paired {c["n_paired"]}')
            w(f'delta_vs_C0 {v(c["delta_vs_C0"])}')
            w(f'wilcoxon_p_vs_C0 {pv(c["wilcoxon_p_vs_C0"])}')
            w(f'improved {c["improved"]}')
            w(f'moved_gt_0.05 {c["moved_gt_0.05"]}')
            w(f'max_gain {v(c["max_gain"])}'); w(f'max_loss {v(c["max_loss"])}')
            w(f'step_vs_previous {v(c["step_vs_previous"])}')
    return n + 1

def block_warhead_variants(n):
    for name, desc in (('warhead_self_excluded',
                        'warhead, query compound excluded from its own neighbours'),):
        d = g(f'{R}/{name}.json')
        head(desc); meta(d); agg(d)
    return n + 1

def block_factorial(n):
    import glob
    fs = sorted(glob.glob(f'{R}/cell_[01][01][01][01].json'))
    head('factorial over Morgan, warhead, ADMET, few-shot')
    for p in fs:
        d = json.load(open(p)); cid = d['arm'].split('_')[-1]
        w(f'cell_{cid} macro {v(d["macro_auroc"])} sd {v(d["seed_sd"])} '
          f'ap {v(d["mean_ap"])} se {v(d["target_se"])}')
    fct = g(f'{R}/contrasts.json')['factorial']
    for fac in 'MWAK':
        if fac in fct:
            w(f'marginal_{fac} {v(fct[fac]["marginal"])} '
              f'n_contrasts {fct[fac]["n_contrasts"]}')
    return n + 1

def block_panel(n):
    names = ('cell_1000', 'xgb_morgan', 'gin', 'dmpnn')
    head('baseline prediction heads on the primary cohort, identical folds')
    for nm in names:
        d = g(f'{R}/{nm}.json')
        m = d.get('_meta') or {}
        label = m.get('model') or (d.get('spec') or {}).get('architecture') or nm
        parts = [nm, f'model {label}', f'macro {v(d["macro_auroc"])}']
        for k, lbl in (('seed_sd', 'seed_sd'), ('mean_ap', 'ap'),
                       ('target_se', 'target_se')):
            if d.get(k) is not None: parts.append(f'{lbl} {v(d[k])}')
        parts.append(f'folds {d.get("n_targets_paired")}')
        w(' '.join(parts))
        if m.get('model_params'):
            w('  ' + nm + ' model_params '
              + ','.join(f'{a}={b}' for a, b in m['model_params'].items()))
    return n + 1

def block_stats(n):
    head('panel significance, source composition and the within-source residual')
    try:
        d = g(f'{R}/stats.json')
    except FileNotFoundError:
        reason = absence('stats')
        if reason is None:
            raise
        w(f'absent stats: {reason}')
        return n + 1
    q = d.get('panel')
    if q:
        w(f'friedman n_targets {q["n_targets"]} statistic {v(q["friedman_stat"])} '
          f'p {pv(q["friedman_p"])} n_comparisons {q["n_comparisons"]}')
        for z in q['pairwise']:
            w(f'{z["a"]} vs {z["b"]} delta {v(z["delta"])} '
              f'wilcoxon_p {pv(z["p"])} holm {pv(z["p_holm"])}')
    c = d.get('composition')
    if c:
        for k, b in c['blocks'].items():
            w(f'{k} rows {b["rows"]} activity_rate {v(b["activity_rate"])}')
        w(f'boundary_row {c["boundary_row"]} '
          f'overall_activity_rate {v(c["overall_activity_rate"])}')
        w(f'source_only_auroc {v(c["source_only_auroc_empirical"])} '
          f'closed_form {v(c["source_only_auroc_closed_form"])}')
    for k, x in (d.get('within_source') or {}).items():
        w(f'within_source {k} macro {v(x["macro"])} seed_sd {v(x["seed_sd"])} '
          f'n_folds {x["n_folds"]}')
    return n + 1

def block_representation(n):
    names = ('cell_1000', 'chemberta', 'morgan_chemberta', 'morgan_esm',
             'morgan_chemberta_esm', 'chemberta_p64', 'morgan_chemberta_p64',
             'morgan_esm_p64', 'morgan_chemberta_esm_p64')
    head('learned representations against the fingerprint reference')
    prov = g('data/embeddings/provenance.json')
    for a, b in (('molecule', 'molecule'), ('protein', 'protein')):
        w(f'{b}_model {prov[a + "_model"]} revision {prov[a + "_revision"]} '
          f'dim {prov[a + "_dim"]}')
    ct = g(f'{R}/contrasts.json')['representation']
    ref = None
    for nm in names:
        d = g(f'{R}/{nm}.json')
        parts = [nm, f'macro {v(d["macro_auroc"])}', f'seed_sd {v(d["seed_sd"])}',
                 f'mean_ap {v(d["mean_ap"])}', f'target_se {v(d["target_se"])}']
        if ref is None:
            ref = nm
        else:
            c = ct[nm]
            parts += [f'delta_vs_cell_1000 {v(c["delta_vs_cell_1000"])}',
                      f'wilcoxon_p {pv(c["wilcoxon_p"])}']
        w(' '.join(parts))
    return n + 1

def block_fewshot(n):
    pts = [(0, 'cell_1110'), (1, 'fewshot_k1'), (3, 'fewshot_k3'),
           (5, 'cell_1111'), (10, 'fewshot_k10')]
    head('few-shot curve across k, full feature set')
    for k, f in pts:
        d = g(f'{R}/{f}.json')
        w(f'k {k} n_targets {d["n_targets_paired"]} macro {v(d["macro_auroc"])} '
          f'seed_sd {v(d["seed_sd"])} mean_ap {v(d["mean_ap"])} '
          f'per_target_sd {v(d["per_target_sd"])} target_se {v(d["target_se"])} '
          f'reps {d["spec"].get("reps")}')
    fs = g(f'{R}/contrasts.json')['fewshot']
    for k in (1, 3, 5, 10):
        c = fs['vs_k0'][str(k)]
        w(f'k {k} delta_vs_k0 {v(c["delta_vs_k0"])} '
          f'wilcoxon_p_vs_k0 {pv(c["wilcoxon_p_vs_k0"])} '
          f'improved {c["improved"]} n_paired {c["n_paired"]}')
    for k in (1, 3, 5, 10):
        d, c = g(f'{R}/fewshot_k{k}_random.json'), fs['random'][str(k)]
        w(f'k {k} shots random macro {v(d["macro_auroc"])} '
          f'seed_sd {v(d["seed_sd"])} mean_ap {v(d["mean_ap"])} '
          f'target_se {v(d["target_se"])} '
          f'delta_vs_band {v(c["delta_vs_band"])} '
          f'wilcoxon_p_vs_band {pv(c["wilcoxon_p_vs_band"])} n_paired {c["n_paired"]} '
          f'delta_vs_k0 {v(c["delta_vs_k0"])} '
          f'wilcoxon_p_vs_k0 {pv(c["wilcoxon_p_vs_k0"])}')
    return n + 1

def block_sweep(n):
    import glob
    fs = sorted(glob.glob(f'{R}/oat_*.json'))
    head('one-factor-at-a-time configuration sweep around the reference')
    for h, nm in (('rf', 'cell_1000'), ('xgb', 'xgb_morgan')):
        r = g(f'{R}/{nm}.json')
        w(f'reference {h} macro {v(r["macro_auroc"])} seed_sd {v(r["seed_sd"])} '
          f'mean_ap {v(r["mean_ap"])} target_se {v(r["target_se"])}')
    for p in fs:
        d = json.load(open(p))
        name = os.path.basename(p)[4:-5]
        w(f'{name} macro {v(d["macro_auroc"])} seed_sd {v(d["seed_sd"])} '
          f'mean_ap {v(d["mean_ap"])} target_se {v(d["target_se"])}')
        w(f'{name}_spec ' + flat(d['spec']))
    return n + 1

def block_noise(n):
    import glob
    fs = sorted(glob.glob(f'{R}/noise_*.json'))
    head('training-label noise injected at the reference configuration')
    for q in fs:
        d = json.load(open(q))
        w(f'flip {d["spec"].get("flip", 0.0)} macro {v(d["macro_auroc"])} '
          f'seed_sd {v(d["seed_sd"])} mean_ap {v(d["mean_ap"])} '
          f'target_se {v(d["target_se"])}')
    return n + 1

def block_cohort_cells(n):
    d = g(f'{R}/cohort_cells.json')
    head('cohort variants, reference configuration')
    meta(d)
    for k, c in d.items():
        if k.startswith('_'): continue
        w(f'{k} macro {v(c["macro"])} seed_sd {v(c["seed_sd"])} '
          f'target_se {v(c["target_se"])} per_target_sd {v(c["per_target_sd"])} '
          f'n_targets {c["n_targets"]} median_train_rows {c["median_train_rows"]} '
          f'dedup {c["dedup"]} constituent_excluded {c["constituent_excluded"]}')
        if c.get('per_seed_macro'):
            w(f'{k}_per_seed_macro ' + ','.join(
                f'{s}={v(x)}' for s, x in c['per_seed_macro'].items()))
    return n + 1

PROTOCOL_ARTEFACTS = ('protocols.json', 'protocols_dmpnn.json',
                      'protocols_gin.json', 'protocols_xgb.json')

def block_protocols(n):
    head('random and scaffold cross-validation, full corpus')
    for i, nm in enumerate(PROTOCOL_ARTEFACTS):
        d = g(f'{R}/{nm}')
        m = d.get('_meta') or {}
        if not i:
            meta(d)
            for k in ('n_rows', 'n_scaffolds', 'corpus', 'dedup_rule'):
                if k in m: w(f'{k} {m[k]}')
        h = m.get('model', 'rf')
        for k, a in d['aggregate'].items():
            w(f'{h} {k} pooled {v(a["pooled_mean"])} '
              f'macro {v(a.get("macro_mean"))} '
              f'n_targets_macro {a.get("n_targets_macro")} '
              f'across_seed_sd {v(a["across_seed_sd"])} '
              f'within_seed_fold_sd {v(a["mean_within_seed_fold_sd"])} '
              f'median_train_rows {a["median_train_rows"]} n_seeds {a["n_seeds"]}')
        for k, per in d['per_seed'].items():
            w(f'{h} {k}_pooled_per_seed '
              + ','.join(f'{z}={v(per[z]["pooled"])}' for z in per))
    return n + 1

def block_lattice(n):
    d = g(f'{R}/lattice.json')
    head('aggregation, deduplication and split as a lattice')
    for k, c in d['cells'].items():
        w(f'{k} pooled {v(c["pooled"])} macro {v(c["macro"])} '
          f'n_targets {c["n_targets"]}')
    for f, x in d['effects'].items():
        w(f'{f} ' + ' '.join(f'{a}={v(b)}' for a, b in x.items()))
    return n + 1

def block_splits(n):
    head('leave-one-family-out and cross-E3 protocols, reference configuration')
    for nm in ('lofo', 'cross_e3'):
        d = g(f'{R}/{nm}.json')
        m = d.get('_meta') or {}
        w(f'{nm} cohort {m.get("cohort")} n_folds {m.get("n_folds")} '
          f'macro {v(d["macro_auroc"])} seed_sd {v(d["seed_sd"])} '
          f'mean_ap {v(d["mean_ap"])} target_se {v(d["target_se"])} '
          f'per_fold_sd {v(d["per_target_sd"])}')
        w(f'{nm}_per_seed_macro '
          + ','.join(f'{a}={v(b)}' for a, b in d['per_seed_macro'].items()))
    return n + 1

def block_calibration(n):
    d = g(f'{R}/calibration.json')
    head('calibration and coverage, reference arm, from stored predictions')
    w('source ' + d['source'])
    w('seeds ' + ','.join(str(x) for x in d['seeds']))
    ps = d['per_seed']; s0 = list(ps)[0]
    w(f'n_pooled {ps[s0]["n"]}'); w(f'n_targets {ps[s0]["n_targets"]}')
    for k, a in d['aggregate'].items():
        w(f'{k} {v(a["mean"])} sample_sd {v(a["sample_sd"])}')
    for k in ('brier_raw', 'ece10_raw', 'ece10_temperature', 'ece10_platt'):
        w(f'{k}_per_seed ' + ','.join(f'{q}={v(ps[q][k])}' for q in ps))
    ca = d['coverage_aggregate']
    for c in sorted(ca, key=float, reverse=True):
        r = ca[c]
        w(f'coverage {c} n {r["n"]} pos_rate {v(r["pos_rate"])} '
          f'error_rate {v(r["error_rate"])} majority_error {v(r["majority_error"])} '
          f'auroc {v(r["auroc"])} brier {v(r["brier"])}')
    return n + 1

def block_similarity(n):
    d = g(f'{R}/similarity.json')
    head('maximum Tanimoto to the nearest training compound, by protocol')
    m = d.get('_meta', {})
    for k in ('cv_seed', 'n_rows', 'loto_folds', 'source_folds', 'nbins'):
        if k in m: w(f'{k} {m[k]}')
    for k, x in d.items():
        if k.startswith('_'): continue
        w(f'{k} n {x["n"]} median {x["median"]} mean {x["mean"]} '
          f'q05 {x["q05"]} q25 {x["q25"]} q75 {x["q75"]} q95 {x["q95"]} '
          f'frac_ge_090 {x["frac_ge_090"]} frac_eq_1 {x["frac_eq_1"]}')
    return n + 1

def block_overlap(n):
    d, o = g(f'{R}/retained_65.json'), g(f'{R}/overlap.json')
    head('reference on the retained cohort, split by whether the test compound '
         'occurs verbatim in training')
    meta(d); agg(d)
    for k in ('novel', 'seen'):
        w(f'{k} macro {v(o[k]["macro"])} seed_sd {v(o[k]["seed_sd"])} '
          f'n_folds {o[k]["n_folds"]}')
    return n + 1


# ported-experiment blocks

def block_temporal(n):
    d = g(f'{R}/temporal.json')
    head('temporal-prospective split, train before 2023 and test 2024')
    meta(d)
    w(f'macro_auroc {v(d["macro_auroc"])}'); w(f'seed_sd {v(d["seed_sd"])}')
    w(f'per_target_sd {v(d["per_target_sd"])}'); w(f'target_se {v(d["target_se"])}')
    w(f'n_test_targets_total {d["n_test_targets_total"]}')
    w(f'n_test_targets_evaluable {d["n_test_targets_evaluable"]}')
    w(f'n_train_rows {d["n_train_rows"]}'); w(f'n_test_rows {d["n_test_rows"]}')
    w('per_seed_macro ' + ','.join(f'{k}={v(x)}' for k, x in d['per_seed_macro'].items()))
    return n + 1

def block_nonkinase(n):
    d = g(f'{R}/nonkinase.json')
    head('non-kinase subset robustness')
    meta(d)
    for k, c in d['conditions'].items():
        w(f'{k} n_targets {c["n_targets"]} morgan_auroc {v(c["morgan_auroc"])} '
          f'full_auroc {v(c["full_auroc"])} '
          f'delta_full_vs_morgan {v(c["delta_full_vs_morgan"])} '
          f'wilcoxon_p {pv(c["wilcoxon_p"])} delta_vs_C0 {v(c["delta_vs_C0"])}')
    return n + 1

def block_cross_publication(n):
    d = g(f'{R}/cross_publication.json')
    head('within-target cross-publication cascade')
    meta(d)
    w('arms ' + ','.join(f'{k}={v(x)}' for k, x in d['arms'].items()))
    b = d['bound']
    w(f'bound_random_minus_crosspub {v(b["point"])} ci95 {b["ci95"][0]},{b["ci95"][1]}')
    c = d['crosspub_minus_loto']
    w(f'crosspub_minus_loto {v(c["point"])} ci95 {c["ci95"][0]},{c["ci95"][1]}')
    return n + 1

def block_hpo_trials(n):
    d = g(f'{R}/hpo_trials.json')
    head('hyperparameter-search trial population')
    meta(d)
    w(f'hpo_dir {d["_meta"]["hpo_dir"]}')
    w('studies ' + ','.join(os.path.basename(s) for s in d['_meta']['sources']))
    sc = d['search_cohort']
    w(f'search_cohort n_targets {sc["n_targets"]}')
    w('search_cohort targets ' + ','.join(sc['targets']))
    w(f'n_trials {d["n_trials"]} auroc_mean {v(d["auroc_mean"])} '
      f'auroc_max {v(d["auroc_max"])} auroc_std {v(d["auroc_std"])}')
    w(f'best_auroc {v(d["best_auroc"])}')
    w('best_config ' + ','.join(f'{k}={x}' for k, x in d['best_config'].items()))
    for h, c in d['per_head'].items():
        w(f'head {h} n_trials {c["n_trials"]} mean_auroc {v(c["mean_auroc"])} '
          f'max_auroc {v(c["max_auroc"])} median_auroc {v(c["median_auroc"])}')
    for flag, c in d['flag_marginals'].items():
        w(f'flag {flag} n_on {c["n_on"]} n_off {c["n_off"]} '
          f'mean_auroc_on {v(c["mean_auroc_on"])} '
          f'mean_auroc_off {v(c["mean_auroc_off"])} '
          f'delta_on_minus_off {v(c["delta_on_minus_off"])}')
    return n + 1

def block_plm_scaling(n):
    d = g(f'{R}/plm_scaling.json')
    head('ESM-2 scaling ladder, Morgan plus protein embeddings')
    meta(d)
    for k, c in d.items():
        if k.startswith('_'): continue
        line = f'{k} macro_auroc {v(c["macro_auroc"])} seed_sd {v(c["seed_sd"])} ' \
               f'n_targets {c["n_targets"]}'
        if 'emb_dim' in c: line += f' emb_dim {c["emb_dim"]}'
        w(line)
    return n + 1


def block_hpo_fanova(n):
    d = g(f'{R}/hpo_fanova.json')
    head('hyperparameter importance over the deposited searches')
    m = d['_meta']
    w(f'method {m["method"]}')
    w(f'fanova_seed {m["fanova_seed"]}')
    w(f'full_model {m["full_model"]}')
    w('databases ' + ','.join(m['databases']))
    for st, r in d['per_study'].items():
        w(f'{st} n_completed {r["n_completed"]} full_model_r2 {v(r["full_model_r2"])} '
          f'surrogate_n_features {r["surrogate_n_features"]}')
        w(f'{st} importance ' + ' '.join(f'{k}={v(x)}' for k, x in r['fanova_importance'].items()))
        w(f'{st} ranking ' + ','.join(r['ranking']))
    c = d['consensus']
    w('consensus importance ' + ' '.join(f'{k}={v(x)}' for k, x in c['mean_importance'].items()))
    w('consensus ranking ' + ','.join(c['ranking']))
    for a, b in c['stable_orderings']:
        w(f'stable_ordering {a} {b}')
    for k, r in d['parameter_ranges'].items():
        ch = r.get('choices')
        if ch: w(f'range {k} {r["type"]} ' + ','.join(str(x) for x in ch))
        elif 'low' in r: w(f'range {k} {r["type"]} {r["low"]} {r["high"]}')
        else: w(f'range {k} {r["type"]}')
    return n + 1


def block_hpo_validate(n):
    d = g(f'{R}/hpo_validate.json')
    head('multi-seed validation of the top search configurations')
    meta(d)
    w('studies ' + ','.join(d['studies']))
    w(f'n_configs {d["n_configs"]}')
    for c in d['configs']:
        w(f'rank {c["rank"]} hpo_seed {c["hpo_seed"]} trial {c["trial_number"]} '
          f'head {c["head_type"]} search_objective {v(c["search_objective"])} '
          f'macro_auroc {v(c["macro_auroc"])} seed_sd {v(c["seed_sd"])} '
          f'mean_ap {v(c["mean_ap"])} target_se {v(c["target_se"])} '
          f'n_targets {c["n_targets_paired"]}')
        w(f'rank {c["rank"]} params ' + ','.join(f'{k}={x}' for k, x in c['params'].items()))
        w(f'rank {c["rank"]} per_seed_macro '
          + ','.join(f'{k}={v(x)}' for k, x in c['per_seed_macro'].items()))
    return n + 1


# default reproduction renders no block derived from the deposited Optuna studies
DEFAULT_BLOCKS = [block_cohort, block_ladder, block_warhead_variants, block_factorial,
          block_panel, block_stats, block_representation, block_fewshot,
          block_sweep, block_noise, block_cohort_cells, block_protocols,
          block_lattice, block_splits, block_calibration, block_similarity,
          block_overlap, block_temporal, block_nonkinase, block_cross_publication,
          block_plm_scaling]
HPO_BLOCKS = [block_hpo_trials, block_hpo_fanova, block_hpo_validate]

def build(blocks, stem):
    n = 1
    for b in blocks: n = b(n)
    os.makedirs(R, exist_ok=True)
    out, k = [], 0
    for line in L:
        if line.startswith('*** @@: '):
            k += 1; line = line.replace('@@', str(k), 1)
        out.append(line)
    body = '\n'.join(out).lstrip() + '\n'
    from datetime import datetime, timezone
    doc = f'{R}/{stem}_{datetime.now(timezone.utc):%Y%m%dT%H%M%SZ}.txt'
    with open(doc, 'w') as f: f.write(body)
    print(f'{doc}: {k} blocks, {len(out)} lines', file=sys.stderr)


# runners

def _env():
    return dict(os.environ, PYTHONPATH='.' + os.pathsep + os.environ.get('PYTHONPATH', ''))

def _first_diff(a, b, prefix=''):
    """Dotted path to the first key where a deposited and a fresh fold dict disagree."""
    if isinstance(a, dict) and isinstance(b, dict):
        for k in sorted(set(a) | set(b), key=str):
            if k not in a or k not in b:
                return f'{prefix}{k}'
            sub = _first_diff(a[k], b[k], f'{prefix}{k}.')
            if sub is not None:
                return sub
        return None
    return None if a == b else prefix.rstrip('.')

def ensure_folds():
    """The LOTO and LOFO fold files are rebuilt from the corpus and checked here:
    each is built fresh under a temporary directory and compared to the deposited
    copy, so a stale deposited input fails by name instead of being used silently.
    The cross-publication and temporal fold files need data/master_df.csv, which is
    not in the public release, so they cannot be rebuilt and are not checked. Each
    rebuildable file is also checked against its recorded croissant sha256, so a
    regeneration cannot desynchronise the metadata without failing here."""
    import hashlib, tempfile, shutil
    import pandas as pd
    from pathlib import Path
    from experiments.build_folds import (build_primary_folds, build_lofo_folds,
                                         write_json)
    recorded = {o['contentUrl']: o.get('sha256')
                for o in (json.load(open('data/croissant.json')).get('distribution') or [])}
    pub = pd.read_csv('data/protac_bench.csv')
    fresh = {'data/loto_primary_folds.json': build_primary_folds(),
             'data/lofo_folds.json': build_lofo_folds(pub)}
    with tempfile.TemporaryDirectory() as td:
        for path, payload in fresh.items():
            tmp = os.path.join(td, os.path.basename(path))
            write_json(Path(tmp), payload)
            if not os.path.exists(path):
                print('generating', path, file=sys.stderr)
                shutil.copyfile(tmp, path)
            else:
                have, want = json.load(open(path)), json.load(open(tmp))
                if have != want:
                    raise SystemExit(
                        f'{path} is stale: it differs from a fresh rebuild at key '
                        f'{_first_diff(have, want)!r}; regenerate with '
                        f'experiments/build_folds.py')
            digest = hashlib.sha256(open(path, 'rb').read()).hexdigest()
            if recorded.get(path) != digest:
                raise SystemExit(
                    f'{path}: sha256 {digest} does not match the value recorded in '
                    f'data/croissant.json ({recorded.get(path)}); recompute the '
                    f'croissant sha256 after regenerating the file')

def ensure_embeddings():
    """The embedding matrices are deposited with the corpus; rebuild any that is
    absent from the corpus and the released sequences, so the representation arms
    never raise on a clone."""
    need = [f for f in ('data/embeddings/chemberta_rows.npy',
                        'data/embeddings/esm2_650m_targets.npy',
                        'data/embeddings/target_ids.npy') if not os.path.exists(f)]
    if not need: return
    print('building embeddings', ', '.join(need), file=sys.stderr)
    subprocess.run([sys.executable, 'experiments/build_embeddings.py'],
                   check=True, env=_env())

def run_pass(outs, argv, label, resume):
    """Run an experiment script as a subprocess. Recomputes by default; under
    --resume, skipped when every artefact it writes already exists."""
    outs = [outs] if isinstance(outs, str) else list(outs)
    if resume and all(os.path.exists(o) for o in outs):
        print(f'have {label}', file=sys.stderr); return
    print(f'--- {label}: {" ".join(argv)} ---', file=sys.stderr, flush=True)
    r = subprocess.run([sys.executable, *argv], env=_env())
    if r.returncode:
        # a declared released-data absence is logged and skipped so the overnight
        # sweep keeps accumulating; any other failure still aborts.
        reason = absence(label)
        if reason is None:
            raise subprocess.CalledProcessError(r.returncode, [sys.executable, *argv])
        print(f'absent {label}: {reason}', file=sys.stderr)

def run_graph_heads(resume):
    """GIN and D-MPNN panel heads on the primary cohort, written in the engine's
    schema. Requires a CUDA device."""
    outs = [f'{R}/gin.json', f'{R}/dmpnn.json']
    if resume and all(os.path.exists(o) for o in outs):
        print('have gin, dmpnn', file=sys.stderr); return
    import tempfile, shutil
    shard = tempfile.mkdtemp(prefix='gnn_shard_')
    try:
        print('--- graph_heads: experiments/graph_heads.py (needs CUDA) ---',
              file=sys.stderr, flush=True)
        subprocess.run([sys.executable, 'experiments/graph_heads.py',
                        '--output', os.path.join(shard, 'gnn_baselines.json')],
                       check=True, env=_env())
        from experiments.graph_heads import merge
        merge(shard, outdir=R)
    finally:
        shutil.rmtree(shard, ignore_errors=True)


CELLS = ('1111', '1000', '1010', '1100', '1001', '1110', '1101', '1011',
         '0010', '0100', '0110', '0011', '0101', '0111')
NOISE = (0.0, 0.02, 0.05, 0.10, 0.15, 0.20, 0.25, 0.30, 0.35, 0.40)

# the two co-primary cohorts: (name, fold source, exclusion overrides, split label)
COHORTS = (('primary', None, {}, None),
           ('retained', 'retained', dict(constituent=False, dedup=False),
            'loto_eligible_retained'))

def _artefact(name, cohort):
    """Artefact stem per (arm, cohort); the retained reference keeps its
    established name so the non-engine passes still resolve it."""
    if cohort == 'primary': return name
    return 'retained_65' if name == 'cell_1000' else f'{name}__retained'

def _cell(cid):
    m, w_, a, k = (int(x) for x in cid)
    return dict(morgan=bool(m), warhead=bool(w_), admet=bool(a),
                k=5 if k else 0, reps=5)

# the registry of engine arms: (name, spec, fold source, split label)
ARMS = ([(f'cell_{c}', _cell(c), None, None) for c in CELLS]
        + [(f'fewshot_k{k}', dict(morgan=True, warhead=True, admet=True, k=k, reps=5),
            None, None) for k in (1, 3, 10)]
        + [(f'fewshot_k{k}_random',
            dict(morgan=True, warhead=True, admet=True, k=k, reps=5, shots='random'),
            None, None) for k in (1, 3, 5, 10)]
        + [('warhead_self_excluded',
            dict(morgan=True, warhead=True, self_excl=True), None, None),
           ('oat_bits512', dict(morgan=True, nbits=512), None, None),
           ('oat_bits1024', dict(morgan=True, nbits=1024), None, None),
           ('oat_radius3', dict(morgan=True, radius=3), None, None),
           ('oat_msl1', dict(morgan=True, rf=dict(min_samples_leaf=1)), None, None),
           ('oat_cw_none', dict(morgan=True, rf=dict(class_weight=None)), None, None),
           ('oat_trees100', dict(morgan=True, rf=dict(n_estimators=100)), None, None),
           ('oat_all_defaults',
            dict(morgan=True, rf=dict(n_estimators=100, min_samples_leaf=1,
                                      class_weight=None)), None, None),
           ('oat_xgb_depth3', dict(morgan=True, model='xgb', xgb=dict(max_depth=3)),
            None, None),
           ('oat_xgb_depth10', dict(morgan=True, model='xgb', xgb=dict(max_depth=10)),
            None, None),
           ('oat_xgb_lr003',
            dict(morgan=True, model='xgb', xgb=dict(learning_rate=0.03)), None, None),
           ('oat_xgb_subsample08',
            dict(morgan=True, model='xgb', xgb=dict(subsample=0.8)), None, None)]
        + [(f'noise_{int(round(f * 1000)):03d}', dict(morgan=True, flip=f),
            None, None) for f in NOISE]
        + [('xgb_morgan', dict(morgan=True, model='xgb'), None, None),
           ('lofo', dict(morgan=True), 'lofo', 'lofo_family_mapped'),
           ('cross_e3', dict(morgan=True, exclusions=dict(constituent=False)),
            'e3', 'cross_e3_recruited_ligase'),
           ('chemberta', dict(morgan=False, chemberta=True), None, None),
           ('morgan_chemberta', dict(morgan=True, chemberta=True), None, None),
           ('morgan_esm', dict(morgan=True, esm=True), None, None),
           ('morgan_chemberta_esm', dict(morgan=True, chemberta=True, esm=True),
            None, None),
           ('chemberta_p64', dict(morgan=False, chemberta=True, emb_dim=64),
            None, None),
           ('morgan_chemberta_p64',
            dict(morgan=True, chemberta=True, emb_dim=64), None, None),
           ('morgan_esm_p64', dict(morgan=True, esm=True, emb_dim=64), None, None),
           ('morgan_chemberta_esm_p64',
            dict(morgan=True, chemberta=True, esm=True, emb_dim=64), None, None)])

def verify_against(prev):
    """Compare every registered arm against a previous copy of the suite, on
    stderr. An arm whose code path did not change is bit-identical per target."""
    same = changed = unpaired = 0
    for name, *_ in ARMS:
        a, b = f'{R}/{name}.json', f'{prev}/{name}.json'
        if not (os.path.exists(a) and os.path.exists(b)):
            unpaired += 1; continue
        x, y = json.load(open(a)), json.load(open(b))
        pa, pb = x.get('per_target', {}), y.get('per_target', {})
        shared = sorted(set(pa) & set(pb))
        moved = [t for t in shared if pa[t] != pb[t]]
        if not moved and x.get('macro_auroc') == y.get('macro_auroc'):
            same += 1
        else:
            changed += 1
            print(f'{name}: macro {y.get("macro_auroc")} -> {x.get("macro_auroc")}, '
                  f'{len(moved)} of {len(shared)} per-target values moved',
                  file=sys.stderr)
    print(f'verify: identical {same}, changed {changed}, unpaired {unpaired}',
          file=sys.stderr)

def run_core(seeds, resume, only=None):
    """Run every registered engine arm. Recomputes by default; under --resume an
    arm whose artefact exists is skipped. Feature matrices are cached per width
    and radius; predictions are stored only for the arms the derived passes read.
    """
    from src.cohort import load, folds_e3, folds_from_file
    from src.data_utils import compute_morgan, load_admet
    from src.engine import run
    c = load()
    smi = c['df'].smiles.tolist()
    Xa = load_admet()
    if np.isnan(Xa).any():
        raise ValueError(f'admet has {int(np.isnan(Xa).sum())} missing cells')
    sources = {'lofo': lambda: folds_from_file(c, 'data/lofo_folds.json'),
               'e3': lambda: folds_e3(c),
               'retained': lambda: [(t, c['tg'] == t) for t in c['eligible']]}
    cache = {}
    sel = [a for a in ARMS if not (only and a[0] != only)]
    print(f'{len(sel)} arms selected', file=sys.stderr)
    for name, spec, src, split in sel:
        # arms on the LOTO target folds dispatch both cohorts; a fixed fold family keeps its own
        cohorts = COHORTS if (src is None and split is None) else \
            (('primary', src, spec.get('exclusions', {}), split),)
        for cname, csrc, cexcl, csplit in cohorts:
            aspec = dict(spec, exclusions=cexcl) if cexcl else spec
            out = f'{R}/{_artefact(name, cname)}.json'
            if resume and os.path.exists(out):
                print(f'have {name} ({cname})', file=sys.stderr); continue
            key = (spec.get('radius', 2), spec.get('nbits', 2048))
            if key not in cache:
                cache[key] = compute_morgan(smi, radius=key[0], nbits=key[1])
            print(f'--- {name} ({cname}) {aspec} ---', file=sys.stderr, flush=True)
            run(name, aspec, c, cache[key], Xa, seeds, out=out,
                store=(name == 'cell_1000'), split=csplit,
                folds=sources[csrc]() if csrc else None, cohort_name=cname)


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--print-only', action='store_true',
                    help='rebuild the document from the artefacts on disk')
    ap.add_argument('--resume', action='store_true',
                    help='skip an experiment whose artefact already exists')
    ap.add_argument('--seeds', default=None,
                    help='explicit comma-separated seed override (default: the '
                         'canonical list)')
    ap.add_argument('--only', default=None, help='run one registered arm by name')
    ap.add_argument('--verify-against', default=None, metavar='DIR',
                    help='compare each arm against a previous copy of the suite')
    ap.add_argument('--hpo', action='store_true',
                    help='run and render only the hyperparameter-optimisation passes')
    ap.add_argument('--hpo-dir', default='data/hpo',
                    help='directory of deposited studies the --hpo passes read '
                         '(recorded in the rendered document)')
    ap.add_argument('--hpo-search', action='store_true',
                    help='run a fresh hyperparameter search, writing studies under '
                         'the --storage-dir (data/hpo_rerun by default, never data/hpo)')
    from experiments.hpo_search import add_search_args, run_search
    add_search_args(ap)
    a = ap.parse_args()
    if a.hpo_search:
        run_search(a)
        sys.exit(0)
    blocks, stem = (HPO_BLOCKS, 'reproduce_hpo') if a.hpo else (DEFAULT_BLOCKS, 'reproduce')
    if not a.print_only:
        from src.seeds import CANONICAL, parse
        seeds = parse(a.seeds) if a.seeds else list(CANONICAL)
        os.makedirs(R, exist_ok=True)  # artefact dir must exist before any arm writes
        if a.hpo:
            os.environ['PB_HPO_DIR'] = a.hpo_dir  # the study directory the passes read
            run_pass(f'{R}/hpo_trials.json', ['experiments/hpo_trials.py'],
                     'hpo_trials', a.resume)
            run_pass(f'{R}/hpo_fanova.json', ['experiments/hpo_fanova.py'],
                     'hpo_fanova', a.resume)
            run_pass(f'{R}/hpo_validate.json', ['experiments/hpo_validate.py'],
                     'hpo_validate', a.resume)
        else:
            ensure_folds()
            ensure_embeddings()
            run_core(seeds, a.resume, only=a.only)
            run_graph_heads(a.resume)
            run_pass(f'{R}/cohort_cells.json', ['experiments/cohort_cells.py'],
                     'cohort_cells', a.resume)
            run_pass(f'{R}/calibration.json', ['experiments/calibration.py'],
                     'calibration', a.resume)
            for h, out in (('rf', f'{R}/protocols.json'), ('xgb', f'{R}/protocols_xgb.json'),
                           ('gin', f'{R}/protocols_gin.json'),
                           ('dmpnn', f'{R}/protocols_dmpnn.json')):
                run_pass(out, ['experiments/protocols.py', h], f'protocols:{h}', a.resume)
            run_pass(f'{R}/corpus.json', ['experiments/corpus.py'], 'corpus', a.resume)
            run_pass(f'{R}/similarity.json', ['experiments/similarity.py'],
                     'similarity', a.resume)
            run_pass(f'{R}/overlap.json', ['experiments/overlap.py'], 'overlap', a.resume)
            run_pass(f'{R}/stats.json', ['experiments/stats.py'], 'stats', a.resume)
            run_pass(f'{R}/contrasts.json', ['experiments/contrasts.py'],
                     'contrasts', a.resume)
            run_pass(f'{R}/lattice.json', ['experiments/lattice.py'], 'lattice', a.resume)
            run_pass(f'{R}/temporal.json', ['experiments/temporal.py'],
                     'temporal', a.resume)
            run_pass(f'{R}/nonkinase.json', ['experiments/nonkinase.py'],
                     'nonkinase', a.resume)
            run_pass(f'{R}/cross_publication.json', ['experiments/cross_publication.py'],
                     'cross_publication', a.resume)
            run_pass(f'{R}/plm_scaling.json', ['experiments/plm_scaling.py'],
                     'plm_scaling', a.resume)
    build(blocks, stem)
    if not a.print_only and not a.hpo:
        from experiments.figures import main as render
        render()
    if a.verify_against: verify_against(a.verify_against)
