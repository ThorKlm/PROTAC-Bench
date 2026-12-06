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
def head(num, d): w(); w(f'*** {num}: {d} ***')  # explicit block number; experiment 3 is the baseline panel, its search half under --hpo

# artefacts not written by experiments/<stem>.py and not produced by a registered arm
RECOVER = {'gin.json': 'python reproduce.py --resume',
           'bond_mpnn.json': 'python reproduce.py --resume',
           'provenance.json': 'python experiments/build_embeddings.py',
           'protocols.json': 'python experiments/protocols.py rf',
           'protocols_xgb.json': 'python experiments/protocols.py xgb',
           'protocols_gin.json': 'python experiments/protocols.py gin',
           'protocols_bond_mpnn.json': 'python experiments/protocols.py bond_mpnn'}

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

PROTOCOL_ARTEFACTS = ('protocols.json', 'protocols_bond_mpnn.json',
                      'protocols_gin.json', 'protocols_xgb.json')
# the architecture panel: one arm per model class; the graph heads are primary-only
PANEL = ('cell_1000', 'xgb_morgan', 'knn_morgan', 'chemberta', 'morgan_esm',
         'gin', 'bond_mpnn')
GRAPH_HEADS = ('gin', 'bond_mpnn')
# only the reference cell and the non-graph panel baselines are rendered on both cohorts
DUAL_COHORT = frozenset(PANEL) - frozenset(GRAPH_HEADS)

# the one-at-a-time configuration sweep; supplementary arms evaluate primary only
OAT = ('oat_bits512', 'oat_bits1024', 'oat_radius3', 'oat_msl1', 'oat_cw_none',
       'oat_trees100', 'oat_all_defaults', 'oat_xgb_depth3', 'oat_xgb_depth10',
       'oat_xgb_lr003', 'oat_xgb_subsample08')


# core experiment 1: the resource

def _corpus():
    c = g(f'{R}/corpus.json')
    w(f'n_rows {c["n_rows"]}'); w(f'n_unique_targets {c["n_unique_targets"]}')
    w(f'n_unique_smiles {c["n_unique_smiles"]}')
    w(f'activity_rate {v(c["activity_rate"])}')
    # per-target measurement density; the cohort-defining thresholds are declared just above
    d = c['per_target_density']
    w(f'per_target_density n_targets {d["n_targets"]} min {d["min"]} '
      f'median {d["median"]} max {d["max"]} q25 {d["q25"]} q75 {d["q75"]}')
    for k, co in c['cohorts'].items():
        w(f'cohort {k} n_targets {co["n_targets"]} source {co["source"]}')
    w('e3_type ' + ','.join(f'{k}={x}' for k, x in c['e3_type'].items()))
    fam = c['target_family']
    w(f'target_family n_families {fam["n_families"]} n_unassigned {fam["n_unassigned"]}')
    for k, x in fam['composition'].items():
        w(f'family {k} n_targets {x}')
    mp = c['multi_publication']
    if mp.get('absent'):
        w(f'multi_publication absent: {mp["reason"]}')
    else:
        w(f'multi_publication n_targets {mp["n_targets"]} n_folds {mp["n_folds"]} '
          f'n_targets_multi_paper {mp["n_targets_multi_paper"]} source {mp["source"]}')
    w(f'n_targets_evaluable_loto {c["n_targets_evaluable_loto"]}')

def block_resource():
    head('1', 'the resource: entry and target counts, per-target measurement density '
         'and the eligibility thresholds, the E3 and target-family composition, the '
         'multi-publication replicate structure, the count of targets evaluable under '
         'held-out-target conditions, and the nearest-neighbour similarity distribution')
    meta(g(f'{R}/cell_1000.json'), base=True)  # the cohort definition, declared once
    _corpus(); _similarity()


# core experiment 2: protocol ladder

def _protocols():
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

def _cohorts_loto():
    # the two co-primary cohorts: retained-65 then deduplicated-61 leave-one-target-out
    for cn, stem in (('retained', 'retained_65'), ('primary', 'cell_1000')):
        a = g(f'{R}/{stem}.json'); am = a['_meta']
        w(f'cohort {cn} label {am.get("cohort")} n_folds {am.get("n_folds")} '
          f'constituent_excluded {am.get("constituent_excluded")} '
          f'smiles_dedup {am.get("smiles_dedup")} macro_auroc {v(a["macro_auroc"])}')

def _overlap():
    o = g(f'{R}/overlap.json')
    for k in ('novel', 'seen'):
        w(f'overlap {k} macro {v(o[k]["macro"])} seed_sd {v(o[k]["seed_sd"])} '
          f'n_folds {o[k]["n_folds"]}')

def _similarity_sweep():
    # the held-out-target drop as a gradient across nearest-neighbour similarity ceilings
    d = g(f'{R}/similarity_sweep.json'); m = d.get('_meta', {})
    w('similarity_sweep thresholds ' + ','.join(str(t) for t in m.get('thresholds', [])))
    for k, x in d.items():
        if k.startswith('_'): continue
        w(f'{k} n {x["n"]} frac_ge '
          + ','.join(f'{t}={f}' for t, f in x['frac_ge'].items()))

def block_protocol_ladder():
    head('2', 'protocol dependence: random and scaffold cross-validation, retained-65 '
         'and deduplicated-61 leave-one-target-out, novel-versus-seen overlap, and the '
         'similarity-resolution sweep across nearest-neighbour ceilings')
    _protocols(); _cohorts_loto(); _overlap(); _similarity_sweep()


# core experiment 3 (first half): the baseline panel

def block_architecture_panel():
    head('3', 'the baseline panel: one arm per model class, both co-primary cohorts')
    for nm in PANEL:
        for cn in ('primary', 'retained'):
            if cn == 'retained' and nm in GRAPH_HEADS:
                w(f'{nm} retained absent: the graph heads are computed on the '
                  f'primary cohort only'); continue
            stem = nm if cn == 'primary' else \
                ('retained_65' if nm == 'cell_1000' else f'{nm}__retained')
            d = g(f'{R}/{stem}.json'); m = d.get('_meta') or {}
            label = m.get('model') or (d.get('spec') or {}).get('architecture') or nm
            parts = [f'{nm} cohort {m.get("cohort_name", cn)}', f'model {label}',
                     f'macro {v(d["macro_auroc"])}']
            for k, lbl in (('seed_sd', 'seed_sd'), ('mean_ap', 'ap'),
                           ('target_se', 'target_se')):
                if d.get(k) is not None: parts.append(f'{lbl} {v(d[k])}')
            parts.append(f'folds {d.get("n_targets_paired")}')
            w(' '.join(parts))
            if m.get('model_params'):
                w('  ' + nm + ' ' + cn + ' model_params '
                  + ','.join(f'{a}={b}' for a, b in m['model_params'].items()))
    w('search_half --hpo')  # the hyperparameter search is the second half of experiment three


# core experiment 4: contribution and labelled budget

def _factorial():
    import glob
    fs = sorted(glob.glob(f'{R}/cell_[01][01][01][01].json'))
    for p in fs:
        d = json.load(open(p)); cid = d['arm'].split('_')[-1]
        w(f'cell_{cid} macro {v(d["macro_auroc"])} sd {v(d["seed_sd"])} '
          f'ap {v(d["mean_ap"])} se {v(d["target_se"])}')
    fct = g(f'{R}/contrasts.json')['factorial']
    for fac in 'MWAK':
        if fac in fct:
            w(f'marginal_{fac} {v(fct[fac]["marginal"])} '
              f'n_contrasts {fct[fac]["n_contrasts"]}')

def _ladder_steps():
    ct = g(f'{R}/contrasts.json')['ladder']
    ref = None
    for name, desc in LADDER:
        d = g(f'{R}/{name}.json')
        w(f'ladder {name} {desc} macro {v(d["macro_auroc"])} seed_sd {v(d["seed_sd"])}')
        if ref is None:
            ref = name
        else:
            c = ct[name]
            w(f'{name} delta_vs_C0 {v(c["delta_vs_C0"])} '
              f'wilcoxon_p_vs_C0 {pv(c["wilcoxon_p_vs_C0"])} improved {c["improved"]} '
              f'step_vs_previous {v(c["step_vs_previous"])} n_paired {c["n_paired"]}')

def _fewshot():
    pts = [(0, 'cell_1110'), (1, 'fewshot_k1'), (3, 'fewshot_k3'),
           (5, 'cell_1111'), (10, 'fewshot_k10')]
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

def block_contribution_budget():
    head('4', 'contribution and labelled budget: factorial attribution over Morgan, '
         'warhead transfer, ADMET and shots, the budget curve over k, and the '
         'stratified-versus-random selection comparison')
    _factorial(); _ladder_steps(); _fewshot()


# core experiment 5: calibration and applicability domain

def _calibration():
    d = g(f'{R}/calibration.json')
    w('source ' + d['source'])
    w('seeds ' + ','.join(str(x) for x in d['seeds']))
    ps = d['per_seed']; s0 = list(ps)[0]
    w(f'n_pooled {ps[s0]["n"]}'); w(f'n_targets {ps[s0]["n_targets"]}')
    for k, a in d['aggregate'].items():
        w(f'{k} {v(a["mean"])} sample_sd {v(a["sample_sd"])}')
    for k in ('brier_raw', 'ece10_raw', 'ece10_temperature', 'ece10_platt'):
        w(f'{k}_per_seed ' + ','.join(f'{q}={v(ps[q][k])}' for q in ps))
    # reliability curve: per-bin mean prediction and observed rate, averaged over seeds
    for i in range(len(ps[s0]['reliability_raw'])):
        mp = [ps[s]['reliability_raw'][i]['mean_p'] for s in ps
              if ps[s]['reliability_raw'][i]['n']]
        ob = [ps[s]['reliability_raw'][i]['obs'] for s in ps
              if ps[s]['reliability_raw'][i]['n']]
        if mp:
            w(f'reliability_raw bin {i} mean_p {v(float(np.mean(mp)))} '
              f'obs {v(float(np.mean(ob)))}')
    ca = d['coverage_aggregate']
    for c in sorted(ca, key=float, reverse=True):
        r = ca[c]
        w(f'coverage {c} n {r["n"]} pos_rate {v(r["pos_rate"])} '
          f'error_rate {v(r["error_rate"])} majority_error {v(r["majority_error"])} '
          f'auroc {v(r["auroc"])} brier {v(r["brier"])}')

def _domain_spread():
    from src.families import FAMILY_MAP
    d = g(f'{R}/cell_1000.json'); pt = d['per_target']
    w(f'per_target_spread sd {v(d["per_target_sd"])} se {v(d["target_se"])} '
      f'n_targets {d["n_targets_paired"]}')
    fam, unassigned = {}, 0
    for t, a in pt.items():
        f = FAMILY_MAP.get(t)
        if f is None: unassigned += 1; continue  # no family assignment, not inferred
        fam.setdefault(f, []).append(a)
    for f in sorted(fam):
        xs = fam[f]
        sd = v(float(np.std(xs, ddof=1))) if len(xs) > 1 else None
        w(f'family {f} n {len(xs)} mean {v(float(np.mean(xs)))} sd {sd}')
    means = [float(np.mean(xs)) for xs in fam.values()]
    w(f'per_family_variation n_families {len(fam)} n_unassigned {unassigned} '
      f'mean_of_family_means {v(float(np.mean(means)))} '
      f'sd_of_family_means {v(float(np.std(means, ddof=1)))}')

def block_calibration_ad():
    head('5', 'calibration and applicability domain: ECE raw and Platt-scaled, the '
         'reliability curve, the per-target spread and the per-family variation')
    _calibration(); _domain_spread()


# supplementary group (primary cohort only)

def _sweep():
    # explicit arm enumeration, not a glob, so no artefact enters the block by pattern
    for h, nm in (('rf', 'cell_1000'), ('xgb', 'xgb_morgan')):
        r = g(f'{R}/{nm}.json')
        w(f'reference {h} macro {v(r["macro_auroc"])} seed_sd {v(r["seed_sd"])} '
          f'mean_ap {v(r["mean_ap"])} target_se {v(r["target_se"])}')
    for name in OAT:
        d = g(f'{R}/{name}.json')
        w(f'{name} macro {v(d["macro_auroc"])} seed_sd {v(d["seed_sd"])} '
          f'mean_ap {v(d["mean_ap"])} target_se {v(d["target_se"])}')
        w(f'{name}_spec ' + flat(d['spec']))

def _splits():
    for nm in ('lofo', 'cross_e3'):
        d = g(f'{R}/{nm}.json'); m = d.get('_meta') or {}
        w(f'{nm} cohort {m.get("cohort")} n_folds {m.get("n_folds")} '
          f'macro {v(d["macro_auroc"])} seed_sd {v(d["seed_sd"])} '
          f'mean_ap {v(d["mean_ap"])} target_se {v(d["target_se"])} '
          f'per_fold_sd {v(d["per_target_sd"])}')
        w(f'{nm}_per_seed_macro '
          + ','.join(f'{a}={v(b)}' for a, b in d['per_seed_macro'].items()))

def _temporal():
    d = g(f'{R}/temporal.json'); meta(d)
    w(f'macro_auroc {v(d["macro_auroc"])}'); w(f'seed_sd {v(d["seed_sd"])}')
    w(f'per_target_sd {v(d["per_target_sd"])}'); w(f'target_se {v(d["target_se"])}')
    w(f'n_test_targets_total {d["n_test_targets_total"]}')
    w(f'n_test_targets_evaluable {d["n_test_targets_evaluable"]}')
    w(f'n_train_rows {d["n_train_rows"]}'); w(f'n_test_rows {d["n_test_rows"]}')
    w('per_seed_macro ' + ','.join(f'{k}={v(x)}' for k, x in d['per_seed_macro'].items()))

def _nonkinase():
    d = g(f'{R}/nonkinase.json'); meta(d)
    for k, c in d['conditions'].items():
        w(f'{k} n_targets {c["n_targets"]} morgan_auroc {v(c["morgan_auroc"])} '
          f'full_auroc {v(c["full_auroc"])} '
          f'delta_full_vs_morgan {v(c["delta_full_vs_morgan"])} '
          f'wilcoxon_p {pv(c["wilcoxon_p"])} delta_vs_C0 {v(c["delta_vs_C0"])}')

def _similarity():
    # nearest-neighbour Tanimoto distribution under each split protocol
    d = g(f'{R}/similarity.json'); m = d.get('_meta', {})
    for k in ('cv_seed', 'n_rows', 'loto_folds', 'source_folds', 'nbins'):
        if k in m: w(f'{k} {m[k]}')
    for k, x in d.items():
        if k.startswith('_'): continue
        w(f'{k} n {x["n"]} median {x["median"]} mean {x["mean"]} '
          f'q05 {x["q05"]} q25 {x["q25"]} q75 {x["q75"]} q95 {x["q95"]} '
          f'frac_ge_090 {x["frac_ge_090"]} frac_eq_1 {x["frac_eq_1"]}')

def _plm_scaling():
    d = g(f'{R}/plm_scaling.json'); meta(d)
    for k, c in d.items():
        if k.startswith('_'): continue
        line = f'{k} macro_auroc {v(c["macro_auroc"])} seed_sd {v(c["seed_sd"])} ' \
               f'n_targets {c["n_targets"]}'
        if 'emb_dim' in c: line += f' emb_dim {c["emb_dim"]}'
        w(line)

def _cohort_cells():
    d = g(f'{R}/cohort_cells.json'); meta(d)
    for k, c in d.items():
        if k.startswith('_'): continue
        w(f'{k} macro {v(c["macro"])} seed_sd {v(c["seed_sd"])} '
          f'target_se {v(c["target_se"])} per_target_sd {v(c["per_target_sd"])} '
          f'n_targets {c["n_targets"]} median_train_rows {c["median_train_rows"]} '
          f'dedup {c["dedup"]} constituent_excluded {c["constituent_excluded"]}')

def _cross_publication():
    d = g(f'{R}/cross_publication.json'); meta(d)
    w('arms ' + ','.join(f'{k}={v(x)}' for k, x in d['arms'].items()))
    b = d['bound']
    w(f'bound_random_minus_crosspub {v(b["point"])} ci95 {b["ci95"][0]},{b["ci95"][1]}')
    c = d['crosspub_minus_loto']
    w(f'crosspub_minus_loto {v(c["point"])} ci95 {c["ci95"][0]},{c["ci95"][1]}')

def block_supplementary():
    head('S', 'supplementary group, primary cohort only: one-at-a-time configuration '
         'sweep, leave-one-family-out, cross-E3, temporal-prospective, non-kinase '
         'subsets, protein-language-model scaling, '
         'deduplication sensitivity, within-target cross-publication cascade')
    w('cohort_scope primary')  # every supplementary arm evaluates the primary cohort only
    _sweep(); _splits(); _temporal(); _nonkinase()
    _plm_scaling(); _cohort_cells(); _cross_publication()


# core experiment 3 (second half): hyperparameter search (rendered only under --hpo)

def _hpo_trials():
    d = g(f'{R}/hpo_trials.json'); meta(d)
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

def _hpo_fanova():
    d = g(f'{R}/hpo_fanova.json'); m = d['_meta']
    w(f'method {m["method"]}'); w(f'fanova_seed {m["fanova_seed"]}')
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

def _hpo_validate():
    d = g(f'{R}/hpo_validate.json'); meta(d)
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

def block_hpo():
    head('3', 'hyperparameter search and selection bias: the trial population, the '
         'variance attribution, and the multi-seed validation of the top configurations')
    _hpo_trials(); _hpo_fanova(); _hpo_validate()


# five contiguous core blocks; experiment three's search half renders under --hpo
DEFAULT_BLOCKS = [block_resource, block_protocol_ladder, block_architecture_panel,
                  block_contribution_budget, block_calibration_ad, block_supplementary]
HPO_BLOCKS = [block_hpo]

def build(blocks, stem):
    for b in blocks: b()
    os.makedirs(R, exist_ok=True)
    body = '\n'.join(L).lstrip() + '\n'
    k = sum(1 for line in L if line.startswith('*** '))
    from datetime import datetime, timezone
    doc = f'{R}/{stem}_{datetime.now(timezone.utc):%Y%m%dT%H%M%SZ}.txt'
    with open(doc, 'w') as f: f.write(body)
    print(f'{doc}: {k} blocks, {len(L)} lines', file=sys.stderr)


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
    --resume, skipped when every artefact it writes already exists. A nonzero
    return aborts: there is no silent skip."""
    outs = [outs] if isinstance(outs, str) else list(outs)
    if resume and all(os.path.exists(o) for o in outs):
        print(f'have {label}', file=sys.stderr); return
    print(f'--- {label}: {" ".join(argv)} ---', file=sys.stderr, flush=True)
    r = subprocess.run([sys.executable, *argv], env=_env())
    if r.returncode:
        raise subprocess.CalledProcessError(r.returncode, [sys.executable, *argv])

def run_graph_heads(resume):
    """GIN and bond-MPNN panel heads on the primary cohort, written in the engine's
    schema. Requires a CUDA device."""
    outs = [f'{R}/gin.json', f'{R}/bond_mpnn.json']
    if resume and all(os.path.exists(o) for o in outs):
        print('have gin, bond_mpnn', file=sys.stderr); return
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
        + [('oat_bits512', dict(morgan=True, nbits=512), None, None),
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
        + [('xgb_morgan', dict(morgan=True, model='xgb'), None, None),
           # kNN at Morgan 2048 r2 to match the panel; the legacy baseline used 512
           ('knn_morgan', dict(morgan=True, model='knn', nbits=2048), None, None),
           ('lofo', dict(morgan=True), 'lofo', 'lofo_family_mapped'),
           ('cross_e3', dict(morgan=True, exclusions=dict(constituent=False)),
            'e3', 'cross_e3_recruited_ligase'),
           ('chemberta', dict(morgan=False, chemberta=True), None, None),
           ('morgan_esm', dict(morgan=True, esm=True), None, None)])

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
        # only the reference cell and panel baselines dispatch both cohorts; every other arm is primary-only
        cohorts = COHORTS if (src is None and split is None and name in DUAL_COHORT) else \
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
                           ('bond_mpnn', f'{R}/protocols_bond_mpnn.json')):
                run_pass(out, ['experiments/protocols.py', h], f'protocols:{h}', a.resume)
            run_pass(f'{R}/corpus.json', ['experiments/corpus.py'], 'corpus', a.resume)
            run_pass([f'{R}/similarity.json', f'{R}/similarity_sweep.json'],
                     ['experiments/similarity.py'], 'similarity', a.resume)
            run_pass(f'{R}/overlap.json', ['experiments/overlap.py'], 'overlap', a.resume)
            run_pass(f'{R}/contrasts.json', ['experiments/contrasts.py'],
                     'contrasts', a.resume)
            run_pass(f'{R}/temporal.json', ['experiments/temporal.py'],
                     'temporal', a.resume)
            run_pass(f'{R}/nonkinase.json', ['experiments/nonkinase.py'],
                     'nonkinase', a.resume)
            run_pass(f'{R}/cross_publication.json', ['experiments/cross_publication.py'],
                     'cross_publication', a.resume)
            run_pass(f'{R}/plm_scaling.json', ['experiments/plm_scaling.py'],
                     'plm_scaling', a.resume)
    build(blocks, stem)
    if not a.print_only:
        from experiments.figures import main as render
        render()
    if a.verify_against: verify_against(a.verify_against)
