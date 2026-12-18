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
# the running seed list is enforced across every rendered artefact; the first
# artefact's commit is the reference against which later ones are compared
PROV = {'expect_seeds': None, 'base_commit': None, 'noted': set()}
# fold files the released corpus can rebuild; ensure_folds regenerates and names them, everything else stops by name when absent
REBUILDABLE_FOLDS = ('data/loto_primary_folds.json', 'data/lofo_folds.json',
                     'data/cross_lab_folds.json', 'data/temporal_prospective_folds.json')
REGEN = []  # fold files this run regenerated, named in the document by block_provenance
def w(s=''): L.append(s)
def head(num, d): w(); w(f'*** {num}: {d} ***')  # explicit block number; experiment 3 is the baseline panel, its search half under --hpo

REQUIRED_PYTHON = '3.12.16'  # the pinned interpreter; the suite checks it and fails by name
def check_python():
    """Fail by name when the running interpreter is not the pinned version."""
    v = '.'.join(str(x) for x in sys.version_info[:3])
    if v != REQUIRED_PYTHON:
        raise SystemExit(f'interpreter is Python {v}, but the suite pins Python '
                         f'{REQUIRED_PYTHON}; create the virtual environment with the '
                         f'pinned interpreter as the README directs')

GRAPH_ABSENCE_REASON = 'CUDA device required for the graph heads; none is available on this host'
def _write_absent(path, reason):
    """Record an explicit absence for a block whose input this host lacks."""
    with open(path, 'w') as f:
        json.dump({'absent': True, 'reason': reason}, f, indent=1)
def cuda_available():
    r = subprocess.run([sys.executable, '-c',
                        'import sys, torch; sys.exit(0 if torch.cuda.is_available() else 3)'],
                       env=_env())
    return r.returncode == 0

# artefacts not written by experiments/script_NN_<stem>.py and not produced by a registered arm
RECOVER = {'gin.json': 'python reproduce.py --resume',
           'bond_mpnn.json': 'python reproduce.py --resume',
           'multiplicity.json': 'python experiments/script_08_contrasts.py',
           'equivalence.json': 'python experiments/script_08_contrasts.py',
           'cohort_sensitivity.json': 'python experiments/script_19_cohortsens.py',
           'provenance.json': 'python experiments/script_02_build_embeddings.py',
           'protocols.json': 'python experiments/script_05_protocols.py rf',
           'protocols_xgb.json': 'python experiments/script_05_protocols.py xgb',
           'protocols_gin.json': 'python experiments/script_05_protocols.py gin',
           'protocols_bond_mpnn.json': 'python experiments/script_05_protocols.py bond_mpnn'}

def _prov(p, d):
    """Enforce the running seed list across every rendered artefact and surface a
    commit that differs from the first artefact, so a resumed mixed state is
    stopped by name or printed rather than left invisible."""
    m = d.get('_meta') or d.get('meta') or {}
    seeds = m.get('seeds') if m.get('seeds') is not None else d.get('seeds')
    if (seeds is not None and PROV['expect_seeds'] is not None
            and [int(x) for x in seeds] != PROV['expect_seeds']):
        raise SystemExit(f'{p}: artefact seed list {list(seeds)} does not match the '
                         f'running seed configuration {PROV["expect_seeds"]}; remove '
                         f'the stale artefact and rerun, or pass --seeds to match it')
    commit = m.get('git_commit')
    if commit is not None:
        if PROV['base_commit'] is None:
            PROV['base_commit'] = commit
        elif commit != PROV['base_commit'] and p not in PROV['noted']:
            PROV['noted'].add(p)
            w(f'provenance {os.path.basename(p)} git_commit {commit} differs from '
              f'first-block commit {PROV["base_commit"]}')

def g(p):
    """Read an artefact, naming the command that regenerates it when absent."""
    try:
        with open(p) as f:
            d = json.load(f)
    except FileNotFoundError:
        base = os.path.basename(p)
        stem = base.rsplit('.', 1)[0]
        stem = stem[:-len('_predictions')] if stem.endswith('_predictions') else stem
        import glob
        hits = glob.glob(f'experiments/script_[0-9][0-9]_{stem}.py')  # numbered script for this stem, if any
        cmd = (RECOVER.get(base) or (f'python {hits[0]}' if hits
               else f'python reproduce.py --only {stem}'))
        raise FileNotFoundError(f'{p} is absent; run {cmd}') from None
    _prov(p, d)
    return d

def v(x, n=4): return round(float(x), n) if isinstance(x, (int, float)) else x
def pv(x):
    if x is None: return 'undefined'  # an undefined test is never printed as a number
    x = float(x)
    return f'{x:.2e}' if x < 1e-4 else round(x, 4)

# the bond-MPNN arm keeps the reverse bond and omits the residual: a display label, never a stored key
BOND_MPNN_LABEL = 'bond-MPNN (simplified undirected bond-message network, not a directed Chemprop MPNN)'
def disp(label):
    return BOND_MPNN_LABEL if label == 'bond-MPNN' else label

_PREV = {}
def ap_baseline(key):
    """Mean per-target positive prevalence for a cohort: the comparator for average
    precision, computed at render time from the cohort so no arm is re-run."""
    if key not in _PREV:
        from src.cohort import load as _load, folds_e3, folds_from_file
        if '_c' not in _PREV: _PREV['_c'] = _load()
        c = _PREV['_c']
        y, tg = c['y'], c['tg']
        if key == 'primary': folds = [tg == t for t in c['cohort']]
        elif key == 'retained': folds = [tg == t for t in c['eligible']]
        elif key == 'lofo': folds = [te for _, te in folds_from_file(c, 'data/lofo_folds.json')]
        elif key == 'cross_e3': folds = [te for _, te in folds_e3(c)]
        else: raise KeyError(f'unknown cohort {key!r} for the average-precision baseline')
        ps = [float(y[te].mean()) for te in folds if te.sum()]
        _PREV[key] = round(float(np.mean(ps)), 4)
    return _PREV[key]

def prefiltered(d):
    """Print the single-class folds the engine dropped before its loop when the field
    is present, else record it as an absence with its reason (older artefacts)."""
    if 'folds_prefiltered' in d:
        fp = d['folds_prefiltered']
        w(f'folds_prefiltered n {d.get("n_folds_prefiltered", len(fp))} identities '
          + (','.join(fp) if fp else 'none'))
    else:
        w('folds_prefiltered absent: not recorded by this artefact, which pre-dates '
          'the field; rerun the arm to record it')

def emb_partial(holder, pre, rerun):
    """Render the composite targets the shared mean-pool averaged over fewer accessions
    than their identifier names (counted, not silent), else a reason when absent."""
    if 'n_targets_partial_pool' in holder:
        pp = holder.get('targets_partial_pool') or {}
        w(f'{pre}embedding_partial_pool n_targets {holder["n_targets_partial_pool"]} '
          + (','.join(f'{t}=missing:{"/".join(m)}' for t, m in sorted(pp.items())) or 'none'))
    else:
        w(f'{pre}embedding_partial_pool absent: not recorded by this artefact, which '
          f'pre-dates the field; {rerun} to record it')

def dropped(d):
    """Render the identities of folds the engine dropped, per seed (a drop is counted
    and reported); silent when the arm dropped no fold."""
    fd = d.get('folds_dropped')
    if fd:
        total = sum(len(v) for v in fd.values())
        w(f'folds_dropped n {total} ' + ' '.join(
            f'{s}:{",".join(ids)}' for s, ids in sorted(fd.items(), key=lambda kv: int(kv[0]))))

def reps(tag, d):
    """Render the few-shot repetition accounting: requested, dropped-per-seed, and the
    dropped-repetition identities per seed (a drop is counted and reported)."""
    if 'reps_requested' not in d:
        return
    w(f'{tag} reps_requested {d["reps_requested"]} n_reps_dropped '
      + ','.join(f'{s}={n}' for s, n in d["n_reps_dropped"].items()))
    rd = d.get('reps_dropped')
    if rd:
        w(f'{tag} reps_dropped ' + ' '.join(
            f'{s}:{",".join(f"{t}={cnt}" for t, cnt in m.items())}'
            for s, m in sorted(rd.items(), key=lambda kv: int(kv[0]))))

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
    # target_se is the uncertainty on the estimate; seed_sd is across-seed spread
    for k, lbl in (('macro_auroc', 'macro_auroc'), ('target_se', 'target_se'),
                   ('mean_ap', 'mean_ap'), ('per_target_sd', 'per_target_sd'),
                   ('seed_sd', 'across_seed_sd'), ('ap_seed_sd', 'ap_across_seed_sd')):
        if k in d and d[k] is not None: w(f'{lbl} {v(d[k])}')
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
    sk = c.get('skeleton_sharing')
    if sk:
        w(f'skeleton_sharing truncation {sk["truncation"]} cohort {sk["cohort"]} '
          f'n_shared_across_cohort_targets {sk["n_skeletons_shared_across_cohort_targets"]} '
          f'total_train_test_overlap {sk["total_train_test_overlap"]} '
          f'n_folds_with_overlap {sk["n_folds_with_overlap"]}')
    else:
        w('skeleton_sharing absent: not recorded by this corpus artefact, which pre-dates '
          'the field; rerun corpus.py to record it')
    w(f'n_targets_evaluable_loto {c["n_targets_evaluable_loto"]}')

def block_resource():
    head('1', 'the resource: entry and target counts, per-target measurement density '
         'and the eligibility thresholds, the E3 and target-family composition, the '
         'multi-publication replicate structure, the count of targets evaluable under '
         'held-out-target conditions, and the nearest-neighbour similarity distribution')
    ref = g(f'{R}/cell_1000.json')
    meta(ref, base=True)  # the cohort definition, declared once
    prefiltered(ref)  # single-class folds the engine dropped before its loop
    _corpus(); _similarity()


# core experiment 2: protocol ladder

def _protocols():
    for i, nm in enumerate(PROTOCOL_ARTEFACTS):
        d = g(f'{R}/{nm}')
        if d.get('absent'):
            w(f'{nm[:-5]} absent: {d["reason"]}'); continue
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
    # the primary cohort and the exclusions-off sensitivity cohort: retained-65 then deduplicated-61 leave-one-target-out
    for cn, stem in (('retained', 'retained_65'), ('primary', 'cell_1000')):
        a = g(f'{R}/{stem}.json'); am = a['_meta']
        w(f'cohort {cn} label {am.get("cohort")} n_folds {am.get("n_folds")} '
          f'constituent_excluded {am.get("constituent_excluded")} '
          f'smiles_dedup {am.get("smiles_dedup")} macro_auroc {v(a["macro_auroc"])}')

def _overlap():
    o = g(f'{R}/overlap.json')
    for k in ('novel', 'seen'):
        w(f'overlap {k} macro {v(o[k]["macro"])} across_seed_sd {v(o[k]["seed_sd"])} '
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

def _equivalence():
    # the interval-based equivalence verdict of a declared rule against a declared sesoi
    d = g(f'{R}/equivalence.json')
    w(f'equivalence sesoi {d["sesoi"]}')
    w(f'equivalence rule {d["rule"]}')
    w(f'equivalence cite {d["citation"]}')
    res = d.get('resolution')
    if res is None:
        w('equivalence resolution absent: this artefact predates the panel resolution '
          'summary; rerun experiments/script_08_contrasts.py to record it')
    elif res.get('absent'):
        w(f'equivalence resolution absent: {res["absent"]}')
    else:
        w(f'equivalence resolution n_comparisons {res["n_comparisons"]} '
          f'median_half_width {v(res["median_half_width"])} '
          f'median_n_targets {res["median_n_targets"]} '
          f'median_targets_needed {res["median_targets_needed"]} formula {res["formula"]}')
    pe = d.get('powered_equivalence')
    if pe is None:
        w('equivalence powered_equivalence absent: this artefact predates the powered '
          'equivalence sample size; rerun experiments/script_08_contrasts.py to record it')
    elif pe.get('absent'):
        w(f'equivalence powered_equivalence absent: {pe["absent"]}')
    else:
        w(f'equivalence powered_equivalence {pe["name"]} '
          f'median_targets_needed {pe["median_targets_needed"]} alpha {pe["alpha"]} '
          f'power {pe["power"]} formula {pe["formula"]} assumptions {pe["assumptions"]} '
          f'cite {pe["citation"]}')
    for r in d['comparisons']:
        if r.get('absent'):
            w(f'equivalence {r["comparison"]} absent: {r["absent"]}'); continue
        w(f'equivalence {r["comparison"]} delta {v(r["delta"])} '
          f'ci90 {r["ci90"][0]},{r["ci90"][1]} n_targets {r["n_targets"]} '
          f'verdict {r["verdict"]}')

def block_architecture_panel():
    head('3', 'the baseline panel: one arm per model class, the primary cohort and '
         'the disclosed exclusions-off sensitivity cohort')
    for nm in PANEL:
        for cn in ('primary', 'retained'):
            if cn == 'retained' and nm in GRAPH_HEADS:
                w(f'{nm} retained absent: the graph heads are computed on the '
                  f'primary cohort only'); continue
            stem = nm if cn == 'primary' else \
                ('retained_65' if nm == 'cell_1000' else f'{nm}__retained')
            d = g(f'{R}/{stem}.json'); m = d.get('_meta') or {}
            if d.get('absent'):
                w(f'{nm} cohort {cn} absent: {d["reason"]}'); continue
            label = m.get('model') or (d.get('spec') or {}).get('architecture') or nm
            parts = [f'{nm} cohort {m.get("cohort_name", cn)}', f'model {disp(label)}',
                     f'macro {v(d["macro_auroc"])}']
            for k, lbl in (('target_se', 'target_se'), ('mean_ap', 'ap'),
                           ('ap_seed_sd', 'ap_across_seed_sd'), ('seed_sd', 'across_seed_sd')):
                if d.get(k) is not None: parts.append(f'{lbl} {v(d[k])}')
            if d.get('mean_ap') is not None:
                parts.append(f'ap_baseline_prevalence {ap_baseline(cn)}')
            parts.append(f'folds {d.get("n_targets_paired")}')
            w(' '.join(parts))
            dropped(d)
            if m.get('model_params'):
                w('  ' + nm + ' ' + cn + ' model_params '
                  + ','.join(f'{a}={b}' for a, b in m['model_params'].items()))
            if nm == 'morgan_esm':  # composite targets the ESM pool averaged over a subset of their accessions
                emb_partial(d, f'  {nm} {cn} ', 'rerun the arm')
    _equivalence()
    w('search_half --hpo')  # the hyperparameter search is the second half of experiment three


# core experiment 4: contribution and labelled budget

def _factorial():
    import glob
    fs = sorted(glob.glob(f'{R}/cell_[01][01][01][01].json'))
    for p in fs:
        d = g(p); cid = d['arm'].split('_')[-1]
        w(f'cell_{cid} macro {v(d["macro_auroc"])} target_se {v(d["target_se"])} '
          f'ap {v(d["mean_ap"])} ap_baseline_prevalence {ap_baseline("primary")} '
          f'across_seed_sd {v(d["seed_sd"])}')
        dropped(d)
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
        w(f'ladder {name} {desc} macro {v(d["macro_auroc"])} '
          f'target_se {v(d["target_se"])} across_seed_sd {v(d["seed_sd"])}')
        dropped(d)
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
          f'target_se {v(d["target_se"])} mean_ap {v(d["mean_ap"])} '
          f'ap_baseline_prevalence {ap_baseline("primary")} '
          f'per_target_sd {v(d["per_target_sd"])} across_seed_sd {v(d["seed_sd"])} '
          f'reps {d["spec"].get("reps")}')
        dropped(d); reps(f'k {k}', d)
    fs = g(f'{R}/contrasts.json')['fewshot']
    for k in (1, 3, 5, 10):
        c = fs['vs_k0'][str(k)]
        w(f'k {k} delta_vs_k0 {v(c["delta_vs_k0"])} '
          f'wilcoxon_p_vs_k0 {pv(c["wilcoxon_p_vs_k0"])} '
          f'improved {c["improved"]} n_paired {c["n_paired"]}')
    for k in (1, 3, 5, 10):
        d, c = g(f'{R}/fewshot_k{k}_random.json'), fs['random'][str(k)]
        w(f'k {k} shots random macro {v(d["macro_auroc"])} '
          f'target_se {v(d["target_se"])} mean_ap {v(d["mean_ap"])} '
          f'ap_baseline_prevalence {ap_baseline("primary")} '
          f'across_seed_sd {v(d["seed_sd"])} '
          f'delta_vs_band {v(c["delta_vs_band"])} '
          f'wilcoxon_p_vs_band {pv(c["wilcoxon_p_vs_band"])} n_paired {c["n_paired"]} '
          f'delta_vs_k0 {v(c["delta_vs_k0"])} '
          f'wilcoxon_p_vs_k0 {pv(c["wilcoxon_p_vs_k0"])}')
        dropped(d); reps(f'k {k} random', d)

def _multiplicity():
    # the declared family of paired contrasts, unadjusted and FDR-adjusted
    d = g(f'{R}/multiplicity.json')
    w(f'multiplicity family_declared {d["family_declared"]} '
      f'family_corrected {d["family_size_corrected"]} procedure {d["procedure"]} '
      f'level {d["level"]}')
    w(f'multiplicity cite {d["citation"]}')
    for r in d['family']:
        if r['raw_p'] is None:
            w(f'multiplicity {r["comparison"]} {r["undefined"]}'); continue
        w(f'multiplicity {r["comparison"]} p {pv(r["raw_p"])} q {pv(r["q_value"])} '
          f'sig_unadjusted {r["significant_unadjusted"]} '
          f'sig_adjusted {r["significant_adjusted"]}')

def block_contribution_budget():
    head('4', 'contribution and labelled budget: factorial attribution over Morgan, '
         'warhead transfer, ADMET and shots, the budget curve over k, and the '
         'stratified-versus-random selection comparison')
    _factorial(); _ladder_steps(); _fewshot(); _multiplicity()


# core experiment 5: calibration and applicability domain

def _calibration():
    d = g(f'{R}/calibration.json')
    w('source ' + d['source'])
    w('seeds ' + ','.join(str(x) for x in d['seeds']))
    ps = d['per_seed']; s0 = list(ps)[0]
    w(f'n_pooled {ps[s0]["n"]}'); w(f'n_targets {ps[s0]["n_targets"]}')
    for k, a in d['aggregate'].items():
        w(f'{k} {v(a["mean"])} across_seed_sd {v(a["sample_sd"])}')
    for k in ('brier_raw', 'ece10_raw', 'ece10_temperature', 'ece10_platt'):
        w(f'{k}_per_seed ' + ','.join(f'{q}={v(ps[q][k])}' for q in ps))
    # reliability curves (raw and Platt-scaled): per-bin count summed over seeds, mean prediction and observed rate
    def reliability_curve(key):
        if key not in ps[s0]:
            w(f'{key} absent: not recorded by this artefact; rerun experiments/script_09_calibration.py to record it')
            return
        for i in range(len(ps[s0][key])):
            n_bin = sum(ps[s][key][i]['n'] for s in ps)
            mp = [ps[s][key][i]['mean_p'] for s in ps if ps[s][key][i]['n']]
            ob = [ps[s][key][i]['obs'] for s in ps if ps[s][key][i]['n']]
            if mp:
                w(f'{key} bin {i} n {n_bin} mean_p {v(float(np.mean(mp)))} '
                  f'obs {v(float(np.mean(ob)))}')
            else:
                w(f'{key} bin {i} n {n_bin} mean_p absent obs absent (empty bin, no points)')
    reliability_curve('reliability_raw')
    reliability_curve('reliability_platt')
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
        w(f'reference {h} macro {v(r["macro_auroc"])} target_se {v(r["target_se"])} '
          f'mean_ap {v(r["mean_ap"])} ap_baseline_prevalence {ap_baseline("primary")} '
          f'across_seed_sd {v(r["seed_sd"])}')
    for name in OAT:
        d = g(f'{R}/{name}.json')
        w(f'{name} macro {v(d["macro_auroc"])} target_se {v(d["target_se"])} '
          f'mean_ap {v(d["mean_ap"])} ap_baseline_prevalence {ap_baseline("primary")} '
          f'across_seed_sd {v(d["seed_sd"])}')
        w(f'{name}_spec ' + flat(d['spec']))

def _splits():
    for nm in ('lofo', 'cross_e3'):
        d = g(f'{R}/{nm}.json'); m = d.get('_meta') or {}
        n_folds = m.get("n_folds")
        if nm == 'cross_e3':
            # only three E3-ligase folds: a target-clustered interval is not resolvable, so descriptive only
            w(f'{nm} cohort {m.get("cohort")} n_folds {n_folds} '
              f'macro {v(d["macro_auroc"])} per_fold_sd {v(d["per_target_sd"])} '
              f'target_se {v(d["target_se"])} descriptive '
              f'mean_ap {v(d["mean_ap"])} ap_baseline_prevalence {ap_baseline(nm)} '
              f'across_seed_sd {v(d["seed_sd"])}')
            w(f'cross_e3 interval absent: a target-clustered interval is not computed over '
              f'{n_folds} folds; macro, target_se and per_fold_sd are descriptive only')
        else:
            w(f'{nm} cohort {m.get("cohort")} n_folds {n_folds} '
              f'macro {v(d["macro_auroc"])} target_se {v(d["target_se"])} '
              f'mean_ap {v(d["mean_ap"])} ap_baseline_prevalence {ap_baseline(nm)} '
              f'across_seed_sd {v(d["seed_sd"])} '
              f'per_fold_sd {v(d["per_target_sd"])}')
        w(f'{nm}_per_seed_macro '
          + ','.join(f'{a}={v(b)}' for a, b in d['per_seed_macro'].items()))
        dropped(d)

def _temporal():
    d = g(f'{R}/temporal.json'); meta(d)
    w(f'macro_auroc {v(d["macro_auroc"])}'); w(f'target_se {v(d["target_se"])}')
    w(f'per_target_sd {v(d["per_target_sd"])}'); w(f'across_seed_sd {v(d["seed_sd"])}')
    w(f'n_test_targets_total {d["n_test_targets_total"]}')
    w(f'n_test_targets_evaluable {d["n_test_targets_evaluable"]}')
    w(f'n_train_rows {d["n_train_rows"]}'); w(f'n_test_rows {d["n_test_rows"]}')
    # normal-approximation interval from the target-clustered se over the evaluable targets
    macro, se, nev = float(d["macro_auroc"]), float(d["target_se"]), d["n_test_targets_evaluable"]
    hw = 1.96 * se
    w(f'ci95 {v(macro - hw)},{v(macro + hw)} half_width {v(hw)} '
      f'(normal approx over {nev} evaluable test targets)')
    w('per_seed_macro ' + ','.join(f'{k}={v(x)}' for k, x in d['per_seed_macro'].items()))

def _nonkinase():
    d = g(f'{R}/nonkinase.json'); meta(d)
    # the non-kinase subsets are taken from the exclusions-off eligible cohort, not the primary cohort
    cohort = (d.get('_meta') or {}).get('cohort') or 'eligible_exclusions_off'
    w(f'nonkinase cohort {cohort}: exclusions-off eligible (constituent-included, '
      f'not SMILES-deduplicated), not the primary cohort')
    for k, c in d['conditions'].items():
        w(f'{k} cohort {cohort} n_targets {c["n_targets"]} morgan_auroc {v(c["morgan_auroc"])} '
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
    # target_se is absent here: the scaling artefact stores no per-target AUROCs
    w('target_se absent: per-target AUROCs are not stored in this artefact')
    emb_partial(d.get('_meta') or {}, '', 'rerun experiments/script_12_plm_scaling.py')
    for k, c in d.items():
        if k.startswith('_'): continue
        line = f'{k} macro_auroc {v(c["macro_auroc"])} across_seed_sd {v(c["seed_sd"])} ' \
               f'n_targets {c["n_targets"]}'
        if 'emb_dim' in c: line += f' emb_dim {c["emb_dim"]}'
        w(line)

def _cohort_cells():
    d = g(f'{R}/cohort_cells.json'); meta(d)
    for k, c in d.items():
        if k.startswith('_'): continue
        w(f'{k} macro {v(c["macro"])} target_se {v(c["target_se"])} '
          f'across_seed_sd {v(c["seed_sd"])} per_target_sd {v(c["per_target_sd"])} '
          f'n_targets {c["n_targets"]} median_train_rows {c["median_train_rows"]} '
          f'dedup {c["dedup"]} constituent_excluded {c["constituent_excluded"]}')

def _cross_publication():
    d = g(f'{R}/cross_publication.json'); meta(d)
    w('arms ' + ','.join(f'{k}={v(x)}' for k, x in d['arms'].items()))
    b = d['bound']
    w(f'bound_random_minus_crosspub {v(b["point"])} ci95 {b["ci95"][0]},{b["ci95"][1]}')
    c = d['crosspub_minus_loto']
    w(f'crosspub_minus_loto {v(c["point"])} ci95 {c["ci95"][0]},{c["ci95"][1]}')

def _cohort_sensitivity():
    # the cohort eligibility gates are a declared choice; this reports the reference value's stability under them
    d = g(f'{R}/cohort_sensitivity.json'); m = d['_meta']
    gfmt = lambda x: ','.join(f'{k}={x[k]}' for k in ('min_n', 'min_rate', 'max_rate'))
    w(f'cohort_sensitivity reference_arm {m["reference_arm"]} '
      f'seeds {",".join(str(s) for s in m["seeds"])} primary_unchanged {m["primary_unchanged"]}')
    dc = d['declared']
    w(f'cohort_sensitivity primary gates {gfmt(dc["gates"])} n_targets {dc["n_targets"]}; '
      f'the primary cohort definition is unchanged and remains the default everywhere')
    w(f'cohort_sensitivity non_paired {m["non_paired_note"]}')
    w(f'cohort_sensitivity declared gates {gfmt(dc["gates"])} n_targets {dc["n_targets"]} '
      f'macro {v(dc["macro_auroc"])} target_se {v(dc["target_se"])} difference 0.0 '
      f'source {dc["source"]}')
    for name, s in d['settings'].items():
        w(f'cohort_sensitivity {name} gates {gfmt(s["gates"])} n_targets {s["n_targets"]} '
          f'macro {v(s["macro_auroc"])} target_se {v(s["target_se"])} '
          f'per_target_sd {v(s["per_target_sd"])} across_seed_sd {v(s["seed_sd"])} '
          f'difference {v(s["difference_from_declared"])} elapsed_min {v(s["elapsed_min"])}')
    sp = d['spread']
    w(f'cohort_sensitivity spread macro_min {v(sp["macro_min"])} macro_max {v(sp["macro_max"])} '
      f'range {v(sp["range"])} resolution_median_half_width {v(sp["resolution_median_half_width"])} '
      f'stable_at_resolution {sp["stable_at_resolution"]}')
    w(f'cohort_sensitivity resolution spread {v(sp["range"])} across settings vs the suite '
      f'median interval half-width {v(sp["resolution_median_half_width"])}; reference '
      f'{"stable" if sp["stable_at_resolution"] else "not stable"} at this resolution')

def block_supplementary():
    head('S', 'supplementary group: one-at-a-time configuration '
         'sweep, leave-one-family-out, cross-E3, temporal-prospective, non-kinase '
         'subsets, protein-language-model scaling, '
         'deduplication sensitivity, within-target cross-publication cascade, '
         'cohort eligibility-gate sensitivity; the '
         'primary cohort except the non-kinase subsets, which use the exclusions-off '
         'eligible cohort')
    w('cohort_scope primary; the non-kinase subsets use the exclusions-off eligible cohort')
    _sweep(); _splits(); _temporal(); _nonkinase()
    _plm_scaling(); _cohort_cells(); _cross_publication(); _cohort_sensitivity()


# core experiment 3 (second half): hyperparameter search (rendered only under --hpo)

def _hpo_trials():
    d = g(f'{R}/hpo_trials.json'); meta(d)
    w(f'hpo_dir {d["_meta"]["hpo_dir"]}')
    w('studies_present ' + ','.join(os.path.basename(s) for s in d['_meta']['sources']))
    for ab in d['absent_studies']:
        w(f'study seed{ab["seed"]} absent: {ab["reason"]}')
    sd = d['search_description']; oc = sd['objective_cohort']
    w(f'search objective_cohort n_targets {oc["n_targets"]} n_folds {oc["n_folds"]} '
      f'n_folds_dropped {oc["n_folds_dropped"]} definition {oc["definition"]}')
    w(f'search seeds_per_trial {sd["seeds_per_trial"]["value"]} '
      f'source {sd["seeds_per_trial"]["source"]}')
    b = sd['budget']
    w(f'search budget n_trials {b["n_trials"]} n_random {b["n_random"]} '
      f'n_exploitation {b["n_exploitation"]}')
    w(f'search n_workers {sd["n_workers"]}')
    sm = sd['sampler']
    w(f'search sampler startup {sm["startup"]} exploitation {sm["exploitation"]} '
      f'n_startup_trials {sm["n_startup_trials"]}')
    pr = sd['pruner']
    w(f'search pruner {pr["name"]} n_warmup_steps {pr["n_warmup_steps"]} scope {pr["scope"]}')
    w(f'search screening_active {sd["screening_active"]} source {sd["source"]}')
    sc = d['search_cohort']
    w(f'search_cohort n_targets {sc["n_targets"]}')
    w('search_cohort targets ' + ','.join(sc['targets']))
    sr = d.get('screening')
    if sr:
        w(f'screening active {sr["active"]} n_targets {sr["n_targets"]} '
          f'full_cohort_n {sr["full_cohort_n"]} rule {sr["rule"]}')
        w(f'screening stage_scale {sr["stage_scale"]}')
    else:
        w('screening absent: this study predates the screening-stage manifest field; '
          'rerun the search to record it')
    for scope, c in d['state_counts'].items():
        w(f'trial_states {scope} ' + ','.join(f'{k}={x}' for k, x in c.items()))
    for p in d['trial_population']:
        if p.get('absent'):
            w(f'population {p["population"]} absent: {p["reason"]}')
        else:
            w(f'population {p["population"]} n {p["n"]} mean {v(p["mean"])} '
              f'sd {v(p["sd"])} max {v(p["max"])}')
    mo = d['max_over_trials']
    if mo.get('absent'):
        w(f'max_over_trials_inflation absent: {mo["reason"]}')
    else:
        w(f'max_over_trials_inflation population {mo["population"]} n {mo["n"]} '
          f'inflation_max_above_mean {v(mo["inflation_max_above_mean"])} '
          f'expected_max {v(mo["expected_max"])} reference {mo["reference"]}')
    w(f'completed_trials {d["n_completed"]} population {d["population_of_auroc_stats"]} '
      f'auroc_mean {v(d["auroc_mean"])} auroc_max {v(d["auroc_max"])} '
      f'auroc_std {v(d["auroc_std"])}')
    w(f'best_auroc {v(d["best_auroc"])} population {d["best_population"]}')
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
    for ab in d.get('absent_studies', []):
        w(f'study seed{ab["seed"]} absent: {ab["reason"]}')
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
    d = g(f'{R}/hpo_validate.json')
    if d.get('absent'):
        w(f'hpo_validate absent: {d["reason"]}'); return
    meta(d)
    w('studies ' + ','.join(d['studies']))
    for ab in d.get('absent_studies', []):
        w(f'study seed{ab["seed"]} absent: {ab["reason"]}')
    w(f'n_configs {d["n_configs"]} n_top {d.get("n_top")} ordering {d.get("ordering")}')
    w(f'stage {d.get("stage")}')
    w(f'n_targets_evaluated {d.get("n_targets_evaluated")} n_seeds {d.get("n_seeds")}')
    for c in d['configs']:
        w(f'rank {c["rank"]} hpo_seed {c["hpo_seed"]} trial {c["trial_number"]} '
          f'head {c["head_type"]} search_objective {v(c["search_objective"])} '
          f'macro_auroc {v(c["macro_auroc"])} search_minus_validated {v(c["search_minus_validated"])} '
          f'target_se {v(c["target_se"])} '
          f'mean_ap {v(c["mean_ap"])} ap_baseline_prevalence {ap_baseline("primary")} '
          f'across_seed_sd {v(c["seed_sd"])} '
          f'n_targets_evaluated {c.get("n_targets_evaluated")} n_seeds {c.get("n_seeds")} '
          f'n_targets {c["n_targets_paired"]}')
        w(f'rank {c["rank"]} params ' + ','.join(f'{k}={x}' for k, x in c['params'].items()))
        w(f'rank {c["rank"]} per_seed_macro '
          + ','.join(f'{k}={v(x)}' for k, x in c['per_seed_macro'].items()))
    o = d['selection_induced_optimism']
    w(f'selection_induced_optimism {o["name"]}')
    w(f'selection_induced_optimism mean_search_minus_validated '
      f'{v(o["mean_search_minus_validated"])} n_configs {o["n_configs"]} '
      f'empirical_counterpart_of {o["empirical_counterpart_of"]} reference {o["reference"]}')

def block_hpo():
    head('3', 'hyperparameter search and selection bias: the trial population, the '
         'variance attribution, and the multi-seed validation of the top configurations')
    # the two stages: the screening search is single-seed on a recorded subset and not on the suite reference scale; validation over 61 targets at the ten canonical seeds is
    w('stages screening: single-seed, recorded-subset search, not on the suite reference '
      'scale; validation: top configurations over the full 61-target cohort at the ten '
      'canonical seeds, the comparable reference-scale stage')
    _hpo_trials(); _hpo_fanova(); _hpo_validate()
    # a target-clustered equivalence verdict is a recorded absence with its reason
    w('equivalence_verdict absent: the search objective is single-seed, selection-biased '
      'and scored on 61 targets, so an interval-based equivalence test is not computed')


def _elapsed_min(d):
    """The elapsed time an artefact records for itself: a top-level scalar (the
    engine arms) or a _meta scalar (the script passes), else None."""
    if not isinstance(d, dict): return None
    for x in (d.get('elapsed_min'), (d.get('_meta') or {}).get('elapsed_min')):
        if isinstance(x, (int, float)): return float(x)
    return None

def block_provenance():
    # run hardware and aggregate wall time, read wherever each artefact records it
    import glob
    el, untimed, dev, unparsed = [], [], None, []
    for p in sorted(glob.glob(f'{R}/*.json')):
        try:
            d = json.load(open(p))
        except (ValueError, OSError):
            unparsed.append(os.path.basename(p)); continue  # named below, never summed away silently
        e = _elapsed_min(d)
        (el.append(e) if e is not None else untimed.append(os.path.basename(p)))
        if isinstance(d, dict) and (d.get('_meta') or {}).get('device'): dev = d['_meta']['device']
    w(); w('provenance')
    if el:
        w(f'aggregate_wall_time_min {round(sum(el), 1)} n_artefacts_timed {len(el)}')
    else:
        w('aggregate_wall_time_min absent: no artefact on disk records an elapsed time')
    if untimed:
        w(f'n_artefacts_untimed {len(untimed)}: ' + ', '.join(untimed)
          + ' (no elapsed time recorded: the derived-statistic passes and the graph-head '
            'arms do not time themselves, the prediction dumps are untimed, and '
            'cohort_sensitivity records elapsed per setting not an artefact aggregate)')
    if unparsed:
        w(f'unparsed_artefacts {len(unparsed)}: ' + ', '.join(unparsed)
          + ' (not parseable, excluded from the wall-time sum)')
    if dev:
        w(f'run_hardware graph_device {dev}; host/GPU identity otherwise absent: the core '
          f'artefacts record library versions and per-arm wall time but no host identifier')
    else:
        w('run_hardware absent: the core artefacts record library versions and per-arm '
          'wall time but no host/GPU identifier')
    for p in REGEN:  # a rebuildable fold file regenerated this run, verified against its recorded sha256
        w(f'regenerated {os.path.basename(p)}: rebuilt from the released corpus and '
          f'verified against its recorded croissant sha256')

# five contiguous core blocks; experiment three's search half renders under --hpo
DEFAULT_BLOCKS = [block_resource, block_protocol_ladder, block_architecture_panel,
                  block_contribution_budget, block_calibration_ad, block_supplementary,
                  block_provenance]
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

def verify_deposited():
    """Verify every deposited file recorded in data/croissant.json when the suite
    first reads data. A file that is absent stops the run by name, so a removed
    deposit is never used silently, unless it is a rebuildable fold file, which
    ensure_folds regenerates and names. A present file whose sha256 no longer
    matches its recorded value stops the run by name."""
    import hashlib
    recorded = {o['contentUrl']: o.get('sha256')
                for o in (json.load(open('data/croissant.json')).get('distribution') or [])}
    for path, want in recorded.items():
        if path in REBUILDABLE_FOLDS:
            continue  # regenerated and hash-checked by ensure_folds
        if not os.path.exists(path):
            raise SystemExit(f'{path} is absent: this deposited input cannot be rebuilt '
                             f'from the release and must be restored; the run stops rather '
                             f'than proceed without it')
        if want:
            got = hashlib.sha256(open(path, 'rb').read()).hexdigest()
            if got != want:
                raise SystemExit(f'{path}: sha256 {got} does not match the value '
                                 f'recorded in data/croissant.json ({want}); the '
                                 f'deposited file has changed')

def ensure_folds():
    """The LOTO, LOFO, cross-publication and temporal fold files the released corpus
    can rebuild are handled here: each is built fresh under a temporary directory. When
    the deposited copy is absent it is regenerated and named in the document
    (block_provenance); when present it is compared to the fresh rebuild and a stale copy
    fails by name. Either way the file is checked against its recorded croissant sha256,
    failing by name on a difference, so a regeneration cannot desynchronise the metadata.
    The cross-publication and temporal fold files are rebuilt from the released corpus and
    data/row_provenance.csv (doi, pub_year); data/loto_folds.json, the base eligibility
    input, has no builder and its absence and hash are enforced by verify_deposited, which
    stops by name."""
    import hashlib, tempfile, shutil
    import pandas as pd
    from pathlib import Path
    from experiments.script_01_build_folds import (build_primary_folds, build_lofo_folds,
                                         build_cross_lab_folds, build_temporal_folds,
                                         load_provenance, write_json)
    recorded = {o['contentUrl']: o.get('sha256')
                for o in (json.load(open('data/croissant.json')).get('distribution') or [])}
    pub = pd.read_csv('data/protac_bench.csv')
    prov = load_provenance(pub)
    fresh = {'data/loto_primary_folds.json': build_primary_folds(),
             'data/lofo_folds.json': build_lofo_folds(pub),
             'data/cross_lab_folds.json': build_cross_lab_folds(pub, prov),
             'data/temporal_prospective_folds.json': build_temporal_folds(pub, prov)}
    with tempfile.TemporaryDirectory() as td:
        for path, payload in fresh.items():
            tmp = os.path.join(td, os.path.basename(path))
            write_json(Path(tmp), payload)
            if not os.path.exists(path):
                print('generating', path, file=sys.stderr)
                shutil.copyfile(tmp, path)
                REGEN.append(path)  # named in the document by block_provenance
            else:
                have, want = json.load(open(path)), json.load(open(tmp))
                if have != want:
                    raise SystemExit(
                        f'{path} is stale: it differs from a fresh rebuild at key '
                        f'{_first_diff(have, want)!r}; regenerate with '
                        f'experiments/script_01_build_folds.py')
            digest = hashlib.sha256(open(path, 'rb').read()).hexdigest()
            if recorded.get(path) != digest:
                raise SystemExit(
                    f'{path}: sha256 {digest} does not match the value recorded in '
                    f'data/croissant.json ({recorded.get(path)}); recompute the '
                    f'croissant sha256 after regenerating the file')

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
        print('--- graph_heads: experiments/script_07_graph_heads.py (needs CUDA) ---',
              file=sys.stderr, flush=True)
        subprocess.run([sys.executable, 'experiments/script_07_graph_heads.py',
                        '--output', os.path.join(shard, 'gnn_baselines.json')],
                       check=True, env=_env())
        from experiments.script_07_graph_heads import merge
        merge(shard, outdir=R)
    finally:
        shutil.rmtree(shard, ignore_errors=True)


CELLS = ('1111', '1000', '1010', '1100', '1001', '1110', '1101', '1011',
         '0010', '0100', '0110', '0011', '0101', '0111')

# the primary cohort and the exclusions-off sensitivity cohort: (name, fold source, exclusion overrides, split label)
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
    ap.add_argument('--hpo-dir', default='data/hpo_rerun',
                    help='directory of studies the --hpo passes read (default: the '
                         'deposited studies, which the passes only read)')
    ap.add_argument('--all', action='store_true',
                    help='the default suite, then a fresh search into --storage-dir, '
                         'then the hpo document rendered from that search')
    ap.add_argument('--hpo-search', action='store_true',
                    help='run a fresh hyperparameter search, writing studies under '
                         'the --storage-dir, never over the deposited studies')
    from experiments.script_15_hpo_search import add_search_args, run_search
    add_search_args(ap)
    a = ap.parse_args()
    check_python()  # the suite pins the interpreter and fails by name on a mismatch
    if (a.all or a.hpo_search) and os.path.abspath(a.storage_dir) == os.path.abspath(a.hpo_dir):
        raise SystemExit(
            f'a fresh search would write into {a.storage_dir}, the directory the --hpo '
            f'passes read; pass --storage-dir to keep the deposited studies intact')
    if a.hpo_search:
        run_search(a)
        sys.exit(0)
    blocks, stem = (HPO_BLOCKS, 'reproduce_hpo') if a.hpo else (DEFAULT_BLOCKS, 'reproduce')
    from src.seeds import CANONICAL, parse
    seeds = parse(a.seeds) if a.seeds else list(CANONICAL)
    # the hpo document renders study-seeded artefacts, so the run-seed check applies only to the default document
    PROV['expect_seeds'] = None if a.hpo else seeds
    if not a.print_only:
        os.makedirs(R, exist_ok=True)  # artefact dir must exist before any arm writes
        if a.hpo:
            os.environ['PB_HPO_DIR'] = a.hpo_dir  # the study directory the passes read
            run_pass(f'{R}/hpo_trials.json', ['experiments/script_16_hpo_trials.py'],
                     'hpo_trials', a.resume)
            run_pass(f'{R}/hpo_fanova.json', ['experiments/script_17_hpo_fanova.py'],
                     'hpo_fanova', a.resume)
            run_pass(f'{R}/hpo_validate.json', ['experiments/script_18_hpo_validate.py'],
                     'hpo_validate', a.resume)
        else:
            verify_deposited()
            ensure_folds()
            run_core(seeds, a.resume, only=a.only)
            cuda_ok = cuda_available()  # a CPU-only host records the graph blocks as absent and continues
            if cuda_ok:
                run_graph_heads(a.resume)
            else:
                for o in (f'{R}/gin.json', f'{R}/bond_mpnn.json'):
                    if not (a.resume and os.path.exists(o)):
                        _write_absent(o, GRAPH_ABSENCE_REASON)
                print('graph heads recorded absent: no CUDA device', file=sys.stderr)
            run_pass(f'{R}/cohort_cells.json', ['experiments/script_13_cohort_cells.py'],
                     'cohort_cells', a.resume)
            run_pass(f'{R}/calibration.json', ['experiments/script_09_calibration.py'],
                     'calibration', a.resume)
            for h, out in (('rf', f'{R}/protocols.json'), ('xgb', f'{R}/protocols_xgb.json'),
                           ('gin', f'{R}/protocols_gin.json'),
                           ('bond_mpnn', f'{R}/protocols_bond_mpnn.json')):
                if h in ('gin', 'bond_mpnn') and not cuda_ok:
                    if not (a.resume and os.path.exists(out)):
                        _write_absent(out, GRAPH_ABSENCE_REASON)
                    continue
                run_pass(out, ['experiments/script_05_protocols.py', h], f'protocols:{h}', a.resume)
            run_pass(f'{R}/corpus.json', ['experiments/script_03_corpus.py'], 'corpus', a.resume)
            run_pass([f'{R}/similarity.json', f'{R}/similarity_sweep.json'],
                     ['experiments/script_04_similarity.py'], 'similarity', a.resume)
            run_pass(f'{R}/overlap.json', ['experiments/script_06_overlap.py'], 'overlap', a.resume)
            run_pass(f'{R}/temporal.json', ['experiments/script_10_temporal.py'],
                     'temporal', a.resume)
            run_pass(f'{R}/nonkinase.json', ['experiments/script_11_nonkinase.py'],
                     'nonkinase', a.resume)
            # contrasts also writes multiplicity.json and equivalence.json; it reads nonkinase.json and the panel arms
            run_pass([f'{R}/contrasts.json', f'{R}/multiplicity.json',
                      f'{R}/equivalence.json'], ['experiments/script_08_contrasts.py'],
                     'contrasts', a.resume)
            run_pass(f'{R}/cross_publication.json', ['experiments/script_14_cross_publication.py'],
                     'cross_publication', a.resume)
            run_pass(f'{R}/plm_scaling.json', ['experiments/script_12_plm_scaling.py'],
                     'plm_scaling', a.resume)
            # the eligibility-gate sensitivity pass, dispatched in its render position (block S, last)
            run_pass(f'{R}/cohort_sensitivity.json', ['experiments/script_19_cohortsens.py'],
                     'cohort_sensitivity', a.resume)
    build(blocks, stem)
    if not a.print_only:
        from experiments.script_20_figures import main as render
        render()
    if a.verify_against: verify_against(a.verify_against)
    if a.all and not a.print_only:  # the search and the hpo document, after the default suite has rendered
        run_search(a)
        os.environ['PB_HPO_DIR'] = a.storage_dir
        run_pass(f'{R}/hpo_trials.json', ['experiments/script_16_hpo_trials.py'],
                 'hpo_trials', a.resume)
        run_pass(f'{R}/hpo_fanova.json', ['experiments/script_17_hpo_fanova.py'],
                 'hpo_fanova', a.resume)
        run_pass(f'{R}/hpo_validate.json', ['experiments/script_18_hpo_validate.py'],
                 'hpo_validate', a.resume)
        build(HPO_BLOCKS, 'reproduce_hpo')
