#!/usr/bin/env python
"""Corpus composition of the benchmark, reported as the resource it is.

Entry and target counts, the per-target measurement density and the eligibility
thresholds that define each cohort, the E3 and target-family composition, the
multi-publication replicate structure and the count of targets evaluable under
held-out-target conditions, the (compound, target) pairs whose rows carry
contradictory labels with the primary folds they fall in, and the descriptive
statistics of the registered
ADMET-AI predicted-property block with its units, its excluded endpoint and its
domain indicators. Every quantity is read from the corpus, the registered block
and the released fold files; nothing is recomputed that they already supply, and a
quantity whose input the release lacks is recorded absent with the reason.
Written to results/corpus.json.
"""
import json, sys
from collections import defaultdict
import numpy as np
sys.path.insert(0, '.')
from rdkit import Chem
from rdkit.Chem import Descriptors
from src.cohort import load, masks
from src.data_utils import load_admet_ai, admet_ai_columns
from src.families import FAMILY_MAP
from src.engine import versions
from experiments.script_22_admet_ai import ADMET_AI_VERSION, EXCLUDED, RETAINED

CROSS_LAB = 'data/cross_lab_folds.json'
ADMET_AI_FILE = 'data/admet_ai_2_0_1_predicted_properties.csv'
ENDPOINTS_FILE = 'data/row_endpoints.csv'
PROVENANCE_FILE = 'data/row_provenance.csv'
# the (compound, target) pairs whose rows disagree on the label, and the primary
# folds whose held-out set holds at least one of them. Declared as literals and
# asserted in reproduce.preflight(), so a corpus, cohort or gate change fails by
# name instead of silently moving the error floor of the affected folds.
N_LABEL_CONFLICTS = 25
N_LABEL_CONFLICT_FOLDS = 8
# the molecular-weight bound above which a molecule is outside the drug-like
# range the predictors' training sets are drawn from (Lipinski's 500 Da)
DRUGLIKE_MW = 500.0


def admet_ai_block(mw):
    """Descriptive statistics of the registered ADMET-AI block, with the units,
    the version, the excluded seventh endpoint and the indicators of how far
    these molecules sit outside the predictors' domain.

    Every value is computed from the registered block and from the corpus
    molecules; nothing is modelled and nothing is read from the superseded
    105-column prediction table, which is not part of the release."""
    A = load_admet_ai(ADMET_AI_FILE)
    columns = admet_ai_columns()
    endpoints = {}
    for j, col in enumerate(columns):
        v = A[:, j].astype(np.float64)
        q25, median, q75 = (float(x) for x in np.percentile(v, [25, 50, 75]))
        lo, hi = int(v.argmin()), int(v.argmax())
        _, task, unit, _, _ = RETAINED[col]
        endpoints[col] = dict(
            task=task, unit=unit, n=int(len(v)), min=float(v.min()), q25=q25,
            median=median, q75=q75, max=float(v.max()), iqr=q75 - q25,
            min_pb_index=lo, min_molecular_weight=float(mw[lo]),
            max_pb_index=hi, max_molecular_weight=float(mw[hi]))
    # the six endpoints are not independent predictions: the largest absolute
    # off-diagonal Pearson correlation is reported with the pair it belongs to
    corr = np.corrcoef(A.astype(np.float64), rowvar=False)
    pairs = {f'{a}|{b}': float(corr[i, k])
             for i, a in enumerate(columns) for k, b in enumerate(columns) if i < k}
    worst = max(pairs, key=lambda k: abs(pairs[k]))
    q = np.percentile(mw, [25, 50, 75])
    domain = dict(
        molecular_weight=dict(
            unit='g/mol, rdkit Descriptors.MolWt over the corpus canonical smiles',
            n=int(len(mw)), min=float(mw.min()), q25=float(q[0]),
            median=float(q[1]), q75=float(q[2]), max=float(mw.max()),
            threshold=DRUGLIKE_MW,
            n_above_threshold=int((mw > DRUGLIKE_MW).sum()),
            fraction_above_threshold=float((mw > DRUGLIKE_MW).mean()),
            max_pb_index=int(mw.argmax())),
        pairwise_pearson=pairs,
        max_abs_pairwise_pearson=dict(pair=worst, r=pairs[worst]),
        interpretation_note='the per-endpoint quartiles, the per-endpoint extreme '
                            'rows with their molecular weights and the molecular-'
                            'weight distribution are the domain indicators this '
                            'release supports. No training-set comparison, '
                            'applicability-domain model or uncertainty estimate is '
                            'computed here, and none is implied')
    return dict(
        file=ADMET_AI_FILE, version=ADMET_AI_VERSION,
        n_rows=int(A.shape[0]), n_endpoints=int(A.shape[1]),
        endpoints_considered=len(RETAINED) + len(EXCLUDED),
        endpoints=endpoints,
        excluded_endpoints={
            name: dict(
                reason=reason,
                source='the counts in this reason were measured outside the run '
                       'from the 105-column ADMET-AI prediction table, which is '
                       'not part of the release; the excluded endpoint is not a '
                       'column of the registered block and nothing here '
                       'recomputes it')
            for name, reason in EXCLUDED.items()},
        domain=domain)


def conflicting_pairs(c):
    """The (canonical SMILES, target) pairs whose rows carry both labels, as
    {(smiles, target): [pb_index, ...]}, in corpus order."""
    rows = {}
    for i, key in enumerate(zip(c['smi'], c['tg'])):
        rows.setdefault(key, []).append(i)
    return {k: v for k, v in rows.items()
            if len({int(c['y'][i]) for i in v}) > 1}


def label_conflicts(c):
    """The contradictory-label record: every (compound, target) pair whose rows
    disagree on the label, with those rows' retained endpoint strings and DOIs,
    and the primary folds whose held-out set contains them.

    Nothing is dropped, imputed, relabelled or resolved here or anywhere else in
    the suite: the pairs are recorded with the options for resolving them and
    their costs, because excluding a row changes every fit and is not this
    script's decision."""
    import pandas as pd
    ep = pd.read_csv(ENDPOINTS_FILE).set_index('pb_index')
    doi = pd.read_csv(PROVENANCE_FILE).set_index('pb_index').doi
    conflicts = conflicting_pairs(c)
    fold_of = {}
    for t in c['cohort']:
        for i in np.flatnonzero(c['tg'] == t):
            fold_of[int(i)] = t
    pairs, affected = [], defaultdict(lambda: dict(n_pairs=0, n_test_rows_affected=0))
    for (smi, target), idx in conflicts.items():
        records = []
        for i in idx:
            e = (dict(dc50_nm_raw=None, dmax_pct_raw=None) if i not in ep.index
                 else {k: None if pd.isna(v) else str(v)
                       for k, v in ep.loc[i, ['dc50_nm_raw', 'dmax_pct_raw']].items()})
            records.append(dict(pb_index=int(i), label=int(c['y'][i]),
                                doi=str(doi.loc[i]), **e))
        endpoints = {(r['dc50_nm_raw'], r['dmax_pct_raw']) for r in records}
        retained = endpoints != {(None, None)}
        folds = sorted({fold_of[int(i)] for i in idx if int(i) in fold_of})
        pairs.append(dict(
            target_uniprot=target, smiles=smi, n_rows=len(idx),
            labels=sorted({int(c['y'][i]) for i in idx}), rows=records,
            # identity is stated only where an endpoint string is retained; a pair
            # whose rows carry none is recorded as an absence, not as agreement
            endpoints_identical=(len(endpoints) == 1) if retained else None,
            endpoints_retained=retained,
            primary_folds=folds))
        for t in folds:
            affected[t]['n_pairs'] += 1
            affected[t]['n_test_rows_affected'] += sum(
                1 for i in idx if fold_of.get(int(i)) == t)
    for t, d in affected.items():
        d['n_test_rows'] = int((c['tg'] == t).sum())
    inside = [p for p in pairs if p['primary_folds']]
    if len(pairs) != N_LABEL_CONFLICTS or len(affected) != N_LABEL_CONFLICT_FOLDS:
        raise ValueError(
            f'{len(pairs)} contradictory-label pairs over {len(affected)} primary '
            f'folds, not the declared {N_LABEL_CONFLICTS} over '
            f'{N_LABEL_CONFLICT_FOLDS}: the corpus or the cohort changed, so the '
            f'error floor of the affected folds changed with it. Re-measure and '
            f'update N_LABEL_CONFLICTS and N_LABEL_CONFLICT_FOLDS.')
    return dict(
        definition='rows sharing a canonical SMILES and a target_uniprot but '
                   'carrying different binary labels',
        n_pairs=len(pairs), n_rows=int(sum(p['n_rows'] for p in pairs)),
        n_pairs_with_retained_endpoints=sum(p['endpoints_retained'] for p in pairs),
        n_pairs_with_identical_retained_endpoints=sum(
            p['endpoints_identical'] is True for p in pairs),
        n_pairs_in_a_primary_fold=len(inside),
        n_affected_primary_folds=len(affected),
        n_primary_folds=len(c['cohort']),
        affected_folds={t: dict(affected[t]) for t in sorted(affected)},
        pairs=pairs,
        resolution='none: no row is dropped, imputed, relabelled or deduplicated '
                   'against its partner anywhere in this suite. The training-row '
                   'SMILES deduplication is relative to the held-out set, so it '
                   'never separates two rows of such a pair inside their own '
                   'fold, and both rows are scored: whichever label a model '
                   'predicts, one of the two is wrong, so each affected fold '
                   'carries an error floor that is not measurement variance',
        options=[
            dict(option='retain, as run',
                 effect=f'every reported number stands; the {len(affected)} '
                        f'affected folds carry '
                        'the error floor above, and a variance decomposition that '
                        'reads label disagreement as replicate noise books '
                        'curation inconsistency as measurement physics',
                 cost='none'),
            dict(option='drop both rows of every conflicting pair',
                 effect='the corpus loses the rows listed under pairs, so every '
                        'training set, every scored set and every fitted model '
                        'changes',
                 cost='the corpus digest changes, which invalidates the frozen '
                      'HPO studies through study_context and costs the full '
                      'search again, plus a complete re-run of the suite'),
            dict(option='drop the conflicting rows from the scored sets only',
                 effect=f'training sets are unchanged, but every per-target AUROC '
                        f'on the {len(affected)} affected folds is computed over '
                        'different rows, '
                        'so every reported value moves',
                 cost='a complete re-run of the suite; the frozen studies survive '
                      'only if the corpus file itself is unchanged, so the '
                      'exclusion would have to be a declared evaluation rule '
                      'rather than a corpus edit'),
            dict(option='collapse each pair to one row under a declared tie-break',
                 effect='a labelling decision this release cannot warrant: the '
                        'retained endpoint strings are identical on all '
                        f'{sum(p["endpoints_identical"] is True for p in pairs)} '
                        f'of the {len(pairs)} pairs that carry any, and the other '
                        f'{sum(not p["endpoints_retained"] for p in pairs)} carry '
                        'none, so no endpoint distinguishes the two rows of any '
                        'pair and any rule is arbitrary',
                 cost='as above, plus a curation claim the deposit cannot '
                      'support')],
        decision='open: the choice changes every fit and is the maintainer\'s, '
                 'not this script\'s',
        sources=[ENDPOINTS_FILE, PROVENANCE_FILE])


def main():
    out = 'results/corpus.json'
    c = load()
    df = c['df']
    counts = df.target_uniprot.astype(str).value_counts()
    q = np.percentile(counts.values, [25, 50, 75])
    # the primary and retained cohorts and the base LOTO eligibility, from the released fold files
    cohorts = dict(
        loto_eligible=dict(n_targets=len(c['eligible']), source='data/loto_folds.json'),
        primary=dict(n_targets=len(c['cohort']), source='data/loto_primary_folds.json'),
        retained=dict(n_targets=len(c['eligible']), source='data/loto_folds.json'))
    # target-family composition over the evaluable (LOTO-eligible) targets
    fam, unassigned = {}, 0
    for t in c['eligible']:
        f = FAMILY_MAP.get(t)
        if f is None:
            unassigned += 1; continue  # no family assignment, not inferred
        fam[f] = fam.get(f, 0) + 1
    # multi-publication replicate structure, from the released cross-lab fold file
    cl = {k: v for k, v in json.load(open(CROSS_LAB)).items()
          if not k.startswith("_")}
    papers = {k: len(v["papers"]) for k, v in cl.items()}
    multi = dict(
        n_targets=len(cl), n_folds=sum(papers.values()),
        n_targets_multi_paper=sum(n >= 2 for n in papers.values()),
        source=CROSS_LAB)
    # molecule skeleton sharing by truncated InChIKey over the primary cohort: the
    # count shared across targets and the per-fold train-test overlap quantify the cold split
    tg = c['tg']; cohort_set = set(c['cohort'])
    sk = [None] * len(df)
    mw = np.empty(len(df))
    for i, s in enumerate(c['smi']):
        m = Chem.MolFromSmiles(str(s))
        if m is None:
            raise ValueError(f"Invalid molecule at row {i}")
        k = Chem.MolToInchiKey(m)
        if not k:
            raise ValueError(f"Missing InChIKey at row {i}")
        sk[i] = k[:14]
        mw[i] = Descriptors.MolWt(m)  # the ADMET-AI domain indicator below
    by_skel = defaultdict(set)
    for i, k in enumerate(sk):
        if k is not None and tg[i] in cohort_set:
            by_skel[k].add(tg[i])
    overlap = {}
    for t in c['cohort']:
        trm, tem = masks(t, c)
        tr_sk = {sk[i] for i in np.flatnonzero(trm) if sk[i] is not None}
        te_sk = {sk[i] for i in np.flatnonzero(tem) if sk[i] is not None}
        overlap[t] = int(len(te_sk & tr_sk))
    skeleton_sharing = dict(
        truncation='InChIKey first block (14 chars)', cohort='primary',
        n_skeletons_shared_across_cohort_targets=int(sum(1 for ts in by_skel.values() if len(ts) >= 2)),
        total_train_test_overlap=int(sum(overlap.values())),
        n_folds_with_overlap=int(sum(1 for v in overlap.values() if v)),
        per_fold_train_test_overlap=overlap)
    res = dict(n_rows=int(len(df)),
               n_unique_targets=int(df.target_uniprot.nunique()),
               n_unique_smiles=int(df.smiles.nunique()),
               activity_rate=round(float(df.label.mean()), 4),
               per_target_density=dict(n_targets=int(len(counts)), min=int(counts.min()),
                                       q25=int(q[0]), median=int(q[1]), q75=int(q[2]),
                                       max=int(counts.max())),
               cohorts=cohorts,
               e3_type={k: int(x) for k, x in df.e3_type.value_counts().items()},
               target_family=dict(n_families=len(fam), n_unassigned=unassigned,
                                  composition={k: fam[k] for k in sorted(fam)}),
               multi_publication=multi,
               skeleton_sharing=skeleton_sharing,
               label_conflicts=label_conflicts(c),
               admet_ai=admet_ai_block(mw),
               n_targets_evaluable_loto=len(c['eligible']),
               _meta=dict(**versions()))
    json.dump(res, open(out, 'w'), indent=1)
    print('wrote', out, file=sys.stderr)


if __name__ == '__main__':
    main()
