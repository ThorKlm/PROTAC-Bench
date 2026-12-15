#!/usr/bin/env python
"""Corpus composition of the benchmark, reported as the resource it is.

Entry and target counts, the per-target measurement density and the eligibility
thresholds that define each cohort, the E3 and target-family composition, the
multi-publication replicate structure and the count of targets evaluable under
held-out-target conditions. Every quantity is read from the corpus and the
released fold files; nothing is recomputed that they already supply, and a
quantity whose input the release lacks is recorded absent with the reason.
Written to results/corpus.json.
"""
import json, os, sys
from collections import defaultdict
import numpy as np, pandas as pd
sys.path.insert(0, '.')
from rdkit import Chem
from src.cohort import load, masks
from src.families import FAMILY_MAP
from src.engine import versions

CROSS_LAB = 'data/cross_lab_folds.json'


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
    if os.path.exists(CROSS_LAB):
        cl = {k: v for k, v in json.load(open(CROSS_LAB)).items() if not k.startswith('_')}
        papers = {k: len(v['papers']) for k, v in cl.items()}
        multi = dict(n_targets=len(cl), n_folds=int(sum(papers.values())),
                     n_targets_multi_paper=int(sum(1 for n in papers.values() if n >= 2)),
                     source=CROSS_LAB)
    else:
        multi = dict(absent=True, reason=f'{CROSS_LAB} is not in the release')
    # molecule skeleton sharing by truncated InChIKey over the primary cohort: the
    # count shared across targets and the per-fold train-test overlap quantify the cold split
    tg = c['tg']; cohort_set = set(c['cohort'])
    sk = [None] * len(df)
    for i, s in enumerate(c['smi']):
        m = Chem.MolFromSmiles(str(s))
        if m is not None:
            sk[i] = Chem.MolToInchiKey(m)[:14]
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
               n_targets_evaluable_loto=len(c['eligible']),
               _meta=dict(**versions()))
    json.dump(res, open(out, 'w'), indent=1)
    print('wrote', out, file=sys.stderr)


if __name__ == '__main__':
    main()
