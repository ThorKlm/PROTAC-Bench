#!/usr/bin/env python
"""Random, publication-disjoint and target-disjoint comparisons."""
import json, os, sys, time, zlib
import numpy as np, pandas as pd
sys.path.insert(0, '.')
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import roc_auc_score
from src.cohort import load
from src.seeds import CANONICAL
from src.data_utils import compute_morgan
from src.engine import versions, RF as BASE_RF, NJOBS

ARMS = ('random', 'cross_publication', 'loto')
# the two arms of the headline contrast. The paired cohort is defined by these
# alone, so an unconstructible random comparison is recorded as a withheld fold
# of the random arm and never removes a fold from the contrast's cohort.
HEADLINE_ARMS = ('cross_publication', 'loto')
# the rows each arm scores. A difference between two arms is computed only where
# both score the same rows, the comparability rule of arm_contrasts in
# experiments/script_08_contrasts.py applied to the evaluation set.
EVALUATION_ROWS = dict(
    random="a class-matched sample of the held target's own rows, drawn per fold",
    cross_publication="the held publication's rows",
    loto="the held publication's rows")
RF = dict(BASE_RF, n_jobs=NJOBS)
FOLD_FILE = 'data/cross_lab_folds.json'
OUT = 'results/cross_publication.json'
N_BOOTSTRAP = 5000
# the bootstrap resamples the target clusters; its RNG is seeded from the one
# seed declaration in src/seeds.py, as script_08's EQ_SEED is
BOOTSTRAP_SEED = CANONICAL[0]


def auc(X, y, tr, te, seed):
    if len(np.unique(y[te])) < 2 or len(np.unique(y[tr])) < 2:
        return None
    clf = RandomForestClassifier(random_state=seed, **RF).fit(X[tr], y[tr])
    return float(roc_auc_score(y[te], clf.predict_proba(X[te])[:, 1]))


def publication_mask(doi, held):
    parts = set(x.strip() for x in held.split(";"))
    return np.array([
        parts.isdisjoint(x.strip() for x in d.split(";"))
        for d in doi
    ], dtype=bool)


def run_seed(X, y, tg, smi, doi, folds, seed):
    allidx = np.arange(len(y))
    out = {}
    for tgt, spec in folds.items():
        if tgt == '_meta':
            continue
        tmask = tg == spec['target_uniprot']
        trows = allidx[tmask]
        for pap in spec['papers']:
            key = f"{tgt}|{pap['doi']}"
            te = np.asarray(pap['test_indices'])
            # RNG keyed on seed and fold so the random comparison sample is
            # deterministic per fold
            rng = np.random.RandomState(
                (seed * 1000003 + zlib.crc32(key.encode())) % (2 ** 31 - 1))
            def exclude_compounds(idx, held):
                return idx[~np.isin(smi[idx], smi[held])]

            if not np.all(doi[te] == pap["doi"]):
                raise ValueError(f"Publication mismatch: {key}")
            cross_train = allidx[publication_mask(doi, pap["doi"])]
            held_targets = set(tgt.split("/"))
            loto_train = allidx[
                [not held_targets.intersection(u.split("/")) for u in tg]]
            rec = {
                "cross_publication": auc(
                    X, y, exclude_compounds(cross_train, te), te, seed),
                "loto": auc(
                    X, y, exclude_compounds(loto_train, te), te, seed)
            }
            pos, neg = trows[y[trows] == 1], trows[y[trows] == 0]
            npos = int((y[te] == 1).sum()); nneg = int(len(te) - npos)
            rec['random'] = None
            if npos < 1 or nneg < 1 or npos + nneg >= len(trows):
                # no class-matched sample of the target's own rows exists; the
                # fold is recorded as withheld for this arm with the counts that
                # made it so, and stays in the headline cohort
                rec['random_withheld'] = (
                    f'no class-matched sample of the {len(trows)} rows of '
                    f'{spec["target_uniprot"]} exists for a held publication of '
                    f'{npos} active and {nneg} inactive rows')
            elif len(pos) < npos or len(neg) < nneg:
                rec['random_withheld'] = (
                    f'{spec["target_uniprot"]} carries {len(pos)} active and '
                    f'{len(neg)} inactive rows, too few to match the held '
                    f'publication\'s {npos} and {nneg} without replacement')
            else:
                ter = np.concatenate([rng.choice(pos, npos, replace=False),
                                      rng.choice(neg, nneg, replace=False)])
                rec['random'] = auc(
                    X, y, exclude_compounds(np.setdiff1d(allidx, ter), ter),
                    ter, seed)
                if rec['random'] is None:
                    rec['random_withheld'] = (
                        'the class-matched sample or its training complement '
                        'carries one class, so no AUROC is defined on it')
            out[key] = rec
    return out


def main():
    if not os.path.exists(FOLD_FILE):
        raise FileNotFoundError(
            f'{FOLD_FILE} is absent. Rebuild it with '
            f'`python experiments/script_01_build_folds.py cross_lab` (needs '
            f'data/row_provenance.csv), or restore the released fold file.')
    df = pd.read_csv('data/protac_bench.csv')
    y = df.label.values
    tg = df.target_uniprot.astype(str).values
    X = compute_morgan(df.smiles.tolist())
    folds = json.load(open(FOLD_FILE))
    outside = sorted(set(folds) - {'_meta'} - set(load()['cohort']))
    if outside:
        raise ValueError(f'{FOLD_FILE} holds targets outside the primary '
                         f'cohort: {outside}')
    t0 = time.time()
    prov = pd.read_csv("data/row_provenance.csv")
    if len(prov) != len(df) or prov.doi.isna().any():
        raise ValueError("Incomplete publication provenance")
    doi = prov.doi.to_numpy()
    per_seed = {
        s: run_seed(X, y, tg, df.smiles.to_numpy(), doi, folds, s)
        for s in CANONICAL
    }

    common = None
    dropped = {}        # folds where a headline arm was single-class, per seed
    withheld = {}       # folds where the random comparison does not exist
    for s, f in per_seed.items():
        ok = set()
        for k, v in f.items():
            absent = [a for a in ARMS if a not in v]
            if absent:
                raise KeyError(
                    f'seed {s} fold {k} records no {absent} arm: every arm of '
                    f'{ARMS} is written for every fold, so a missing key is a '
                    f'broken run and not an unavailable comparison')
            if all(isinstance(v[a], float) for a in HEADLINE_ARMS):
                ok.add(k)
            if not isinstance(v['random'], float):
                withheld.setdefault(str(s), {})[k] = v['random_withheld']
        dropped[str(s)] = sorted(set(f) - ok)
        common = ok if common is None else (common & ok)
    common = sorted(common)
    clusters = {}
    for k in common:
        clusters.setdefault(k.split('|')[0], []).append(k)
    targets = sorted(clusters)
    # the random arm's own cohort: the headline targets every one of whose folds
    # carries a random value at every seed. A target the random comparison could
    # not be constructed on is named here, not dropped from targets.
    random_targets = [
        t for t in targets
        if all(isinstance(per_seed[s][k]['random'], float)
               for s in per_seed for k in clusters[t])]

    cube = {s: {t: {a: float(np.mean([per_seed[s][k][a] for k in ks]))
                    for a in (ARMS if t in random_targets else HEADLINE_ARMS)}
                for t, ks in clusters.items()}
            for s in per_seed}

    def macro(tgs, arms=HEADLINE_ARMS):
        return {a: float(np.mean([np.mean([cube[s][t][a] for t in tgs])
                                  for s in cube])) for a in arms}

    if len(targets) < 2:
        raise ValueError("Fewer than two paired publication targets")
    point = macro(targets)
    if random_targets:
        point['random'] = macro(random_targets, ('random',))['random']
    rng = np.random.RandomState(BOOTSTRAP_SEED)
    con = []
    for _ in range(N_BOOTSTRAP):
        samp = list(rng.choice(targets, len(targets), replace=True))
        m = macro(samp)
        con.append(m['cross_publication'] - m['loto'])

    res = dict(
        arms={a: round(point[a], 4) for a in ARMS if a in point},
        # the cohort each arm's point estimate is taken over: the headline arms
        # over every paired target, the random comparison over the subset of
        # them it could be constructed on, named rather than averaged away
        arm_cohorts=dict(
            cross_publication=len(targets), loto=len(targets),
            random=len(random_targets)),
        random_targets=random_targets,
        random_targets_withheld=sorted(set(targets) - set(random_targets)),
        n_folds_random_withheld={s: len(v) for s, v in withheld.items()},
        folds_random_withheld=withheld,
        random_withheld=None if random_targets else dict(
            reason='no paired target carries a class-matched random comparison '
                   'at every seed, so the arm has no point estimate and none is '
                   'substituted',
            n_targets=len(targets)),
        evaluation_rows=EVALUATION_ROWS,
        comparability='a difference between two arms is computed only where both arms '
                      'score the same rows, as recorded under evaluation_rows; '
                      'otherwise it is withheld with the two evaluation sets named and '
                      'nothing is computed',
        random_minus_crosspub=dict(
            withheld=dict(evaluation_rows=dict(
                random=EVALUATION_ROWS['random'],
                cross_publication=EVALUATION_ROWS['cross_publication'])),
            reason='the two arms do not score the same rows, so their difference '
                   'would confound the change of training set with a change of the '
                   'rows scored; no point estimate and no interval is computed'),
        crosspub_minus_loto=dict(
            point=round(point['cross_publication'] - point['loto'], 4),
            ci95=[round(float(np.percentile(con, 2.5)), 4),
                  round(float(np.percentile(con, 97.5)), 4)],
            evaluation_rows="both arms score the held publication's rows"),
        # the seed x target x arm matrix the point estimates and both bootstrap
        # intervals are computed from, folds averaged within target. Written here
        # because nothing else records it and it cannot be recovered after the run
        per_seed=cube,
        # the per-publication fold AUROCs the cube averages within target: one
        # entry per (seed, target|doi, arm) over the paired folds. The spread
        # across a target's publications is not recoverable from the cube.
        per_fold={s: {k: per_seed[s][k] for k in common} for s in per_seed},
        folds_by_target=clusters,
        n_folds_dropped={s: len(v) for s, v in dropped.items()},
        folds_dropped={s: v for s, v in dropped.items() if v},
        _meta=dict(seeds=list(CANONICAL), n_targets=len(targets),
                   n_targets_random=len(random_targets),
                   cohort_rule='the paired cohort is the folds both headline '
                               'arms scored; the random comparison does not '
                               'define it, so a fold it could not be built on '
                               'is recorded under folds_random_withheld and '
                               'stays in the contrast',
                   n_paired_folds=len(common), n_bootstrap=N_BOOTSTRAP,
                   bootstrap_seed=BOOTSTRAP_SEED,
                   rf={k: v for k, v in RF.items() if k != 'n_jobs'},
                   fold_source=FOLD_FILE,
                   elapsed_min=round((time.time() - t0) / 60, 1), **versions()))
    json.dump(res, open(OUT, 'w'), indent=1)
    print('wrote', OUT, res['arms'], file=sys.stderr)


if __name__ == '__main__':
    main()
