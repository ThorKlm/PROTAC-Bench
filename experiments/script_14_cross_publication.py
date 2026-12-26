#!/usr/bin/env python
"""Random, publication-disjoint and target-disjoint comparisons."""
import json, os, sys, time, zlib
import numpy as np, pandas as pd
sys.path.insert(0, '.')
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import roc_auc_score
from src.seeds import CANONICAL
from src.data_utils import compute_morgan
from src.engine import versions, RF as BASE_RF, NJOBS

ARMS = ('random', 'cross_publication', 'loto')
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
            if npos >= 1 and nneg >= 1 and npos + nneg < len(trows):
                ter = np.concatenate([rng.choice(pos, npos, replace=False),
                                      rng.choice(neg, nneg, replace=False)])
                rec['random'] = auc(X, y, exclude_compounds(np.setdiff1d(allidx, ter), ter), ter, seed)
            else:
                rec['random'] = None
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
    dropped = {}  # folds where some arm was single-class, per seed
    for s, f in per_seed.items():
        ok = {k for k, v in f.items() if all(isinstance(v.get(a), float) for a in ARMS)}
        dropped[str(s)] = sorted(set(f) - ok)
        common = ok if common is None else (common & ok)
    common = sorted(common)
    clusters = {}
    for k in common:
        clusters.setdefault(k.split('|')[0], []).append(k)
    targets = sorted(clusters)

    cube = {s: {t: {a: float(np.mean([per_seed[s][k][a] for k in ks]))
                    for a in ARMS} for t, ks in clusters.items()}
            for s in per_seed}

    def macro(tgs):
        return {a: float(np.mean([np.mean([cube[s][t][a] for t in tgs])
                                  for s in cube])) for a in ARMS}

    if len(targets) < 2:
        raise ValueError("Fewer than two paired publication targets")
    point = macro(targets)
    rng = np.random.RandomState(BOOTSTRAP_SEED)
    con = []
    for _ in range(N_BOOTSTRAP):
        samp = list(rng.choice(targets, len(targets), replace=True))
        m = macro(samp)
        con.append(m['cross_publication'] - m['loto'])

    res = dict(
        arms={a: round(point[a], 4) for a in ARMS},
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
                   n_paired_folds=len(common), n_bootstrap=N_BOOTSTRAP,
                   bootstrap_seed=BOOTSTRAP_SEED,
                   rf={k: v for k, v in RF.items() if k != 'n_jobs'},
                   fold_source=FOLD_FILE,
                   elapsed_min=round((time.time() - t0) / 60, 1), **versions()))
    json.dump(res, open(OUT, 'w'), indent=1)
    print('wrote', OUT, res['arms'], file=sys.stderr)


if __name__ == '__main__':
    main()
