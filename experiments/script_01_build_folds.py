#!/usr/bin/env python3
"""Generate fold-assignment files for the PROTAC-Bench evaluation suite.

  data/loto_primary_folds.json          Primary leave-one-target-out folds
  data/lofo_folds.json                  Leave-one-family-out folds
  data/cross_lab_folds.json             Within-target cross-publication folds
  data/temporal_prospective_folds.json  Train pub_year < 2023, test pub_year == 2024

The primary and LOFO folds are built from the released corpus and
src.families.FAMILY_MAP. The cross-lab and temporal folds need the per-row
publication metadata (doi, pub_year) in data/row_provenance.csv; absent it,
their builders raise by name.
"""

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = REPO_ROOT / "data"
PUB_CSV = DATA_DIR / "protac_bench.csv"
PROV_CSV = DATA_DIR / "row_provenance.csv"

sys.path.insert(0, str(REPO_ROOT))
from src.cohort import GATES, load as load_cohort  # noqa: E402
from src.data_utils import get_eligible_targets  # noqa: E402
from src.families import FAMILY_MAP  # noqa: E402

MIN_ENTRIES_PER_TARGET = 20
MIN_PAPERS_PER_TARGET = 3
MIN_ENTRIES_PER_PAPER = 5

TRAIN_YEAR_MAX_EXCLUSIVE = 2023  # train: pub_year < 2023
TEST_YEAR = 2024                  # test:  pub_year == 2024


def load_provenance(pub):
    """Per-row publication metadata (doi, pub_year), aligned to the corpus by
    pb_index and joined to the corpus labels and targets. Raises by name when
    data/row_provenance.csv is absent."""
    if not PROV_CSV.exists():
        raise FileNotFoundError(
            f"{PROV_CSV} is absent. The per-row publication metadata (the "
            f"'doi' and 'pub_year' columns) is required to rebuild the "
            f"cross-publication and temporal fold files. Restore the deposited "
            f"file; the released fold files already carry these folds.")
    prov = pd.read_csv(PROV_CSV)
    if len(pub) != len(prov):
        raise RuntimeError(
            f"Row count mismatch: protac_bench.csv has {len(pub)} rows, "
            f"row_provenance.csv has {len(prov)} rows — fold indices would not "
            f"align with the published CSV.")
    if not (prov["pb_index"].values == np.arange(len(prov))).all():
        raise RuntimeError("row_provenance.csv pb_index is not a 0..N-1 sequence.")
    return pd.DataFrame({
        "pb_index": prov["pb_index"].astype(int).values,
        "doi": prov["doi"].values,
        "pub_year": prov["pub_year"].values,
        "target_uniprot": pub["target_uniprot"].values,
        "label": pub["label"].values,
    })


def build_lofo_folds(pub: pd.DataFrame) -> dict:
    eligible = set(get_eligible_targets(pub))
    families: dict[str, list[str]] = {}
    if set(pub["target_uniprot"]) != set(FAMILY_MAP):
        raise ValueError("Incomplete corpus family assignments")
    for tgt in sorted(eligible):
        fam = FAMILY_MAP[tgt]
        if fam == "Other":
            raise ValueError(f"Unassigned eligible target: {tgt}")
        families.setdefault(fam, []).append(tgt)

    out = {
        "_meta": {
            "split_type": "leave_one_family_out",
            "eligibility_source": "FAMILY_MAP in src/families.py",
            "loto_eligibility": {
                "min_entries": 10,
                "min_activity_rate": 0.1,
                "max_activity_rate": 0.9,
            },
            "n_families": len(families),
            "n_targets": sum(len(t) for t in families.values()),
            "training_holdout": "All corpus members of the held-out family and matching test compounds",
            "fold_index_basis": "row index into data/protac_bench.csv (0-based)",
        },
    }

    n_total = len(pub)
    for fam, targets in sorted(families.items()):
        mask = pub["target_uniprot"].isin(targets).values
        test_idx = np.where(mask)[0].astype(int).tolist()
        out[fam] = {
            "family": fam,
            "targets": sorted(targets),
            "excluded_train_targets": sorted(
                t for t, f in FAMILY_MAP.items() if f == fam
            ),
            "n_targets": len(targets),
            "n_entries": int(mask.sum()),
            "activity_rate": round(float(pub.loc[mask, "label"].mean()), 4),
            "test_indices": test_idx,
        }
        assert len(test_idx) <= n_total
    return out


def build_cross_lab_folds(pub: pd.DataFrame, master: pd.DataFrame) -> dict:
    has_doi = master["doi"].notna()
    # the arm's population is the primary cohort, the one every other arm scores
    cohort = load_cohort()["cohort"]

    eligible_targets = []
    for uid, sub in master[has_doi].groupby("target_uniprot"):
        if pd.isna(uid):
            continue
        n = len(sub)
        npapers = sub["doi"].nunique()
        rate = float(sub["label"].mean())
        if n < MIN_ENTRIES_PER_TARGET or npapers < MIN_PAPERS_PER_TARGET:
            continue
        gated = ("/" not in uid and n >= GATES["min_n"]
                 and GATES["min_rate"] <= rate <= GATES["max_rate"])
        if gated != (uid in cohort):
            raise ValueError(
                f"{uid}: primary-cohort membership is {uid in cohort} but its "
                f"{n} DOI-carrying rows at activity rate {rate:.4f} "
                f"{'pass' if gated else 'fail'} the primary gate {GATES}")
        if uid not in cohort:
            continue
        eligible_targets.append(uid)
    eligible_targets.sort()

    out = {
        "_meta": {
            "split_type": "within_target_cross_lab",
            "eligibility": {
                "min_entries_per_target": MIN_ENTRIES_PER_TARGET,
                "min_papers_per_target": MIN_PAPERS_PER_TARGET,
                "min_entries_per_paper": MIN_ENTRIES_PER_PAPER,
                "both_classes_required_in_holdout_paper": True,
                "primary_cohort_member_required": True,
                "primary_cohort": {
                    "source": "src.cohort.load()['cohort'], the folds of "
                              "data/loto_primary_folds.json",
                    "n_targets": len(cohort),
                    **GATES,
                    "single_accession": True,
                },
            },
            "metadata_source": "per-publication DOI assignment; test_indices index data/protac_bench.csv directly",
            "n_targets": len(eligible_targets),
            "fold_index_basis": "row index into data/protac_bench.csv (0-based)",
            "holdout_strategy": (
                "For each (target, paper) where the paper has >=5 entries and "
                "both classes present, test_indices = rows with that target "
                "AND that doi; cross-publication training excludes shared constituent DOIs and matching test compounds."
            ),
        }
    }

    for uid in eligible_targets:
        target_mask = (master["target_uniprot"] == uid) & has_doi
        sub = master[target_mask]
        n_entries = int(len(sub))
        n_papers_total = int(sub["doi"].nunique())
        rate = round(float(sub["label"].mean()), 4)

        papers = []
        for doi, pg in sub.groupby("doi"):
            n = int(len(pg))
            n_classes = int(pg["label"].nunique())
            if n >= MIN_ENTRIES_PER_PAPER and n_classes >= 2:
                test_idx = pg["pb_index"].astype(int).tolist()
                papers.append({
                    "doi": str(doi),
                    "n_entries": n,
                    "activity_rate": round(float(pg["label"].mean()), 4),
                    "test_indices": sorted(test_idx),
                })
        papers.sort(key=lambda p: p["doi"])

        out[uid] = {
            "target_uniprot": uid,
            "n_entries": n_entries,
            "n_papers_total": n_papers_total,
            "n_qualifying_papers": len(papers),
            "activity_rate": rate,
            "papers": papers,
        }
    return out


def build_temporal_folds(pub: pd.DataFrame, master: pd.DataFrame) -> dict:
    pub_year = master["pub_year"]
    train_mask = (pub_year < TRAIN_YEAR_MAX_EXCLUSIVE).fillna(False).values
    test_mask = (pub_year == TEST_YEAR).fillna(False).values

    train_idx = np.where(train_mask)[0].astype(int).tolist()
    test_idx = np.where(test_mask)[0].astype(int).tolist()

    train_targets = set(pub.loc[train_mask, "target_uniprot"].dropna().unique())
    test_targets = set(pub.loc[test_mask, "target_uniprot"].dropna().unique())

    train_year_dist = (master.loc[train_mask, "pub_year"]
                       .value_counts().sort_index().to_dict())
    train_year_dist = {str(int(y)): int(c) for y, c in train_year_dist.items()}

    out = {
        "_meta": {
            "split_type": "temporal_prospective",
            "train_filter": f"pub_year < {TRAIN_YEAR_MAX_EXCLUSIVE}",
            "test_filter": f"pub_year == {TEST_YEAR}",
            "metadata_source": "per-entry publication year from DOI lookups; the index lists index data/protac_bench.csv directly",
            "fold_index_basis": "row index into data/protac_bench.csv (0-based)",
            "n_rows_total": int(len(master)),
            "n_rows_with_pub_year": int(pub_year.notna().sum()),
            "n_rows_excluded_year_2023_gap": int((pub_year == 2023).sum()),
            "n_rows_excluded_no_pub_year": int(pub_year.isna().sum()),
            "train_year_distribution": train_year_dist,
            "n_train": int(train_mask.sum()),
            "n_test": int(test_mask.sum()),
            "train_activity_rate": (round(float(pub.loc[train_mask, "label"].mean()), 4)
                                     if train_mask.any() else None),
            "test_activity_rate": (round(float(pub.loc[test_mask, "label"].mean()), 4)
                                    if test_mask.any() else None),
            "n_train_targets": len(train_targets),
            "n_test_targets": len(test_targets),
            "n_shared_targets": len(train_targets & test_targets),
            "n_novel_test_targets": len(test_targets - train_targets),
        },
        "train_indices": train_idx,
        "test_indices": test_idx,
    }
    return out


FOLD_FILES = (
    "loto_folds.json",
    "loto_primary_folds.json",
    "lofo_folds.json",
    "cross_lab_folds.json",
    "temporal_prospective_folds.json",
)


def write_json(path: Path, payload: dict) -> int:
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        if json.loads(path.read_text()) != payload:
            raise ValueError(f"Existing folds differ: {path}")
    else:
        with path.open("x") as f:
            json.dump(payload, f, indent=2)
    return path.stat().st_size


def build_primary_folds() -> dict:
    """Primary LOTO folds generated from src.cohort. Each fold carries the
    held-out rows and the rows excluded from training."""
    import sys
    sys.path.insert(0, str(REPO_ROOT))
    from src.cohort import DEFINITION, load, masks, usable
    c = load()
    out = {"_meta": dict(
        split_type="leave_one_target_out_primary", **DEFINITION,
        n_targets=len(c["cohort"]),
        eligibility_source="data/loto_folds.json restricted to single-accession labels",
        exclusion_rule="training rows sharing a UniProt accession with the held-out "
                       "label, or whose canonical SMILES occurs among the held-out rows",
        fold_index_basis="row index into data/protac_bench.csv (0-based)")}
    for t in c["cohort"]:
        tr, te = masks(t, c)
        ex = (~tr) & (~te)
        out[t] = dict(target=t, n_entries=int(te.sum()),
                      activity_rate=round(float(c["y"][te].mean()), 4),
                      n_train=int(tr.sum()), usable=bool(usable(t, c)),
                      test_indices=np.flatnonzero(te).tolist(),
                      train_excluded_indices=np.flatnonzero(ex).tolist())
    return out


def build_suite_folds():
    pub = pd.read_csv(PUB_CSV)
    print(f"Loaded {len(pub)} rows from protac_bench.csv")
    print("\n=== PRIMARY LOTO ===")
    base = {}
    for t in get_eligible_targets(pub):
        mask = pub["target_uniprot"] == t
        base[t] = dict(
            target_uniprot=t,
            n_entries=int(mask.sum()),
            activity_rate=round(float(pub.loc[mask, "label"].mean()), 4),
            test_indices=np.flatnonzero(mask).tolist()
        )
    write_json(DATA_DIR / "loto_folds.json", base)
    primary = build_primary_folds()
    print(f"Folds: {primary['_meta']['n_targets']}")
    sz = write_json(DATA_DIR / "loto_primary_folds.json", primary)
    print(f"Checked data/loto_primary_folds.json ({sz} bytes)")
    print("\n=== LOFO ===")
    lofo = build_lofo_folds(pub)
    print(f"Families: {lofo['_meta']['n_families']}, "
          f"Targets: {lofo['_meta']['n_targets']}")
    sz = write_json(DATA_DIR / "lofo_folds.json", lofo)
    print(f"Checked data/lofo_folds.json ({sz} bytes)")


def build_cross_lab():
    pub = pd.read_csv(PUB_CSV)
    master = load_provenance(pub)
    cross = build_cross_lab_folds(pub, master)
    n_papers = sum(v["n_qualifying_papers"] for k, v in cross.items() if k != "_meta")
    print(f"Eligible targets: {cross['_meta']['n_targets']}, "
          f"qualifying paper holdouts: {n_papers}")
    sz = write_json(DATA_DIR / "cross_lab_folds.json", cross)
    print(f"Checked data/cross_lab_folds.json ({sz} bytes)")


def build_temporal():
    pub = pd.read_csv(PUB_CSV)
    master = load_provenance(pub)
    temporal = build_temporal_folds(pub, master)
    print(f"Train (pub_year < 2023): {temporal['_meta']['n_train']}, "
          f"test (pub_year == 2024): {temporal['_meta']['n_test']}")
    sz = write_json(DATA_DIR / "temporal_prospective_folds.json", temporal)
    print(f"Checked data/temporal_prospective_folds.json ({sz} bytes)")


def freeze_folds():
    import hashlib

    def digest(name):
        with (DATA_DIR / name).open("rb") as f:
            return hashlib.file_digest(f, "sha256").hexdigest()

    path = DATA_DIR / "v2_manifest.json"
    manifest = json.loads(path.read_text())
    files = manifest["files"]

    for name, expected in files.items():
        if digest(name) != expected:
            raise ValueError(f"Input hash mismatch: {name}")

    build_suite_folds()
    build_cross_lab()
    build_temporal()

    folded = {name: digest(name) for name in FOLD_FILES}
    existing = set(FOLD_FILES) & set(files)

    if existing:
        if existing != set(FOLD_FILES):
            raise ValueError("Incomplete frozen fold manifest")
        if any(files[name] != expected for name, expected in folded.items()):
            raise ValueError("Frozen folds changed")
    else:
        files.update(folded)
        path.write_text(json.dumps(manifest, indent=2) + "\n")

    print(f"Verified {len(FOLD_FILES)} frozen fold files.")


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "which", nargs="?", default="suite",
        choices=["suite", "cross_lab", "temporal", "freeze"]
    )
    args = ap.parse_args()
    {
        "suite": build_suite_folds,
        "cross_lab": build_cross_lab,
        "temporal": build_temporal,
        "freeze": freeze_folds
    }[args.which]()


if __name__ == "__main__":
    main()
