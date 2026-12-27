#!/usr/bin/env python
"""Complete PROTAC-Bench reproduction from verified frozen inputs.

Importing this module, and its --verify-inputs mode, use the standard library
alone: numpy is imported inside the two functions that need it, so a referee can
run the dependency-light integrity check without the suite's environment.
"""
import argparse
import csv
import hashlib
import importlib.metadata
import json
import os
import subprocess
import sys
import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path

from src.seeds import CANONICAL, STUDY, seed_torch

R = "results"
PANEL = ("cell_1000", "xgb_morgan", "knn_morgan", "chemberta", "morgan_esm")
DUAL_COHORT = frozenset(PANEL)
FIGURES = ("protocol_ladder.pdf", "equivalence.pdf", "contribution_budget.pdf",
           "hpo_trials.pdf", "hpo.pdf", "calibration.pdf", "lofo.pdf")
REQUIRED_PYTHON = "3.12.16"


def digest(path):
    with open(path, "rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def read_json(path):
    def invalid(value):
        raise ValueError(f"{path}: nonfinite JSON constant {value}")
    with open(path) as f:
        return json.load(f, parse_constant=invalid)


def result(path):
    d = read_json(path)
    if not isinstance(d, dict) or not d or d.get("absent"):
        raise ValueError(f"{path}: incomplete result")
    return d


def flatten(data, prefix=""):
    """Dotted field paths; nested sequence items remain JSON values."""
    if isinstance(data, dict) and data:
        for key, value in data.items():
            yield from flatten(value, f"{prefix}{key}.")
    elif isinstance(data, list) and any(isinstance(x, (dict, list)) for x in data):
        for i, value in enumerate(data):
            yield f"{prefix}{i}", json.dumps(value, allow_nan=False)
    else:
        yield prefix.rstrip("."), json.dumps(data, allow_nan=False)


def verify_data():
    from experiments.script_15_hpo_search import MOL_FILE, PROT_FILE
    from experiments.script_01_build_folds import FOLD_FILES
    manifest = read_json("data/v2_manifest.json")
    if manifest["primary_rows"] != 3181:
        raise ValueError("Incorrect primary cohort")
    if manifest["secondary"]["retained"] != 1621:
        raise ValueError("Incorrect supplementary cohort")

    required = {
        "protac_bench.csv", "tpddb_dc50.csv",
        "admet_ai_2_0_1_predicted_properties.csv",
        "row_provenance.csv", "row_endpoints.csv", "target_sequences.json",
        "primary_row_ids.csv", "excluded_labelled_records.csv",
        "embeddings/provenance.json", "embeddings/target_ids.npy"
    }
    required.update("embeddings/" + n for n in
                    (*MOL_FILE.values(), *PROT_FILE.values()))
    required.update(FOLD_FILES)

    if not required <= set(manifest["files"]):
        raise ValueError(f"Missing inputs: {required-set(manifest['files'])}")

    for name, expected in manifest["files"].items():
        if digest(Path("data") / name) != expected:
            raise ValueError(f"Input hash mismatch: {name}")
    return manifest


def verify_studies():
    """The frozen HPO studies, verified against their manifest digests. Absent a
    record or a file, the run stops and names the flag that regenerates them."""
    from experiments.script_15_hpo_search import STUDY, STUDY_DIR, study_files, read_study
    recorded = read_json("data/v2_manifest.json").get("studies") or {}
    if set(recorded) != set(study_files()):
        raise FileNotFoundError(
            "data/v2_manifest.json records no frozen HPO studies; regenerate "
            "them with reproduce.py --hpo-search")
    for name, expected in recorded.items():
        path = Path(STUDY_DIR) / name
        if not path.exists():
            raise FileNotFoundError(
                f"{path} is absent; restore the digest-matching frozen study")
        if digest(path) != expected:
            raise ValueError(f"HPO study hash mismatch: {path}")

    for seed in STUDY:
        read_study(seed)

    for name, expected in recorded.items():
        if digest(Path(STUDY_DIR) / name) != expected:
            raise ValueError(f"HPO study changed during validation: {name}")


def table(name):
    """One deposited CSV as a list of row dicts, read with the csv module."""
    with open(Path("data") / name, newline="") as f:
        return list(csv.DictReader(f))


def verify_inputs():
    """Dependency-light deposit check, standard library only.

    Three things: every digest in the input manifest; every count the manifest
    declares, measured back from the file it describes; and the artefact, figure
    and document inventory of results/ against the step registry. It imports no
    third party package -- not torch, RDKit, Optuna, pandas or numpy -- and
    asserts that at the end, so a referee can check a deposit's integrity in the
    system interpreter. It is not a substitute for --preflight, which also
    rebuilds the fold files, loads the cohort and validates every arm
    specification and which needs the full environment."""
    manifest = read_json("data/v2_manifest.json")
    for name, expected in manifest["files"].items():
        path = Path("data") / name
        if not path.exists():
            raise FileNotFoundError(f"declared input is absent: {path}")
        if digest(path) != expected:
            raise ValueError(f"Input hash mismatch: {name}")
    print(f"manifest: {len(manifest['files'])} inputs digest-verified")

    n = manifest["primary_rows"]
    corpus = table("protac_bench.csv")
    labels = [int(r["label"]) for r in corpus]
    targets = [r["target_uniprot"] for r in corpus]
    checks = [("protac_bench.csv rows", len(corpus), n)]

    for name in ("primary_row_ids.csv", "row_provenance.csv"):
        rows = table(name)
        checks.append((f"{name} rows", len(rows), n))
        checks.append((f"{name} pb_index", [int(r["pb_index"]) for r in rows],
                       list(range(n))))

    ep, endpoints = manifest["row_endpoints"], table("row_endpoints.csv")
    dc50 = [bool(r["dc50_nm_raw"]) for r in endpoints]
    dmax = [bool(r["dmax_pct_raw"]) for r in endpoints]
    checks += [
        ("row_endpoints.csv rows", len(endpoints), ep["n_rows_covered"]),
        ("row_endpoints.csv keys", len({int(r["pb_index"]) for r in endpoints}),
         ep["n_rows_covered"]),
        ("row_endpoints.csv dc50 strings", sum(dc50), ep["n_dc50_strings"]),
        ("row_endpoints.csv dmax strings", sum(dmax), ep["n_dmax_strings"]),
        ("row_endpoints.csv both", sum(a and b for a, b in zip(dc50, dmax)),
         ep["n_both"]),
        ("excluded_labelled_records.csv records",
         sum(int(r["count"]) for r in table("excluded_labelled_records.csv")),
         manifest["excluded_labelled"]),
        ("tpddb_dc50.csv rows", len(table("tpddb_dc50.csv")),
         manifest["secondary"]["retained"]),
        ("admet_ai columns", list(table(manifest["admet_ai"]["file"])[0]),
         manifest["admet_ai"]["columns"]),
        ("admet_ai rows", len(table(manifest["admet_ai"]["file"])),
         manifest["admet_ai"]["rows"]),
    ]

    # the label audit's population, against the file it was measured over
    audit = manifest["v2_label_audit"]
    # the endpoint subsets, recounted from the two columns that define them, and
    # the identity agreement_by_subset.population declares: per convention the
    # three subsets' agreeing and determinate counts sum to agreement's. Every
    # numerator and denominator in the block is over one convention's
    # determinate rows, so a subset agreement is recomputable from the block.
    subsets = audit["agreement_by_subset"]
    conventions = sorted(audit["agreement"])
    measured = dict(
        both=sum(a and b for a, b in zip(dc50, dmax)),
        dc50_only=sum(a and not b for a, b in zip(dc50, dmax)),
        dmax_only=sum(b and not a for a, b in zip(dc50, dmax)))
    for key, want in measured.items():
        if key not in subsets:
            raise KeyError(f"v2_label_audit.agreement_by_subset carries no "
                           f"{key!r} subset")
        checks.append((f"v2_label_audit agreement_by_subset {key} n_rows",
                       subsets[key]["n_rows"], want))
        for name in conventions:
            cell = subsets[key].get(name)
            if not isinstance(cell, dict) or set(cell) != {
                    "agreeing", "determinate", "agreement"}:
                raise ValueError(
                    f"v2_label_audit.agreement_by_subset.{key} carries "
                    f"{name!r} as {cell!r}, not as an agreeing/determinate/"
                    f"agreement triple over that convention's determinate rows "
                    f"of the subset: the block mixes populations, so a subset "
                    f"agreement derived from it would not be the declared one.")
    for name in conventions:
        for field in ("agreeing", "determinate"):
            checks.append(
                (f"v2_label_audit {name} {field} summed over the subsets",
                 sum(subsets[k][name][field] for k in measured),
                 audit["agreement"][name][field]))
        for key in measured:
            cell = subsets[key][name]
            checks.append(
                (f"v2_label_audit agreement_by_subset {key} {name} agreement",
                 cell["agreement"],
                 None if not cell["determinate"]
                 else round(cell["agreeing"] / cell["determinate"], 4)))
    checks += [
        (f"v2_label_audit {key}", audit[key], want) for key, want in (
            ("n_rows", ep["n_rows_covered"]), ("n_corpus_rows", n),
            ("n_with_dc50", ep["n_dc50_strings"]),
            ("n_with_dmax", ep["n_dmax_strings"]),
            ("n_with_both", ep["n_both"]),
            ("n_with_one", ep["n_rows_covered"] - ep["n_both"]),
            ("n_corpus_rows_without_a_string", n - ep["n_rows_covered"]))
    ]

    # the contradictory-label pairs, re-derived from the corpus labels they name
    conflicts = manifest["label_conflicts"]
    checks += [
        ("label_conflicts n_pairs", len(conflicts["pairs"]), conflicts["n_pairs"]),
        ("label_conflicts n_rows",
         sum(len(p["pb_index"]) for p in conflicts["pairs"]), conflicts["n_rows"]),
        ("label_conflicts labels",
         [[sorted({labels[i] for i in p["pb_index"]}), {targets[i] for i in p["pb_index"]}]
          for p in conflicts["pairs"]],
         [[p["labels"], {p["target_uniprot"]}] for p in conflicts["pairs"]]),
    ]

    # cohort eligibility, recomputed from the corpus under the gates the primary
    # fold file records, against the folds that file holds
    primary = read_json("data/loto_primary_folds.json")
    gates = primary["_meta"]
    counts = {t: [targets.count(t), sum(y for t2, y in zip(targets, labels) if t2 == t)]
              for t in sorted(set(targets))}
    eligible = sorted(t for t, (k, a) in counts.items()
                      if k >= gates["min_n"]
                      and gates["min_rate"] <= a / k <= gates["max_rate"])
    folds = sorted(k for k in primary if k != "_meta")
    checks += [("eligible targets", eligible, folds),
               ("eligible target count", len(folds), gates["n_targets"])]
    for t in folds:
        checks.append((f"{t} test rows", primary[t]["test_indices"],
                       [i for i, x in enumerate(targets) if x == t]))

    # the cross-publication folds: the declared counts, membership of the
    # primary cohort, the removed targets, and every holdout's rows recomputed
    # from the corpus targets and the row_provenance.csv DOIs
    xp = manifest["cross_publication_eligibility"]
    cross = read_json("data/cross_lab_folds.json")
    xp_targets = sorted(k for k in cross if k != "_meta")
    doi = [r["doi"] for r in table("row_provenance.csv")]
    removed = xp["decision"]["removed_targets"]
    checks += [
        ("cross-publication targets", len(xp_targets),
         xp["n_cross_publication_targets"]),
        ("cross-publication _meta n_targets", cross["_meta"]["n_targets"],
         xp["n_cross_publication_targets"]),
        ("cross-publication holdouts",
         sum(len(cross[t]["papers"]) for t in xp_targets),
         xp["n_qualifying_paper_holdouts"]),
        ("cross-publication targets outside the primary cohort",
         sorted(set(xp_targets) - set(folds)), []),
        ("cross-publication _meta primary cohort",
         cross["_meta"]["eligibility"]["primary_cohort"]["n_targets"],
         len(folds)),
        ("cross-publication removed targets still held out or in the cohort",
         sorted(set(removed) & (set(xp_targets) | set(folds))), []),
        ("cross-publication removed target rows",
         {t: [r["n_rows"], r["n_active"]] for t, r in removed.items()},
         {t: counts[t] for t in removed}),
        ("cross-publication targets before",
         xp["decision"]["before"]["n_targets"], len(xp_targets) + len(removed)),
        ("cross-publication holdouts before",
         xp["decision"]["before"]["n_qualifying_paper_holdouts"],
         sum(len(cross[t]["papers"]) for t in xp_targets)
         + sum(r["n_qualifying_papers"] for r in removed.values())),
        ("cross-publication fold digest",
         xp["decision"]["after"]["cross_lab_folds_sha256"],
         manifest["files"]["cross_lab_folds.json"]),
    ]
    for t in xp_targets:
        for paper in cross[t]["papers"]:
            checks.append(
                (f"{t} {paper['doi']} held-out rows", paper["test_indices"],
                 [i for i, (x, d) in enumerate(zip(targets, doi))
                  if x == t and d == paper["doi"]]))

    sequences = read_json("data/target_sequences.json")
    ids = read_json("data/embeddings/provenance.json")["target_ids"]
    checks += [("sequences cover the corpus targets",
                sorted(set(targets) - set(sequences)), []),
               ("target_ids length", ids["n_ids"], len(sequences))]

    failed = [(what, got, want) for what, got, want in checks if got != want]
    for what, got, want in failed:
        print(f"declared counts: {what}: {got!r}, declared {want!r}"[:300])
    if failed:
        raise ValueError(f"{len(failed)} of {len(checks)} declared quantities "
                         f"differ from the deposited files they describe")
    print(f"declared counts: {len(checks)} quantities reproduced from the "
          f"deposited files")

    check_declared()
    expected = expected_artefacts()
    root = Path(R)
    written = sorted(p.name for p in root.glob("*.json")) if root.is_dir() else []
    figures = (sorted(p.name for p in (root / "figures").iterdir())
               if (root / "figures").is_dir() else [])
    documents = sorted(p.name for p in root.glob("reproduce_*.txt")) if root.is_dir() else []
    print(f"registry: {DECLARED}")
    print(f"inventory: {len(written)} artefacts, {len(figures)} figures, "
          f"{len(documents)} documents in {R}/")
    if written or figures or documents:
        comparisons = [("artefacts", written, expected),
                       ("figures", figures, sorted(FIGURES))]
        if documents:
            # the document's blocks, from its own === name === headers
            comparisons.append(("document blocks", sorted(
                line[4:-4] for path in documents
                for line in Path(R, path).read_text().splitlines()
                if line.startswith("=== ") and line.endswith(" ===")),
                expected_blocks()))
        for label, got, want in comparisons:
            if got != want:
                for kind, diff in (("undeclared", set(got) - set(want)),
                                   ("missing", set(want) - set(got))):
                    if diff:
                        print(f"inventory: {len(diff)} {kind} {label}: "
                              f"{sorted(diff)[:10]}")
                raise ValueError(f"{label}: {len(set(got) - set(want))} undeclared "
                                 f"and {len(set(want) - set(got))} missing of the "
                                 f"{len(want)} the step registry declares")
        print("inventory: matches the step registry by name")

    third_party = sorted({m.split(".")[0] for m in sys.modules}
                         & {"numpy", "pandas", "sklearn", "scipy", "torch", "rdkit",
                            "optuna", "joblib", "xgboost", "matplotlib", "packaging"})
    if third_party:
        raise RuntimeError(f"this check imported {third_party}, so it is not the "
                           f"standard-library-only path it declares")
    print("Input verification passed (standard library only).", flush=True)


# acceptance comparison: an artefact matches its reference when every numeric
# leaf, at every depth, agrees to this absolute tolerance. 1e-9 is far tighter
# than the four decimals the engine rounds macro values to, so any real movement
# fails while float round-trip through JSON does not. This is the acceptance
# tolerance and it is applied at one place, compare_artefacts, so a
# nested value is held to the same bound as a top-level one.
ACCEPTANCE_TOLERANCE = 1e-9
# the incidental leaves: execution-only metadata, fields that record when, how
# long, from which commit or with how many workers a run was made and so differ
# between two correct runs. A leaf is incidental when the last key of its path
# is exactly one of these names; nothing is matched by pattern. Every other
# leaf is compared -- numeric ones at the tolerance, and strings, booleans and
# nulls (the model, protocol, cohort and feature-block identifiers, the
# specification flags, the verdicts and the significance flags) exactly. The
# exclusion removes the named leaf and nothing else: no entry is a result or
# an input to one, and whatever it could influence is itself a compared leaf.
#   git_commit   every _meta block (src.engine.versions). An identifier of the
#                code, not a measurement; code that differs in effect moves a
#                compared leaf. Agreement is therefore agreement of results,
#                not proof of identical code.
#   timestamp    the graph arms' _meta (script_07): wall-clock time of writing.
#   elapsed_min  wall time: engine arms, protocols, temporal, plm_scaling,
#                cohort_cells, cross_publication, cohort_sensitivity.
#   n_jobs       the worker count PB_NJOBS as echoed in _meta.rf of temporal
#                and plm_scaling. It sets how a forest is fitted in parallel,
#                not which forest: every AUROC those forests produce is still
#                compared at the tolerance.
INCIDENTAL_LEAVES = ("git_commit", "timestamp", "elapsed_min", "n_jobs")


def leaves(data, prefix=""):
    """Every scalar leaf as (dotted path, value), recursing through dicts and
    lists alike so a value nested at any depth is reached and addressable. An
    empty dict or list is a leaf of its own, so it is paired and compared like
    any other and is not invisible beside a missing key or a filled container."""
    if isinstance(data, dict) and data:
        for key, value in data.items():
            yield from leaves(value, f"{prefix}{key}.")
    elif isinstance(data, list) and data:
        for i, value in enumerate(data):
            yield from leaves(value, f"{prefix}{i}.")
    else:
        yield prefix.rstrip("."), data


def numeric(value):
    """The leaf as a number, or None if it is not one. Booleans are not numbers
    here: a flag that flips is a structural change, not a moved measurement."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    return value


def compare_artefacts(a, b):
    """Compare two artefacts leaf by leaf at ACCEPTANCE_TOLERANCE.

    Returns (moved, unpaired), where moved is (path, reference, fresh) for every
    numeric leaf that moved beyond the tolerance or stopped being numeric on one
    side and for every string, boolean or null leaf that is not exactly equal,
    and unpaired is every leaf path present in one artefact and not the other.
    Leaves named in INCIDENTAL_LEAVES are not compared, only required to exist
    on both sides.
    """
    la, lb = dict(leaves(a)), dict(leaves(b))
    moved = []
    for path in sorted(set(la) & set(lb)):
        if path.rsplit(".", 1)[-1] in INCIDENTAL_LEAVES:
            continue
        x, y = numeric(la[path]), numeric(lb[path])
        if x is None and y is None:
            # categorical: same type and same value, so True is not 1 and "" is not null
            if type(la[path]) is not type(lb[path]) or la[path] != lb[path]:
                moved.append((path, lb[path], la[path]))
            continue
        if x is None or y is None or abs(x - y) > ACCEPTANCE_TOLERANCE:
            moved.append((path, lb[path], la[path]))
    return moved, sorted(set(la) ^ set(lb))


def verify_against(reference):
    """Compare this results directory against a reference one, arm by arm, at the
    declared tolerance. Both must hold exactly the artefact inventory the step
    registry declares, by filename. Nonzero exit on a missing, unexpected,
    unpaired or moved artefact."""
    ref = Path(reference)
    if not ref.is_dir():
        raise NotADirectoryError(ref)
    fresh = {p.name for p in Path(R).glob("*.json")}
    stored = {p.name for p in ref.glob("*.json")}
    expected = set(expected_artefacts())
    incomplete = False
    for label, names in ((R, fresh), (str(ref), stored)):
        for kind, diff in (("missing", expected - names), ("unexpected", names - expected)):
            if diff:
                incomplete = True
                print(f"inventory: {label} {kind} {len(diff)} of {len(expected)} "
                      f"declared artefacts: {sorted(diff)}")
    identical, changed = [], []
    for name in sorted(fresh & stored):
        a, b = result(f"{R}/{name}"), result(str(ref / name))
        moved, orphans = compare_artefacts(a, b)
        if moved or orphans:
            changed.append(name)
            print(f"{name}: {len(moved)} of {len(dict(leaves(b)))} leaves moved, "
                  f"{len(orphans)} unpaired")
            for path, was, now in moved[:5]:
                print(f"    {path}: {was} -> {now}")
            for path in orphans[:5]:
                print(f"    unpaired leaf: {path}")
        else:
            identical.append(name)
    unpaired = sorted(fresh ^ stored)
    print(f"acceptance: identical {len(identical)}, changed {len(changed)}, "
          f"unpaired {len(unpaired)} {unpaired}")
    if changed or unpaired or incomplete:
        raise SystemExit(1)


def preflight():
    import numpy as np
    from packaging.version import Version
    from sklearn.model_selection import StratifiedKFold
    from src.cohort import (load, masks, train_mask, folds_from_file, folds_e3,
                            CONSTITUENT_EFFECT_E3_ROWS, GATES)
    from src.data_utils import load_admet_ai
    from src.evaluation import scaffold_folds
    from experiments.script_01_build_folds import (
        MIN_ENTRIES_PER_PAPER, build_suite_folds, build_cross_lab,
        build_temporal, load_provenance)
    from experiments.script_03_corpus import (
        N_LABEL_CONFLICTS, N_LABEL_CONFLICT_FOLDS, conflicting_pairs,
        label_audit_block)
    from experiments.script_15_hpo_search import verify_level_inputs

    if ".".join(map(str, sys.version_info[:3])) != REQUIRED_PYTHON:
        raise RuntimeError(f"Python {REQUIRED_PYTHON} required")
    packages = {}
    for line in Path("requirements.txt").read_text().splitlines():
        if not line.strip() or line.startswith("#"):
            continue
        name, want = line.split("==", 1)
        got = importlib.metadata.version(name)
        if Version(got).public != Version(want).public:
            raise RuntimeError(f"{name}: installed {got}, required {want}")
        packages[name] = got

    from src.engine import validate_spec

    check_declared()
    verify_data()
    for name, spec, _, _ in ARMS:
        validate_spec(spec)

    verify_level_inputs()
    build_suite_folds()
    build_cross_lab()
    build_temporal()
    verify_data()

    c = load()
    if len(c["df"]) != 3181 or len(c["cohort"]) != 52:
        raise ValueError("Incorrect primary dataset or target cohort")

    Xa = load_admet_ai()
    if Xa.shape != (3181, 6) or not np.isfinite(Xa).all():
        raise ValueError("Invalid ADMET-AI matrix")

    for t in c["cohort"]:
        tr, te = masks(t, c)
        if set(c["smi"][tr]) & set(c["smi"][te]):
            raise ValueError(f"{t}: compound overlap")
        if any(len(np.unique(c["y"][i])) != 2 for i in (tr, te)):
            raise ValueError(f"{t}: single-class partition")

    # the label audit, recomputed from data/row_endpoints.csv and the corpus
    # labels and compared field by field with the manifest block the README and
    # results/corpus.json quote, so a change to the parser, the conventions or
    # the subset populations cannot leave the deposited block behind
    audit = label_audit_block(c)
    declared = read_json("data/v2_manifest.json")["v2_label_audit"]
    moved = sorted(k for k in set(audit) | set(declared)
                   if audit.get(k, "absent") != declared.get(k, "absent"))
    if moved:
        raise ValueError(
            f"experiments/script_03_corpus.label_audit_block recomputes "
            f"{moved} differently from v2_label_audit in data/v2_manifest.json: "
            f"the audit and the deposited block disagree, so the README's "
            f"agreement figures describe neither. Re-measure and update the "
            f"manifest block.")

    # contradictory labels within a (compound, target) pair: the suite retains
    # these rows and records them in results/corpus.json, so the count and the
    # folds they fall in are asserted here rather than discovered after the run
    conflicts = conflicting_pairs(c)
    folds_hit = {t for t in c["cohort"]
                 for idx in conflicts.values()
                 if any(c["tg"][i] == t for i in idx)}
    if (len(conflicts), len(folds_hit)) != (N_LABEL_CONFLICTS, N_LABEL_CONFLICT_FOLDS):
        raise ValueError(
            f"{len(conflicts)} (compound, target) pairs carry contradictory "
            f"labels over {len(folds_hit)} primary folds, not the declared "
            f"{N_LABEL_CONFLICTS} over {N_LABEL_CONFLICT_FOLDS}: the corpus or "
            f"the cohort changed, and with it the ceiling on the value "
            f"attainable on the affected folds. Re-measure and update "
            f"N_LABEL_CONFLICTS and "
            f"N_LABEL_CONFLICT_FOLDS in experiments/script_03_corpus.py.")

    # the tie the ceiling rests on, asserted over every conflicting
    # pair rather than stated: the pair's rows agree in every corpus column but
    # the label and in every ADMET-AI value, so each model scores them
    # identically and exactly one of them is scored against a label it cannot
    # match, and the pair ties at exactly one half. Without this there is no
    # ceiling.
    for (smi, target), idx in conflicts.items():
        cols = c["df"].iloc[idx].astype(str)
        differing = [col for col in c["df"].columns if cols[col].nunique() > 1]
        if differing != ["label"]:
            raise ValueError(
                f"the {len(idx)} rows of the conflicting pair ({target}, "
                f"{smi[:40]}...) differ in {differing}, not in the label alone: "
                f"the models do not score them identically, so the ceiling "
                f"recorded under label_conflicts.bound.ceiling does not hold.")
        if not (Xa[idx] == Xa[idx[0]]).all():
            raise ValueError(
                f"the {len(idx)} rows of the conflicting pair ({target}, "
                f"{smi[:40]}...) carry different ADMET-AI values, so an arm "
                f"reading that block separates them and the ceiling recorded "
                f"under label_conflicts.bound.ceiling does not hold.")

    # the cross-publication arm's population against the primary cohort and the
    # manifest's record of the decision: every fold target a cohort member, the
    # counts as declared, and the five removed targets re-measured from the
    # corpus and row_provenance.csv and absent from the fold file
    xp = read_json("data/v2_manifest.json")["cross_publication_eligibility"]
    cross = read_json("data/cross_lab_folds.json")
    xp_targets = sorted(k for k in cross if k != "_meta")
    if not set(xp_targets) <= set(c["cohort"]):
        raise ValueError(
            f"cross-publication targets outside the primary cohort: "
            f"{sorted(set(xp_targets) - set(c['cohort']))}")
    prov = load_provenance(c["df"])
    removed = {}
    for t in xp["decision"]["removed_targets"]:
        sub = prov[prov["target_uniprot"] == t]
        by_doi = sub.groupby("doi")["label"]
        removed[t] = dict(
            n_rows=len(sub), n_active=int(sub["label"].sum()),
            activity_rate=round(float(sub["label"].mean()), 4),
            n_papers_total=int(sub["doi"].nunique()),
            n_qualifying_papers=int(((by_doi.size() >= MIN_ENTRIES_PER_PAPER)
                                     & (by_doi.nunique() == 2)).sum()),
            in_primary_cohort=t in c["cohort"])
    n_removed = sum(r["n_qualifying_papers"] for r in removed.values())
    after = dict(
        n_targets=len(xp_targets),
        n_qualifying_paper_holdouts=sum(
            cross[t]["n_qualifying_papers"] for t in xp_targets))
    got = (after, after, removed,
           dict(n_targets=after["n_targets"] + len(removed),
                n_qualifying_paper_holdouts=after["n_qualifying_paper_holdouts"]
                + n_removed),
           len(c["cohort"]), digest("data/cross_lab_folds.json"))
    want = (dict(n_targets=xp["n_cross_publication_targets"],
                 n_qualifying_paper_holdouts=xp["n_qualifying_paper_holdouts"]),
            {k: v for k, v in xp["decision"]["after"].items()
             if k != "cross_lab_folds_sha256"},
            xp["decision"]["removed_targets"],
            {k: v for k, v in xp["decision"]["before"].items()
             if k != "cross_lab_folds_sha256"},
            xp["n_primary_cohort_targets"],
            xp["decision"]["after"]["cross_lab_folds_sha256"])
    if got != want:
        raise ValueError(
            f"the cross-publication arm measures {got}, not the {want} the "
            f"cross_publication_eligibility block of data/v2_manifest.json "
            f"records. Re-measure that block before reporting the "
            f"cross-publication contrast.")

    lofo = read_json("data/lofo_folds.json")
    for name, te in folds_from_file(c, "data/lofo_folds.json"):
        tr = train_mask(te, c, family=True)
        expected = (
            ~np.isin(c["tg"], lofo[name]["excluded_train_targets"])
            & ~np.isin(c["smi"], c["smi"][te])
        )
        if not np.array_equal(tr, expected):
            raise ValueError(f"{name}: family exclusion mismatch")
        if any(len(np.unique(c["y"][i])) != 2 for i in (tr, te)):
            raise ValueError(f"{name}: single-class family partition")

    # the accession rule removes training rows only where a held-out set spans
    # several targets, which here is the three E3-defined folds: its effect there
    # is measured against the declaration that carries it
    e3_rows = {g: (int(train_mask(te, c, constituent=True).sum()),
                   int(train_mask(te, c, constituent=False).sum()))
               for g, te in folds_e3(c)}
    if e3_rows != CONSTITUENT_EFFECT_E3_ROWS:
        raise ValueError(
            f"the accession rule leaves {e3_rows} training rows on the E3-defined "
            f"folds, not the declared {CONSTITUENT_EFFECT_E3_ROWS}: the corpus or "
            f"the rule changed. Re-measure and update CONSTITUENT_EFFECT_E3_ROWS "
            f"in src/cohort.py and the figures the README quotes from it.")

    def check_cv(folds):
        for te in folds:
            tr = ~np.isin(c["smi"], c["smi"][te])
            if len(np.unique(c["y"][tr])) != 2 or len(np.unique(c["y"][te])) != 2:
                raise ValueError("Invalid compound-disjoint CV partition")

    sfolds, _ = scaffold_folds(c["smi"].tolist())
    check_cv(sfolds)
    for seed in CANONICAL:
        check_cv([
            te for _, te in StratifiedKFold(
                n_splits=5, shuffle=True, random_state=seed
            ).split(np.zeros(len(c["y"])), c["y"])
        ])

    secondary = load(
        data="data/tpddb_dc50.csv",
        gates=dict(GATES)
    )
    if (len(secondary["df"]), int(secondary["y"].sum()),
        len(secondary["cohort"])) != (1621, 1210, 12):
        raise ValueError("Incorrect TPDdb cohort")

    print("CPU preflight passed.", flush=True)
    return packages, sorted(c["cohort"])


def cuda_check():
    import numpy as np
    import torch
    from experiments.script_07_graph_heads import (
        mol_to_graph, GIN, BondMPNN, DataLoader)
    from experiments.script_15_hpo_search import train_and_predict
    from experiments.script_18_hpo_reevaluate import FixedTrial

    if not torch.cuda.is_available():
        raise RuntimeError("Complete reproduction requires CUDA")
    device = torch.device("cuda")
    seed_torch(CANONICAL[0])

    graphs = [mol_to_graph(s, y=y) for s, y in (("CCO", 0), ("CCN", 1))]
    batch = next(iter(DataLoader(graphs, batch_size=2))).to(device)
    atom_dim = graphs[0].x.shape[1]
    bond_dim = graphs[0].edge_attr.shape[1]

    for model in (GIN(in_dim=atom_dim),
                  BondMPNN(atom_dim=atom_dim, bond_dim=bond_dim)):
        model = model.to(device)
        logits = model(batch)
        loss = torch.nn.functional.binary_cross_entropy_with_logits(
            logits, batch.y)
        loss.backward()
        if not torch.isfinite(loss):
            raise RuntimeError("Nonfinite graph smoke-test loss")

    rng = np.random.RandomState(CANONICAL[0])
    X = rng.normal(size=(40, 14)).astype(np.float32)
    y = np.array([0, 1] * 20)
    groups = np.array([f"train_{i}" for i in range(len(X))])
    te = X[:4].copy()
    test_groups = np.array([f"test_{i}" for i in range(len(te))])
    dims = dict(mol=8, prot=4, e3=2, aux=2, normalize=True,
                use_activity_transfer=False)

    for fusion in ("early_concat", "two_tower_late",
                   "gated_fusion", "scalar_dot_gate"):
        params = dict(
            head_type="mlp", fusion=fusion, mlp_hidden=64,
            mlp_dropout=0.1, mlp_lr=0.001, mlp_weight_decay=0.0,
            mlp_epochs=50, mlp_patience=5, mlp_batch_size=32
        )
        if fusion == "early_concat":
            params["mlp_layers"] = 1
        trial = FixedTrial(params)
        prob = train_and_predict(
            trial, X, y, te, dims, 42, device, groups, test_groups)
        trial.check_used()
        if len(prob) != len(te) or not np.isfinite(prob).all():
            raise ValueError(f"Invalid neural output: {fusion}")

    trial = FixedTrial(dict(
        head_type="scalar_e3_gate", gate_lr=0.001, gate_dropout=0.1))
    prob = train_and_predict(
        trial, X, y, te, dims, 42, device, groups, test_groups)
    trial.check_used()
    if not np.isfinite(prob).all():
        raise ValueError("Invalid E3-gate output")

    torch.cuda.synchronize()
    gpu = torch.cuda.get_device_name(0)
    print("CUDA preflight passed:", gpu, flush=True)
    return dict(name=gpu, torch=str(torch.__version__), cuda=torch.version.cuda)


def run_pass(script, *args):
    env = dict(
        os.environ, PYTHONPATH=str(Path.cwd()),
        PYTHONHASHSEED=str(CANONICAL[0]),
        CUBLAS_WORKSPACE_CONFIG=":4096:8"
    )
    subprocess.run([sys.executable, "experiments/" + script, *args],
                   env=env, check=True)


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
    return 'retained' if name == 'cell_1000' else f'{name}__retained'

def _cell(cid):
    m, w_, a, k = (int(x) for x in cid)
    return dict(morgan=bool(m), transfer=bool(w_), admet_ai=bool(a),
                k=5 if k else 0, reps=5)

# the registry of engine arms: (name, spec, fold source, split label)
ARMS = ([(f'cell_{c}', _cell(c), None, None) for c in CELLS]
        + [(f'fewshot_k{k}', dict(morgan=True, transfer=True, admet_ai=True, k=k, reps=5),
            None, None) for k in (1, 3, 10)]
        + [(f'fewshot_k{k}_random',
            dict(morgan=True, transfer=True, admet_ai=True, k=k, reps=5, shots='random'),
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
           ('lofo', dict(morgan=True, exclusions=dict(family=True)),
            'lofo', 'lofo_family_excluded'),
           ('cross_e3', dict(morgan=True, exclusions=dict(constituent=False)),
            'e3', 'cross_e3_recruited_ligase_group'),
           ('chemberta', dict(morgan=False, chemberta=True), None, None),
           ('morgan_esm', dict(morgan=True, esm=True), None, None)])

GRAPH_ARMS = ("gin", "bond_mpnn")
PROTOCOL_HEADS = ("rf", "xgb", "gin", "bond_mpnn")
# the step registry beyond the engine arms: (script, the artefacts it writes),
# in execution order. main() runs exactly these, and expected_artefacts()
# derives the inventory of a complete run from them.
STEPS = (
    ("script_03_corpus.py", ["corpus"]),
    ("script_04_similarity.py", ["similarity", "similarity_sweep"]),
    ("script_06_overlap.py", ["overlap"]),
    ("script_09_calibration.py", ["calibration"]),
    ("script_10_temporal.py", ["temporal"]),
    ("script_11_nonkinase.py", ["nonkinase"]),
    ("script_12_plm_scaling.py", ["plm_scaling"]),
    ("script_13_cohort_cells.py", ["cohort_cells"]),
    ("script_14_cross_publication.py", ["cross_publication"]),
    ("script_08_contrasts.py",
     ["contrasts", "multiplicity", "equivalence", "arm_contrasts"]),
    ("script_19_cohortsens.py", ["cohort_sensitivity"]),
    ("script_21_tpddb.py", ["tpddb_dc50"]),
    # last: the table step reads every artefact above, the eight that no other
    # step and no figure reads included, so it cannot precede any of them
    ("script_23_main_table.py", ["main_table"])
)
HPO_STEPS = (
    ("script_16_hpo_trials.py", "hpo_trials"),
    ("script_17_hpo_fanova.py", "hpo_fanova"),
    ("script_18_hpo_reevaluate.py", "hpo_reevaluation")
)
PREDICTIONS = ("cell_1000_predictions", "retained_predictions")
STUDY_BLOCKS = ("hpo_studies", *(f"hpo_study_seed{seed}" for seed in STUDY))


def arm_stems():
    """The artefact stem of every engine arm on every cohort it runs on."""
    return [_artefact(name, c[0]) for name, *_ in ARMS
            for c in (COHORTS if name in DUAL_COHORT else COHORTS[:1])]


def _protocols(head):
    return "protocols" if head == "rf" else f"protocols_{head}"


def expected_artefacts():
    """The JSON artefacts a complete run leaves in results/, by filename, derived
    from the registries above and from nothing on disk."""
    stems = [*arm_stems(), *GRAPH_ARMS, *map(_protocols, PROTOCOL_HEADS),
             *(n for _, names in STEPS for n in names),
             *(n for _, n in HPO_STEPS), *PREDICTIONS, "figure_statistics"]
    if len(stems) != len(set(stems)):
        raise ValueError("The step registry declares an artefact twice")
    return sorted(f"{stem}.json" for stem in stems)


# the inventory the manuscript and the README state, as literals. The gates below
# prove the run against the registries, which are derived from ARMS and STEPS, so
# adding or removing an arm would move both sides together and change the stated
# counts silently; these literals are what fails instead.
DECLARED = dict(arms=38, arm_stems=43, artefacts=72, blocks=77, figures=7)


def check_declared():
    """Raise unless the registries hold exactly the declared inventory."""
    got = dict(arms=len(ARMS), arm_stems=len(arm_stems()),
               artefacts=len(expected_artefacts()), blocks=len(expected_blocks()),
               figures=len(FIGURES))
    if got != DECLARED:
        raise ValueError(
            f'the step registry declares {got}, not the {DECLARED} the README and '
            f'the manuscript state: the arm or step set changed, so every stated '
            f'count is wrong. Re-derive them and update DECLARED.')


def expected_blocks():
    """The blocks of the reproduction document: one per artefact, the frozen
    study blocks, and the environment and completion records."""
    return sorted(["environment", "completion", *STUDY_BLOCKS,
                   *(n.removesuffix(".json") for n in expected_artefacts())])


def run_core(record):
    from src.cohort import load, folds_e3, folds_from_file
    from src.data_utils import compute_morgan, load_admet_ai
    from src.engine import run

    c = load()
    Xa = load_admet_ai()
    cache = {}
    sources = {
        "lofo": lambda: folds_from_file(c, "data/lofo_folds.json"),
        "e3": lambda: folds_e3(c),
        "retained": lambda: [(t, c["tg"] == t) for t in c["eligible"]]
    }

    for name, spec, src, split in ARMS:
        cohorts = COHORTS if name in DUAL_COHORT else (
            ("primary", src, spec.get("exclusions", {}), split),)

        for cname, csrc, cexcl, csplit in cohorts:
            aspec = dict(spec, exclusions=cexcl) if cexcl else spec
            stem = _artefact(name, cname)
            path = f"{R}/{stem}.json"
            key = (spec.get("radius", 2), spec.get("nbits", 2048))
            if key not in cache:
                cache[key] = compute_morgan(
                    c["smi"], radius=key[0], nbits=key[1])

            print(stem, flush=True)
            run(name, aspec, c, cache[key], Xa, CANONICAL,
                out=path, store=name == "cell_1000", split=csplit,
                folds=sources[csrc]() if csrc else None,
                cohort_name=cname)
            record(stem, result(path))


def verify_panel(targets):
    expected = set(targets)
    for name in (*PANEL, "gin", "bond_mpnn"):
        d = result(f"{R}/{name}.json")
        if set(d["per_target"]) != expected or d["_meta"]["seeds"] != CANONICAL:
            raise ValueError(f"{name}: target or seed mismatch")

    for name in ("protocols", "protocols_xgb", "protocols_gin", "protocols_bond_mpnn"):
        for split in result(f"{R}/{name}.json")["per_seed"].values():
            if set(split) != set(map(str, CANONICAL)):
                raise ValueError(f"{name}: seed mismatch")
            if any(set(d["per_target"]) != expected for d in split.values()):
                raise ValueError(f"{name}: target mismatch")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--preflight", action="store_true")
    parser.add_argument("--verify-inputs", action="store_true",
                        help="standard-library-only check of the input manifest, "
                             "the declared counts and the artefact inventory")
    parser.add_argument("--cuda-check", action="store_true")
    parser.add_argument("--hpo-search", action="store_true",
                        help="regenerate the two HPO studies and freeze their digests")
    parser.add_argument("--verify-against", metavar="DIR",
                        help="compare this results directory against a reference one")
    args = parser.parse_args()
    os.chdir(Path(__file__).resolve().parent)

    if args.verify_inputs:
        verify_inputs()
        return

    if args.verify_against:
        verify_against(args.verify_against)
        return

    packages, targets = preflight()
    if not args.hpo_search:
        verify_studies()

    if args.preflight and not args.cuda_check:
        return
    gpu = cuda_check()
    if args.cuda_check:
        return

    if args.hpo_search:
        from experiments.script_15_hpo_search import add_search_args, run_search
        run_search(add_search_args(argparse.ArgumentParser()).parse_args([]))
        verify_studies()
        return

    root = Path(R)
    if root.exists() and any(
        p.is_file() and p.name != ".gitkeep" for p in root.rglob("*")
    ):
        raise FileExistsError("Results directory must be empty")
    root.mkdir(exist_ok=True)

    from experiments.script_15_hpo_search import STUDY, STUDY_DIR, read_study
    from experiments.script_07_graph_heads import merge
    from experiments.script_20_figures import main as render

    hashes = {
        str(p): digest(p)
        for p in [Path("reproduce.py"), Path("requirements.txt"),
                  *sorted(Path("src").glob("*.py")),
                  *sorted(Path("experiments").glob("*.py"))]
    }

    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    report = root / f"reproduce_{stamp}.txt"
    started = time.monotonic()

    with report.open("x") as f:
        recorded = []

        def record(name, data):
            recorded.append(name)
            f.write(f"\n=== {name} ===\n")
            for path, value in flatten(data):
                f.write(f"{path} {value}\n")
            f.flush()

        def experiment(script, outputs, *args):
            run_pass(script, *args)
            for name in outputs:
                record(name, result(f"{R}/{name}.json"))

        record("environment", dict(
            python=sys.version, packages=packages, gpu=gpu,
            seeds=CANONICAL, code_sha256=hashes,
            input_manifest_sha256=digest("data/v2_manifest.json"),
            fold_sha256={
                str(p): digest(p)
                for p in sorted(Path("data").glob("*folds.json"))
            }
        ))

        run_core(record)

        with tempfile.TemporaryDirectory() as td:
            run_pass("script_07_graph_heads.py", "--output", f"{td}/graphs.json")
            merge(td, outdir=R)

        for name in GRAPH_ARMS:
            record(name, result(f"{R}/{name}.json"))

        for head in PROTOCOL_HEADS:
            experiment("script_05_protocols.py", [_protocols(head)], head)

        verify_panel(targets)

        for script, names in STEPS:
            experiment(script, names)

        if result(f"{R}/tpddb_dc50.json")["n_targets_paired"] != 12:
            raise ValueError("Incomplete TPDdb evaluation")

        xp = read_json("data/v2_manifest.json")["cross_publication_eligibility"]
        meta = result(f"{R}/cross_publication.json")["_meta"]
        if (meta["n_targets"], meta["n_paired_folds"]) != (
                xp["n_cross_publication_targets"],
                xp["n_qualifying_paper_holdouts"]):
            raise ValueError("Incomplete cross-publication evaluation")

        record("hpo_studies", read_json("data/v2_manifest.json")["studies"])

        # the study summary, then one line per trial: flatten() leaves a list of
        # dicts as one JSON value per item, so each trial's parameters, seed and
        # objective are a single line rather than a line per parameter. The
        # digest-gated study database stays the authoritative per-trial record
        for seed in STUDY:
            study = read_study(seed)
            best = study.best_trial
            states = sorted({t.state.name for t in study.trials})
            record(f"hpo_study_seed{seed}", dict(
                attributes=study.user_attrs,
                n_trials=len(study.trials),
                trial_states={s: sum(t.state.name == s for t in study.trials)
                              for s in states},
                best_value=best.value, best_trial=best.number,
                best_params=best.params, best_attributes=best.user_attrs,
                per_trial_source=f"{STUDY_DIR}/hpo_v2_seed{seed}.db",
                trials=[dict(number=t.number, state=t.state.name, value=t.value,
                             params=t.params, attributes=t.user_attrs)
                        for t in study.trials]
            ))

        for script, name in HPO_STEPS:
            experiment(script, [name])

        configs = result(f"{R}/hpo_reevaluation.json")["configs"]
        if len(configs) != 10 or any(
            set(d["per_target"]) != set(targets) or d["n_seeds"] != len(CANONICAL)
            for d in configs
        ):
            raise ValueError("Incomplete HPO full-cohort evaluation")

        for name in PREDICTIONS:
            record(name, result(f"{R}/{name}.json"))

        render()
        record("figure_statistics", result(f"{R}/figure_statistics.json"))
        for name in FIGURES:
            with open(root / "figures" / name, "rb") as pdf:
                if pdf.read(4) != b"%PDF":
                    raise ValueError(f"Invalid figure: {name}")

        # the inventory gate: the artefacts on disk, the figures and the blocks
        # of this document are exactly the ones the registry declares, by name
        written = sorted(p.name for p in root.glob("*.json"))
        figures = sorted(p.name for p in (root / "figures").iterdir())
        blocks = sorted([*recorded, "completion"])
        for label, got, want in (
            ("artefacts", written, expected_artefacts()),
            ("figures", figures, sorted(FIGURES)),
            ("document blocks", blocks, expected_blocks())
        ):
            if got != want:
                raise ValueError(
                    f"Undeclared or missing {label}: "
                    f"{sorted(set(got) ^ set(want)) or 'a duplicate'}")

        verify_data()
        for name, expected in hashes.items():
            if digest(name) != expected:
                raise ValueError(f"Source changed during reproduction: {name}")

        record("completion", dict(
            elapsed_s=time.monotonic()-started,
            artefact_sha256={
                str(p): digest(p) for p in sorted(root.rglob("*"))
                if p.is_file() and p != report
            }
        ))

    print("Reproduction complete:", report)


if __name__ == "__main__":
    main()
