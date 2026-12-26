"""Prepare the primary PROTAC-8K and supplementary TPDdb cohorts."""
import argparse
import csv
import hashlib
import io
import json
import re
import shutil
import sys
import tempfile
import zipfile
from collections import Counter, defaultdict
from decimal import Decimal
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd
from rdkit import Chem

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from experiments.script_22_admet_ai import (  # noqa: E402
    ADMET_AI_VERSION, EXCLUDED, RETAINED)

N_PRIMARY = 3181
RAW_SHA = "3d9de37d36d6986b181fb1bdcd416809311325fabc636c839c3d6b979ebc6b6a"
ARCHIVE_MD5 = "25cb9d8c1718ba2d18871a4d525d53b5"

LEGACY_HASHES = {
    "protac_bench.csv": "6d273d9fbfb1921f5b2da9ba94a74d46fe787ffd3f6a766058c8d1c3c76d30fa",
    "row_provenance.csv": "58e83d08c3bf195243ed8726bb6009c39256da0af685bedcab3b4ec5243be945",
    "row_endpoints.csv": "6df2d91fd865493fe991809dbe37bb50c0207935ff720a5ca28e0ac084a5ef80",
    "embeddings/molformer_rows.npy": "135c5150f4a1faea85a6fa0d13f15ee09a4f654981e447f3625991dcb7f84f22",
}

# The ChemBERTa matrix is not inherited from the legacy copy: it was rebuilt over
# the primary rows at this revision by experiments/script_02_build_embeddings.py,
# a different checkpoint from the one earlier releases used. It is passed in with
# --chemberta, pinned by CHEMBERTA_SHA, staged unmodified, and its provenance
# record is written from CHEMBERTA rather than read from the legacy file.
CHEMBERTA_FILE = "chemberta_rows.npy"
CHEMBERTA_SHA = "d30e49e8f508934855e010758abbbd8d594ed6b1dac5d6fc55ee04309feecdc0"
CHEMBERTA = dict(model="DeepChem/ChemBERTa-100M-MLM",
                 revision="f5c45f44d3061f0346888f5c09db17ec1146d29d",
                 dim=768, rows=N_PRIMARY, maxlen=512, kind="molecule")

# The ADMET-AI block is built offline by experiments/script_22_admet_ai.py, whose
# ENDPOINTS table is the single declaration of the endpoints, their units and the
# excluded one. It is passed in with --admet-ai, pinned by ADMET_SHA and staged
# unmodified, so the manifest this script writes registers and gates it like
# every other frozen input and is the complete manifest the run verifies.
ADMET_FILE = "admet_ai_2_0_1_predicted_properties.csv"
ADMET_SHA = "841e93aea173de4ae3896c28336952d468e45319cfc92e970ef835732bef4e74"
ADMET_CHEMPROP = "2.3.1"
ADMET_SUPERSEDED_SHA = ("ca6aca9ecdca7bfb0a567fa9a6d29395c55585dd8b983e9327b6da4a3e8"
                        "ca18d")

# The primary binary labels are inherited from upstream curation; the rule was
# not documented upstream and was recovered by fitting conventions to the raw
# endpoint strings retained in the curation record. The counts are that audit's,
# measured over the curation record rather than over this release, and they are
# the reason the label rule is the leading alternative explanation of any ceiling
# measured through it.
PRIMARY_LABELS = dict(
    source="inherited verbatim from upstream curation; dc50_nm and dmax_pct are "
           "empty for every released row",
    recovered_rule="a positive label requires every clause carrying a "
                   "measurement to pass, at DC50 below 100 nM and Dmax at or "
                   "above 80%",
    recovery="fitted, not documented: the best of 120 conventions tried, three "
             "of which fall within 0.01 of it at a spread of 0.0528, so the "
             "thresholds are a selected maximum",
    audited_rows=1656,
    agreeing_rows=1626,
    contradicting_rows=30,
    contradicting_rows_under_any_monotone_reading=14,
    agreement_by_subset={"both endpoints": "780 of 794",
                         "DC50 only": "735 of 750",
                         "Dmax only": "111 of 112"},
    superseded_rule="the 2026-05 metadata defined a positive label as DC50 below "
                    "1000 nM or Dmax above 50%, which reproduces 475 of the 794 "
                    "rows carrying both endpoints",
    strict_conjunction="refuted by the DC50-only subset, where 363 of 750 rows "
                       "fall below 100 nM and 354 carry a positive label",
    audit_scope="the audited strings are the curation record's, which covers the "
                "superseded 10,748-row release; data/row_endpoints.csv retains "
                "the strings for 1,913 of this corpus's 3,181 rows, and the "
                "audit's per-subset counts are not recomputable from the "
                "released subset alone",
    consequence="the measurement rule is itself fitted, so a result measured "
                "through these labels cannot exclude the rule as its cause")


def digest(path, algorithm="sha256"):
    with open(path, "rb") as f:
        return hashlib.file_digest(f, algorithm).hexdigest()


@lru_cache(maxsize=None)
def canonical(s):
    mol = Chem.MolFromSmiles(s)
    return Chem.MolToSmiles(mol) if mol is not None else None


def classify_dc50(value):
    """Class 1: DC50 below 100 nM; class 0: at least 100 nM."""
    value = (value.strip().replace("≤", "<=").replace("≥", ">=")
             .replace("μ", "u").replace("µ", "u"))
    m = re.fullmatch(
        r"(<=|>=|<|>|=)?\s*(\d+(?:\.\d+)?|\.\d+)\s*(pM|nM|uM|mM|M)",
        value, re.I
    )
    if not m:
        return None

    op, number, unit = m.groups()
    v = Decimal(number) * {
        "pm": Decimal(".001"), "nm": 1,
        "um": 1000, "mm": 1000000, "m": 1000000000
    }[unit.lower()]

    if op in (None, "="):
        return int(v < 100)
    if op in ("<", "<="):
        return 1 if v < 100 or (v == 100 and op == "<") else None
    return 0 if v >= 100 else None


# Every protein matrix was built at this token context, so a longer sequence is
# truncated to its N-terminal residues and its pooled vector describes that
# prefix alone. The count and the accessions are measured from the staged
# sequences below rather than left implicit in the maxlen field.
PROTEIN_CONTEXT = 1022
RARE_RESIDUES = "UZOB"


def protein_truncation(sequences, corpus_targets):
    """The truncation record of the protein matrices: which deposited sequences
    the context cuts, by how much, and how many of them are corpus targets."""
    cut = {t: len(s) for t, s in sorted(sequences.items())
           if len(s) > PROTEIN_CONTEXT}
    return dict(
        context=PROTEIN_CONTEXT,
        rule="a sequence longer than the context is truncated to its N-terminal "
             "residues and the pooled vector describes that prefix alone: ESM-2 "
             "through the tokenizer's truncation=True, max_length=1022, two "
             "positions of which are the <cls> and <eos> tokens, so 1020 "
             "residues are retained; ProstT5 by slicing the sequence to its "
             "first 1022 residues",
        n_sequences=len(sequences), n_truncated=len(cut),
        n_corpus_targets=len(corpus_targets),
        n_corpus_targets_truncated=sum(t in cut for t in corpus_targets),
        longest_sequence=max(len(s) for s in sequences.values()),
        truncated_lengths=cut,
        truncated_corpus_targets=sorted(t for t in corpus_targets if t in cut),
        consequence="the truncation is common-mode across every protein matrix "
                    "here, since all of them use the same context, so on the "
                    "truncated targets a comparison between protein encoders or "
                    "across the ESM-2 scale ladder is a comparison of "
                    "N-terminal-prefix representations; a per-target protein "
                    "signal carried outside the retained prefix is absent from "
                    "every one of them")


def prostt5_input(sequences):
    """What the ProstT5 matrix was built from. The Rostlab/ProstT5 model card
    prepends <AA2fold> to amino-acid input and maps rare residues to X; the
    deposited matrix has neither, so it is recorded as the matrix it is."""
    rare = {t: "".join(sorted({c for c in s if c in RARE_RESIDUES}))
            for t, s in sorted(sequences.items())
            if any(c in RARE_RESIDUES for c in s)}
    return dict(
        prefix=None,
        prefix_declared_by_the_model_card="<AA2fold>",
        effect="prostt5_targets.npy was built without the <AA2fold> prefix the "
               "Rostlab/ProstT5 model card prepends to an amino-acid sequence "
               "('if you want to embed AAs, you need to prepend "
               "\"<AA2fold>\"'), the token that tells the bilingual encoder "
               "which of its two alphabets it is reading, so the matrix is an "
               "unprefixed-input embedding and not the model card's; it is a "
               "searched level of the hyperparameter search and is read only "
               "where that search selects it",
        residue_separation="satisfied: the residues are passed as one token per "
                           "residue (is_split_into_words), which is what the "
                           "card's whitespace join does",
        rare_residue_mapping=f"not applied: the card maps [{RARE_RESIDUES}] to "
                             f"X; the deposited sequences carry "
                             + (", ".join(f"{t} ({v})" for t, v in rare.items())
                                or "no such residue"),
        citation="https://huggingface.co/Rostlab/ProstT5",
        builder="experiments/script_02_build_embeddings.py encode_t5_protein")


def admet_ai_block():
    """The manifest's record of the registered ADMET-AI block, read from the
    builder's own ENDPOINTS table so the manifest cannot diverge from it."""
    return dict(
        file=ADMET_FILE,
        method=f"ADMET-AI {ADMET_AI_VERSION} (chemprop {ADMET_CHEMPROP}) predicted "
               f"ADMET properties, built by experiments/script_22_admet_ai.py "
               f"from the corpus canonical smiles column in corpus order; no "
               f"clipping, imputation or probability conversion",
        rows=N_PRIMARY,
        endpoints_considered=len(RETAINED) + len(EXCLUDED),
        endpoints_retained=len(RETAINED),
        columns=list(RETAINED),
        units={name: spec[2] for name, spec in RETAINED.items()},
        excluded_endpoints=dict(EXCLUDED),
        supersedes=f"admet_scores.csv, the seven historical ADMET cascade scores "
                   f"on [0, 1] whose generating pipeline was not recovered. That "
                   f"file is no longer part of the release and is no longer "
                   f"registered or digest-gated here; its sha256 was "
                   f"{ADMET_SUPERSEDED_SHA}")


def label_conflicts(primary):
    """The (canonical SMILES, target) pairs of the staged primary table whose
    rows carry different labels. Recorded, not resolved: no row is dropped,
    relabelled or merged here or anywhere in the suite, and the per-fold detail
    is written by experiments/script_03_corpus.py into results/corpus.json."""
    rows = {}
    for i, key in enumerate(zip(primary.smiles, primary.target_uniprot)):
        rows.setdefault(key, []).append(i)
    labels = [int(v) for v in primary.label]
    pairs = [dict(target_uniprot=t, pb_index=idx,
                  labels=sorted({labels[i] for i in idx}))
             for (s, t), idx in rows.items()
             if len({labels[i] for i in idx}) > 1]
    return dict(
        definition="rows sharing a canonical SMILES and a target_uniprot but "
                   "carrying different binary labels",
        n_pairs=len(pairs),
        n_rows=sum(len(p["pb_index"]) for p in pairs),
        pairs=pairs,
        resolution="none: the rows are retained and scored as they stand. "
                   "results/corpus.json records which primary folds hold them, "
                   "how many test rows of each fold they are, and the options "
                   "for resolving them with their costs; reproduce.py asserts "
                   "the count before any model is fitted")


def secondary(legacy, main, activity):
    ids = {}
    repeated_headers = 0

    with open(main) as f:
        for r in csv.DictReader(f, delimiter="\t"):
            key = r["TPD ID"]
            if key == "TPD ID" and r["SMILES"] == "SMILES":
                repeated_headers += 1
                continue

            smi = canonical(r["SMILES"])
            if smi is None:
                raise ValueError(f"Invalid source SMILES: {key}")
            if key in ids and ids[key] != smi:
                raise ValueError(f"Conflicting source compound ID: {key}")

            ids[key] = smi

    print("Repeated TPDdb headers:", repeated_headers, flush=True)

    rows = legacy.iloc[N_PRIMARY:]
    keys = [(canonical(s), t)
            for s, t in zip(rows.smiles, rows.target_uniprot)]

    if len(set(keys)) != len(keys) or any(s is None for s, _ in keys):
        raise ValueError("Invalid or duplicate historical TPDdb keys")

    keyset = set(keys)
    observed = defaultdict(set)
    activity_keys, dc50_keys = set(), set()

    with open(activity) as f:
        for r in csv.DictReader(f, delimiter="\t"):
            for t in r["Target IDs"].split("/"):
                key = ids.get(r["TPD ID"]), t.strip().split("-")[0]

                if key not in keyset:
                    continue

                activity_keys.add(key)

                if not re.match(r"\s*DC50(?:$|[\W_])",
                                r["Activity Type"], re.I):
                    continue

                dc50_keys.add(key)
                label = classify_dc50(r["Activity"])

                if label is not None:
                    observed[key].add(label)

    records = [
        (s, t, next(iter(observed[s, t])))
        for s, t in keys if len(observed.get((s, t), ())) == 1
    ]

    result = pd.DataFrame(
        records, columns=["smiles", "target_uniprot", "label"]
    )

    g = result.groupby("target_uniprot").label.agg(["size", "mean"])
    eligible = g[(g["size"] >= 10) & g["mean"].between(.1, .9)]

    audit = dict(
        candidate_pairs=len(keys),
        no_activity=len(keys)-len(activity_keys),
        no_dc50=len(activity_keys-dc50_keys),
        uninterpretable=len(dc50_keys-set(observed)),
        contradictory=sum(len(v) > 1 for v in observed.values()),
        retained=len(result),
        active=int(result.label.sum()),
        targets=len(g),
        eligible_targets=len(eligible),
        eligible_rows=int(eligible["size"].sum())
    )

    print("TPDdb audit:", json.dumps(audit), flush=True)

    expected = (1621, 1210, 23, 12, 931)
    actual = tuple(audit[k] for k in (
        "retained", "active", "targets", "eligible_targets", "eligible_rows"
    ))

    if actual != expected:
        raise ValueError(
            f"DC50 audit mismatch: expected {expected}, observed {actual}"
        )

    profile = {
        t: (len(g), int(g.label.sum()))
        for t, g in result.groupby("target_uniprot")
        if t in eligible.index
    }

    print("Eligible targets (rows, positives):", profile, flush=True)
    audit["eligible_target_profile"] = profile

    return result, audit



def publication_provenance(original, flat, years_path):
    from bisect import bisect_left, bisect_right

    def target(s):
        return tuple(sorted(set(
            re.split(r"[/,;|\s]+", s.strip().upper())
        )))

    def doi(s):
        return re.sub(
            r"^(?:https?://(?:dx\.)?doi\.org/|doi:\s*)",
            "", str(s).strip().lower()
        )

    raw_keys = [
        (i, y, canonical(s), target(t))
        for i, y, s, t in zip(
            original["Compound ID"],
            original.Label,
            original.Smiles,
            original.Uniprot
        )
    ]

    retained_keys = [
        (i, y, canonical(s), target(t))
        for i, y, s, t in zip(
            flat.compound_id,
            flat.label,
            flat.canonical_smiles,
            flat.target_uniprot
        )
    ]

    positions = {}
    for i, key in enumerate(raw_keys):
        positions.setdefault(key, []).append(i)

    missing = [
        (i, key[0], key[1], key[3])
        for i, key in enumerate(retained_keys)
        if key not in positions
    ]

    print("Unmatched complete record identities:", len(missing))
    if missing:
        print("Examples:", missing[:10])
        raise ValueError("Source record identity mismatch")

    earliest = []
    cursor = -1

    for key in retained_keys:
        loc = positions[key]
        j = bisect_right(loc, cursor)
        if j == len(loc):
            raise ValueError("Retained rows are not an ordered source subset")
        cursor = loc[j]
        earliest.append(cursor)

    latest = []
    cursor = len(raw_keys)

    for key in reversed(retained_keys):
        loc = positions[key]
        j = bisect_left(loc, cursor) - 1
        if j < 0:
            raise ValueError("Reverse source alignment failed")
        cursor = loc[j]
        latest.append(cursor)

    latest.reverse()

    years = {}

    for d, y in json.loads(years_path.read_text()).items():
        d = doi(d)

        if y is None or y == "":
            continue

        year = int(float(y))
        if float(y) != year or not 1900 <= year <= 2026:
            raise ValueError(f"Invalid publication year: {d}, {y}")

        if d in years and years[d] != year:
            raise ValueError(f"Conflicting publication years: {d}")

        years[d] = year

    rows = []
    ambiguous = []

    for i, key in enumerate(retained_keys):
        candidates = [
            j for j in positions[key]
            if earliest[i] <= j <= latest[i]
        ]

        dois = {
            doi(original.iloc[j]["Article DOI"])
            for j in candidates
        }

        if len(dois) != 1 or "" in dois:
            ambiguous.append((i, key[0], sorted(dois)))
            continue

        d = next(iter(dois))

        rows.append(dict(
            pb_index=i,
            doi=d,
            pub_year=years.get(d),
            source_row=(
                int(original.index[candidates[0]])
                if len(candidates) == 1 else None
            ),
            source_candidate_count=len(candidates)
        ))

    print("Ambiguous publication assignments:", len(ambiguous))

    if ambiguous:
        print("Examples:", ambiguous[:10])
        raise ValueError("Publication identity is not unique")

    p = pd.DataFrame(rows)

    if len(p) != len(flat):
        raise ValueError("Publication row count mismatch")

    composite = int(p.doi.str.contains(";").sum())

    audit = dict(
        rows=len(p),
        papers=int(p.doi.nunique()),
        missing_year=int(p.pub_year.isna().sum()),
        nonunique_source_positions=int(
            (p.source_candidate_count > 1).sum()
        ),
        corrections=dict(
            method="the DOI is re-derived from the digest-pinned upstream "
                   "'Article DOI' column by (compound id, label, canonical SMILES, "
                   "accession set) identity plus an order-preserving position "
                   "alignment, so publication assignment rests partly on source-row "
                   "order rather than on external verification of any row",
            composite_doi=dict(
                n_rows=composite,
                handling="the upstream two-DOI string is carried verbatim and treated "
                         "as a single holdout identity; cross-publication training "
                         "excludes every shared constituent DOI. No year table key "
                         "matches it, so those rows carry no pub_year")

        )
    )

    return p, audit


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--legacy-data", type=Path, required=True)
    ap.add_argument("--chemberta", type=Path, required=True,
                    help=f"the {CHEMBERTA['rows']}-row {CHEMBERTA_FILE} built at "
                         f"{CHEMBERTA['model']} revision {CHEMBERTA['revision']}")
    ap.add_argument("--admet-ai", type=Path, required=True,
                    help=f"the {N_PRIMARY}-row {ADMET_FILE} built by "
                         f"experiments/script_22_admet_ai.py")
    ap.add_argument("--protac8k-zip", type=Path, required=True)
    ap.add_argument("--flat", type=Path, required=True)
    ap.add_argument("--doi-years", type=Path, required=True)
    ap.add_argument("--tpddb-main", type=Path, required=True)
    ap.add_argument("--tpddb-activity", type=Path, required=True)
    ap.add_argument("--out", type=Path, default=Path("data_v2"))
    a = ap.parse_args()

    if a.out.exists():
        raise FileExistsError(a.out)

    for name, expected in LEGACY_HASHES.items():
        if digest(a.legacy_data / name) != expected:
            raise ValueError(f"Legacy hash mismatch: {name}")

    if digest(a.chemberta) != CHEMBERTA_SHA:
        raise ValueError(f"Unexpected {CHEMBERTA_FILE}: {a.chemberta}")

    if digest(a.admet_ai) != ADMET_SHA:
        raise ValueError(f"Unexpected {ADMET_FILE}: {a.admet_ai}")

    if digest(a.protac8k_zip, "md5") != ARCHIVE_MD5:
        raise ValueError("Unexpected PROTAC-8K archive")

    with zipfile.ZipFile(a.protac8k_zip) as z:
        raw = z.read("PROTAC-8K/protac.csv")

    if hashlib.sha256(raw).hexdigest() != RAW_SHA:
        raise ValueError("Unexpected PROTAC-8K source CSV")

    original = pd.read_csv(io.BytesIO(raw), dtype=str, keep_default_na=False)
    flat = pd.read_csv(a.flat, dtype=str, keep_default_na=False)
    flat = flat[flat.label.isin(("0", "1"))].reset_index(drop=True)
    original = original[original.Label.isin(("0", "1"))]

    raw_counts = Counter(zip(original["Compound ID"], original.Label))
    retained = Counter(zip(flat.compound_id, flat.label))
    excluded = raw_counts - retained

    if (len(original) != 3260 or len(flat) != N_PRIMARY
            or retained - raw_counts or sum(excluded.values()) != 79):
        raise ValueError("Unexpected inherited labelled record selection")

    legacy = pd.read_csv(
        a.legacy_data / "protac_bench.csv",
        dtype=str, keep_default_na=False
    )
    primary = legacy.iloc[:N_PRIMARY].copy()

    left = list(zip(primary.smiles.map(canonical),
                    primary.target_uniprot, primary.label))
    right = list(zip(flat.canonical_smiles.map(canonical),
                     flat.target_uniprot, flat.label))

    if left != right or any(s is None for s, _, _ in left):
        raise ValueError("Primary row alignment mismatch")

    primary["source_smiles"] = primary.smiles
    primary["smiles"] = [s for s, _, _ in left]
    n_recanonicalized = int((primary.smiles != primary.source_smiles).sum())
    print("SMILES representations changed:", n_recanonicalized, flush=True)
    print("Original unique SMILES:", primary.source_smiles.nunique(), flush=True)
    print("Canonical unique SMILES:", primary.smiles.nunique(), flush=True)

    if Counter(primary.label) != {"0": 1983, "1": 1198}:
        raise ValueError("Unexpected primary label distribution")

    print("PROTAC-8K:", dict(Counter(primary.label)), flush=True)
    print("Excluded labelled records:", sum(excluded.values()), flush=True)

    publication, publication_audit = publication_provenance(
        original, flat, a.doi_years
    )
    print('Publication audit:', publication_audit, flush=True)
    tpd, audit = secondary(legacy, a.tpddb_main, a.tpddb_activity)

    with tempfile.TemporaryDirectory(
        dir=a.out.parent, prefix=".v2-"
    ) as tmp:
        stage = Path(tmp) / "data"
        stage.mkdir()

        primary.to_csv(stage / "protac_bench.csv", index=False)
        tpd.to_csv(stage / "tpddb_dc50.csv", index=False)
        # the ADMET-AI block is staged, not rebuilt: its builder runs in a
        # separate environment (script_22), and staging it here is what puts it
        # under the manifest's digest gate
        shutil.copyfile(a.admet_ai, stage / ADMET_FILE)

        endpoints = pd.read_csv(a.legacy_data / "row_endpoints.csv")

        if (not endpoints.pb_index.is_unique
                or not endpoints.pb_index.between(0, len(legacy)-1).all()):
            raise ValueError("Invalid endpoint indices")

        endpoints.loc[endpoints.pb_index < N_PRIMARY].to_csv(
            stage / "row_endpoints.csv", index=False
        )

        publication.to_csv(stage / "row_provenance.csv", index=False)
        # admet_scores.csv is no longer staged or inherited from the legacy
        # copy: the historical cascade block left the release, replaced by the
        # six-endpoint ADMET-AI 2.0.1 block that
        # experiments/script_22_admet_ai.py builds offline.

        flat[["compound_id", "label"]].assign(
            pb_index=np.arange(N_PRIMARY)
        ).to_csv(stage / "primary_row_ids.csv", index=False)

        pd.DataFrame(
            [(i, y, n) for (i, y), n in sorted(excluded.items())],
            columns=["compound_id", "label", "count"]
        ).to_csv(stage / "excluded_labelled_records.csv", index=False)

        shutil.copyfile(
            a.legacy_data / "target_sequences.json",
            stage / "target_sequences.json"
        )

        ed = stage / "embeddings"
        ed.mkdir()
        old = a.legacy_data / "embeddings"
        ep = json.loads((old / "provenance.json").read_text())
        # dropped levels: their matrices leave the deposit with their manifest
        # entries. The ChemBERTa record is replaced in place by CHEMBERTA, whose
        # matrix comes from --chemberta rather than from the legacy copy.
        ep["matrices"] = {
            name: info for name, info in ep["matrices"].items()
            if name not in ("ankh_large_targets.npy", "prot_t5_xl_targets.npy")
        }
        ep["matrices"][CHEMBERTA_FILE] = dict(CHEMBERTA)

        for name, info in ep["matrices"].items():
            src = a.chemberta if name == CHEMBERTA_FILE else old / name
            m = np.load(src)
            if not np.isfinite(m).all():
                raise ValueError(f"{name}: non-finite embeddings")

            if name == CHEMBERTA_FILE:
                if len(m) != N_PRIMARY or m.shape[1] != CHEMBERTA["dim"]:
                    raise ValueError(f"{name}: shape mismatch")

                shutil.copyfile(src, ed / name)
            elif name.endswith("_rows.npy"):
                if len(m) != len(legacy):
                    raise ValueError(f"{name}: row count mismatch")

                np.save(ed / name, m[:N_PRIMARY])
                info["rows"] = N_PRIMARY
            else:
                shutil.copyfile(src, ed / name)

        shutil.copyfile(old / "target_ids.npy", ed / "target_ids.npy")
        ep["molecule_model"] = CHEMBERTA["model"]
        ep["molecule_revision"] = CHEMBERTA["revision"]
        ep["molecule_dim"] = CHEMBERTA["dim"]
        ep["molecule_maxlen"] = CHEMBERTA["maxlen"]
        ep["molecule_rows"] = N_PRIMARY
        ep["molecule_input_column"] = "source_smiles"
        sequences = json.loads((stage / "target_sequences.json").read_text())
        ep["protein_truncation"] = protein_truncation(
            sequences, sorted(set(primary.target_uniprot)))
        ep["prostt5_input"] = prostt5_input(sequences)
        (ed / "provenance.json").write_text(json.dumps(ep, indent=2))

        manifest = dict(
            primary="PROTAC-8K",
            primary_rows=N_PRIMARY,
            original_labelled=3260,
            n_recanonicalized=n_recanonicalized,
            excluded_labelled=79,
            excluded_labelled_criterion="the labelled upstream records whose 'Uniprot' field "
                                        "is blank: a blankness predicate over that one column "
                                        "of the digest-pinned source reproduces this set "
                                        "exactly (79 of 79 rows, 62 of 62 (compound id, label) "
                                        "keys) and is the only column of the 91 whose "
                                        "blankness does. No reason column or log records the "
                                        "curator's intent, and the predicate is the blank "
                                        "field rather than unmappability: two rows ('BRD4-L', "
                                        "compounds 330 and 4065) name a target that does map "
                                        "to an accession. The pipeline could not have admitted "
                                        "these rows in any case, since every fold is keyed on "
                                        "target_uniprot",
            excluded_labelled_records=[
                dict(compound_id=i, label=y, count=n)
                for (i, y), n in sorted(excluded.items())
            ],
            row_endpoints_line_endings="normalised from CRLF to LF; the csv fields are "
                                       "identical and the pre-normalisation sha256 is "
                                       "legacy_hashes['row_endpoints.csv']",
            raw_csv_sha256=RAW_SHA,
            flat_sha256=digest(a.flat),
            doi_years_sha256=digest(a.doi_years),
            publication_audit=publication_audit,
            tpddb_main_sha256=digest(a.tpddb_main),
            tpddb_activity_sha256=digest(a.tpddb_activity),
            tpddb_source=dict(
                name="TPDdb",
                url="https://tpddb.idrblab.net/download",
                doi="10.1093/nar/gkaf996",
                files=["PROTAC_main_table.txt", "PROTAC_activity.txt"],
                identification="tpddb_activity_sha256 equals the sha256 of the live "
                               "PROTAC_activity.txt (server Last-Modified 2025-10-20, "
                               "re-downloaded and hashed 2026-12-25). "
                               "tpddb_main_sha256 does not equal the live "
                               "PROTAC_main_table.txt, which the site replaced in place on "
                               "2026-11-19; the release these two tables were taken from is "
                               "therefore no longer retrievable upstream and no web archive "
                               "holds a copy, so the main table is pinned by digest only. "
                               "Corroboration beyond the digest: classify_dc50 over the live "
                               "activity table reproduces contradictory=41 exactly, and every "
                               "other secondary-cohort count sits below its release-wide "
                               "counterpart as the legacy key restriction requires"),
            admet_ai=admet_ai_block(),
            secondary=audit,
            legacy_hashes=LEGACY_HASHES,
            primary_labels=PRIMARY_LABELS,
            label_conflicts=label_conflicts(primary),
            files_completed_by="this script writes one files entry per staged "
                               "input; the five fold files are derived from the "
                               "staged corpus afterwards and their digests are "
                               "appended by `python experiments/"
                               "script_01_build_folds.py freeze`, and the two HPO "
                               "study digests by `reproduce.py --hpo-search` "
                               "under studies",
            files={
                p.relative_to(stage).as_posix():digest(p)
                for p in sorted(stage.rglob("*")) if p.is_file()
            }
        )

        (stage / "v2_manifest.json").write_text(json.dumps(manifest, indent=2))
        stage.rename(a.out)

    print("Prepared:", a.out)


if __name__ == "__main__":
    main()
