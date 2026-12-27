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
from experiments.script_01_build_folds import FOLD_FILES  # noqa: E402
from experiments.script_02_build_embeddings import (  # noqa: E402
    PROSTT5_INPUT, PROSTT5_RARE)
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

# The primary binary labels are inherited from upstream curation. The upstream
# deposit does document a rule, but it does not reproduce the inherited labels,
# so the rule recorded here was recovered by fitting conventions to the raw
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
    recovery="fitted, not taken from the deposit: the best of 120 conventions "
             "tried, three of which fall within 0.01 of it at a spread of "
             "0.0528, so the thresholds are a selected maximum",
    documented_upstream_rule="the PROTAC-8K deposit (zenodo.org/records/"
                             "14715718, read 2026-12-27) states 'A PROTAC is "
                             "considered to have low degradation activity if "
                             "DC50 is greater than or equal to 100 nM and Dmax "
                             "is below 80%', otherwise high degradation "
                             "activity. That rule is documented and it does not "
                             "reproduce the inherited labels: v2_label_audit "
                             "measures it over this corpus's retained endpoint "
                             "strings against the rule implemented here",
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


# Per-asset licence record. Every staged input belongs to one class, every class
# names the sources it derives from, and every source carries the terms its own
# page states, read there on the date below. A chain whose upstream terms forbid
# what a downstream grant permits is recorded as unresolved, not as a grant.
LICENCE_SOURCES = dict(
    protac_db=dict(
        name="PROTAC-DB 3.0",
        url="https://cadd.zju.edu.cn/protacdb/downloads",
        terms="bespoke download agreement, no open licence. Clause 2.4: 'you may "
              "not, in any way, re-distribute, disseminate, lend, or transfer "
              "the raw data obtained from the PROTAC-DB platform to third "
              "parties', and derivative data 'are limited to internal use only "
              "by yourself and members of your organization at the same site' "
              "without written authorisation from Tingjun Hou's Group of "
              "Zhejiang University"),
    protac8k=dict(
        name="DegradeMaster PROTAC-8K",
        url="https://zenodo.org/records/14715718",
        terms="CC BY 4.0 as deposited; the record states the data was collected "
              "from PROTAC-DB 3.0, so the deposit grants rights over derivative "
              "data its own upstream restricts"),
    tpddb=dict(
        name="TPDdb",
        url="https://tpddb.idrblab.net/download",
        terms="no licence or redistribution terms stated on the download, about, "
              "manual or index pages"),
    uniprot=dict(
        name="UniProtKB",
        url="https://www.uniprot.org/help/license",
        terms="CC BY 4.0"),
    admet_ai=dict(
        name=f"ADMET-AI {ADMET_AI_VERSION}",
        url="https://github.com/swansonk14/admet_ai",
        terms="MIT for the software; its training data are Therapeutics Data "
              "Commons datasets, licensed per dataset (CC BY 4.0, or recorded "
              "there as unspecified and asserted CC BY 4.0). None of the six "
              "retained endpoints is the one CC BY-NC-SA dataset on those pages"),
    this_repository=dict(
        name="PROTAC-Bench",
        url="https://github.com/ThorKlm/PROTAC-Bench",
        terms="MIT (LICENSE), which covers the code and the records this "
              "repository computes, not the third-party data they describe"),
)

UNRESOLVED = ("unresolved: redistribution of this file would redistribute "
              "derivative PROTAC-DB data, which clause 2.4 forbids without "
              "written authorisation, while the PROTAC-8K deposit it was taken "
              "from asserts CC BY 4.0. No resolution is claimed and no "
              "redistribution licence is granted here")

LICENCE_CLASSES = dict(
    corpus=dict(content="labels, SMILES, targets and row keys inherited from "
                        "PROTAC-8K, or an index over them",
                derives_from=["protac8k", "protac_db"], redistribution=UNRESOLVED),
    molecule_embedding=dict(
        content="a frozen matrix of molecule vectors computed from the corpus "
                "SMILES with a pinned checkpoint",
        derives_from=["protac8k", "protac_db"], redistribution=UNRESOLVED),
    protein_embedding=dict(
        content="a frozen matrix of protein vectors computed from the deposited "
                "UniProtKB sequences with a pinned checkpoint",
        derives_from=["uniprot"],
        redistribution="permitted with attribution under CC BY 4.0, the terms of "
                       "the sequences it derives from; the checkpoints that "
                       "produced it place no condition on their outputs"),
    sequences=dict(content="UniProtKB sequences for the corpus and search targets",
                   derives_from=["uniprot"],
                   redistribution="permitted with attribution under CC BY 4.0"),
    secondary=dict(content="the supplementary quantitative cohort, derived from "
                           "the two TPDdb tables",
                   derives_from=["tpddb"],
                   redistribution="unresolved: TPDdb states no terms, so no "
                                  "permission can be read from its pages either "
                                  "way"),
    admet=dict(content="predicted ADMET properties of the corpus molecules",
               derives_from=["admet_ai", "protac8k", "protac_db"],
               redistribution=UNRESOLVED),
    record=dict(content="a record this repository computes about the inputs: "
                        "digests, counts, provenance and row keys",
                derives_from=["this_repository"],
                redistribution="permitted under MIT; it carries no upstream "
                               "content beyond identifiers and counts"),
)

# model checkpoints: read from the Hugging Face Hub at the pinned revision and
# never redistributed here, so their terms bind the rebuild, not this deposit
LICENCE_CHECKPOINTS = {
    "DeepChem/ChemBERTa-100M-MLM": "mit",
    "facebook/esm2_t33_650M_UR50D": "mit (the repository now resolves to "
                                    "biohub/esm2_t33_650M_UR50D)",
    "facebook/esm2_t6_8M_UR50D": "mit",
    "facebook/esm2_t12_35M_UR50D": "mit",
    "facebook/esm2_t30_150M_UR50D": "mit",
    "facebook/esm2_t36_3B_UR50D": "mit",
    "Rostlab/ProstT5": "mit",
    "ibm-research/MoLFormer-XL-both-10pct": "apache-2.0",
}


def licences_block(staged, matrices):
    """The per-asset licence record, with one class per staged file. Raises when
    a staged file has no class, so a new input cannot enter the deposit without
    its terms, and when a class names a source that is not declared."""
    files = {}
    for name in staged:
        if name == "target_sequences.json":
            files[name] = "sequences"
        elif name == "tpddb_dc50.csv":
            files[name] = "secondary"
        elif name == ADMET_FILE:
            files[name] = "admet"
        elif name.endswith("_rows.npy"):
            files[name] = "molecule_embedding"
        elif name.endswith("_targets.npy"):
            files[name] = "protein_embedding"
        elif name.endswith("provenance.json") or name.endswith("target_ids.npy"):
            files[name] = "record"
        elif name.endswith(".csv") or name.endswith("folds.json"):
            files[name] = "corpus"
        else:
            raise ValueError(f"{name} has no licence class; declare one")
    unknown = {s for cls in LICENCE_CLASSES.values() for s in cls["derives_from"]
               } - set(LICENCE_SOURCES)
    if unknown:
        raise ValueError(f"undeclared licence sources: {sorted(unknown)}")
    undeclared = sorted({info.get("model") for info in matrices.values()}
                        - set(LICENCE_CHECKPOINTS))
    if undeclared:
        raise ValueError(f"checkpoints without declared terms: {undeclared}")
    return dict(
        verified="2026-12-27, from each source's own page",
        scope="the terms of every deposited file and of every model checkpoint "
              "the matrices were built with. The code is MIT (LICENSE); no "
              "blanket redistribution licence is asserted over the third-party "
              "data, and the chain through PROTAC-DB 3.0 is recorded as "
              "unresolved",
        sources=LICENCE_SOURCES, classes=LICENCE_CLASSES, files=files,
        checkpoints=dict(
            terms=LICENCE_CHECKPOINTS,
            redistribution="no checkpoint is redistributed here: each is read "
                           "from the Hugging Face Hub at the revision pinned in "
                           "experiments/script_02_build_embeddings.py, so these "
                           "terms bind a rebuild and not this deposit",
            matrices_built_with={
                name: info.get("model") for name, info in sorted(matrices.items())}),
        studies="data/hpo_studies/ holds objective values measured over the "
                "corpus; they are records of a search this repository ran (MIT) "
                "and carry no upstream content beyond target identifiers")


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
RARE_RESIDUES = PROSTT5_RARE

# Token lengths of the SMILES molformer_rows.npy was built from, measured once
# with the pinned ibm-research/MoLFormer-XL-both-10pct tokenizer (revision
# 361063d0ad524ef77cf39b08469f6be770dc550f, tokenizer_class
# PreTrainedTokenizerFast) over the unique source_smiles of the staged corpus.
# The two sequence counts are re-measured from the staged corpus below and the
# record is refused if they have moved; the token counts themselves are this
# measurement and cannot be recomputed here, which carries no tokenizer.
MOLFORMER_TOKENS = dict(
    n_unique_encoded=2494, n_rows=N_PRIMARY,
    counted="the tokenizer's full sequence, <bos> and <eos> included, which is "
            "what the builder's max_length is compared against",
    n_unique_over_202=3, n_unique_over_512=0, max_tokens=326,
    n_rows_over_202=5, n_rows_over_512=0,
    n_unique_over_202_tokens_alone=1, max_tokens_alone=324,
    measured="experiments/script_02_build_embeddings.py build_molecule input, "
             "tokenised at the pinned revision on 2026-12-27")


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
    """What the ProstT5 matrix was built from: the builder's own declaration of
    the Rostlab/ProstT5 model card's protocol, taken from the builder so the
    staged record cannot diverge from it, with the scope of the rare-residue
    mapping measured against the staged sequences."""
    rare = {t: "".join(sorted({c for c in s if c in RARE_RESIDUES}))
            for t, s in sorted(sequences.items())
            if any(c in RARE_RESIDUES for c in s)}
    return dict(
        PROSTT5_INPUT,
        rare_residue_scope=f"the mapping rewrites a residue in "
                           f"{len(rare)} of {len(sequences)} deposited "
                           f"sequences: "
                           + (", ".join(f"{t} ({v})" for t, v in rare.items())
                              or "no such residue"))


def molformer_input(smiles, maxlen):
    """What the MoLFormer matrix was built from, against its model card. The card
    builds the model's example embedding from pooler_output under
    deterministic_eval and reports training on RDKit-canonicalised non-isomeric
    SMILES with molecules over 202 tokens dropped; the deposited matrix is a
    generic masked mean of the final hidden states at a 512-token context over
    the corpus source_smiles, so it is recorded as the matrix it is."""
    counts = dict(MOLFORMER_TOKENS)
    measured = dict(n_unique_encoded=len(set(smiles)), n_rows=len(smiles))
    for key, got in measured.items():
        if counts[key] != got:
            raise ValueError(
                f"molformer token record: {key} is {got}, not the measured "
                f"{counts[key]}; the encoded SMILES set changed, so the token "
                f"lengths must be re-measured with the pinned tokenizer")
    return dict(
        input_column="source_smiles",
        pooling="attention-masked mean of the final hidden states, the generic "
                "path of experiments/script_02_build_embeddings.py encode(), "
                "shared with the ChemBERTa matrix",
        pooling_declared_by_the_model_card="pooler_output",
        deterministic_eval=False,
        deterministic_eval_declared_by_the_model_card=True,
        effect="molformer_rows.npy was built through encode(), which loads the "
               "checkpoint without the deterministic_eval=True the card's "
               "example sets and pools the final hidden states by masked mean "
               "rather than reading pooler_output, so the matrix is neither the "
               "card's embedding nor its evaluation mode; it is a searched level "
               "of the hyperparameter search and is read only where that search "
               "selects it",
        canonicalisation="the card reports training on SMILES canonicalised with "
                         "RDKit and stripped of isomeric information; "
                         "source_smiles is the upstream string, neither "
                         "re-canonicalised nor stripped here, and the corpus "
                         "smiles column (the canonical one the models train on) "
                         "is not what this matrix was built from",
        training_token_limit=202,
        context=maxlen,
        token_lengths=counts,
        citation="https://huggingface.co/ibm-research/MoLFormer-XL-both-10pct",
        builder="experiments/script_02_build_embeddings.py encode")


def target_ids_record(ids):
    """The row key of every protein matrix: the identifiers in matrix row order."""
    return dict(
        file="target_ids.npy",
        dtype="fixed-width unicode (numpy '<U13'), not an object array, so the "
              "file carries no pickle and every reader loads it with "
              "allow_pickle=False",
        n_ids=len(ids),
        order="ascending by identifier, the sorted keys of target_sequences.json, "
              "which is the row order experiments/script_02_build_embeddings.py "
              "build_protein encodes in",
        role="row key of every *_targets.npy matrix; a corpus row reads its "
             "protein vector through this index")


def row_endpoints_block(staged):
    """Coverage of the retained raw endpoint strings, measured from the staged
    file: which rows of the corpus carry one and how many carry each endpoint."""
    dc50, dmax = staged.dc50_nm_raw.notna(), staged.dmax_pct_raw.notna()
    return dict(
        file="row_endpoints.csv",
        n_rows_covered=len(staged), n_corpus_rows=N_PRIMARY,
        coverage=round(len(staged) / N_PRIMARY, 4),
        n_dc50_strings=int(dc50.sum()), n_dmax_strings=int(dmax.sum()),
        n_both=int((dc50 & dmax).sum()),
        scope="one row per corpus row carrying at least one raw string, keyed by "
              "pb_index; the remaining rows of the corpus carry neither and are "
              "absent from the file, so the endpoints are a partial record and "
              "not a column of the corpus",
        provenance="recovered from the curation record, not re-extracted from "
                   "the literature")


# The label audit over the retained endpoint strings of this corpus. Every
# string is parsed to the interval it constrains; nothing is coerced, defaulted
# or dropped silently, and a string the grammar does not cover is rejected with
# its reason and counted. A cell holding several measurements separated by "/"
# is parsed as all of them and decides a clause only when they agree.
DC50_THRESHOLDS_NM = (50, 100, 1000)
DMAX_THRESHOLD_PCT = 80
_ENDPOINT_NUMBER = r"\d+(?:\.\d+)?(?:[eE][+-]?\d+)?|\.\d+"
_ENDPOINT_TOKEN = re.compile(
    rf"(?P<op><=|>=|<|>|~|=)?\s*(?P<lo>{_ENDPOINT_NUMBER})"
    rf"(?:\s*-\s*(?P<hi>{_ENDPOINT_NUMBER}))?\s*(?P<unit>pM|nM|uM|mM|M|%)?",
    re.I)
_NOT_DETERMINED = re.compile(r"n\.?d\.?|\(?\s*n\s*/\s*a\s*\)?|not\s*determined",
                             re.I)
_SPREADSHEET_DATE = re.compile(
    r"jan|feb|mar|apr|may|jun|jul|aug|sep|oct|nov|dec", re.I)
_DC50_UNITS = {"pm": Decimal("0.001"), "nm": Decimal(1), "um": Decimal(1000),
               "mm": Decimal(1000000), "m": Decimal(1000000000)}


def _endpoint_interval(token, kind):
    """One endpoint measurement as the interval it constrains, or its rejection.

    Returns (interval, approximate, reason) where interval is
    (lo, lo_inclusive, hi, hi_inclusive) with hi None for an unbounded tail,
    in nM for kind 'dc50' and in per cent for kind 'dmax'."""
    t = (token.strip().replace("\u2264", "<=").replace("\u2265", ">=")
         .replace("\u2248", "~").replace("\u03bc", "u").replace("\u00b5", "u"))
    if not t:
        return None, False, "empty token"
    if _NOT_DETERMINED.fullmatch(t):
        return None, False, "not determined"
    if _SPREADSHEET_DATE.search(t):
        return None, False, "spreadsheet date corruption"
    m = _ENDPOINT_TOKEN.fullmatch(t)
    if not m:
        return None, False, "outside the parser's grammar"
    op, lo, hi, unit = m.group("op", "lo", "hi", "unit")
    scale = Decimal(1)
    if kind == "dc50":
        if unit == "%":
            return None, False, "per cent unit on a concentration"
        scale = _DC50_UNITS[(unit or "nM").lower()]
    elif unit not in (None, "%"):
        return None, False, "concentration unit on a percentage"
    lo, hi = Decimal(lo) * scale, None if hi is None else Decimal(hi) * scale
    if hi is not None:
        if op is not None:
            return None, False, "inequality on a range"
        if hi < lo:
            return None, False, "descending range"
        return (lo, True, hi, True), False, None
    if op in ("<", "<="):
        return (Decimal(0), True, lo, op == "<="), False, None
    if op in (">", ">="):
        return (lo, op == ">=", None, False), False, None
    return (lo, True, lo, True), op == "~", None


def _below(interval, threshold):
    """True, False or None (undecided) for 'the measurement is below threshold'."""
    lo, lo_incl, hi, hi_incl = interval
    if hi is not None and (hi < threshold or (hi == threshold and not hi_incl)):
        return True
    if lo > threshold or (lo == threshold and lo_incl):
        return False
    return None


def _endpoint_cell(raw, kind):
    """A whole endpoint cell: its measurements, or the reason it was rejected."""
    text = str(raw).strip()
    tokens = [text] if _NOT_DETERMINED.fullmatch(text) else text.split("/")
    intervals, approximate = [], False
    for tok in tokens:
        interval, approx, reason = _endpoint_interval(tok, kind)
        if reason is not None:
            return dict(rejected=reason)
        intervals.append(interval)
        approximate = approximate or approx
    return dict(intervals=intervals, approximate=approximate)


def _cell_below(cell, threshold):
    """The cell's verdict on 'below threshold': None where its measurements
    disagree or where the inequality leaves the side undecided."""
    verdicts = {_below(i, threshold) for i in cell["intervals"]}
    return verdicts.pop() if len(verdicts) == 1 else None


def label_audit(dc50_raw, dmax_pct_raw, labels):
    """The two label conventions evaluated against the inherited labels over the
    retained endpoint strings of this corpus.

    dc50_raw, dmax_pct_raw and labels are one entry per corpus row, the two
    endpoint columns of data/row_endpoints.csv carrying None where the file
    holds no string for that row. A corpus row carrying neither string is
    outside the audit and is counted as such. Nothing is imputed: a row is
    counted under a convention only where that convention's verdict is
    determinate, and the undetermined and rejected rows are counted separately
    with their reasons."""
    def present(raw):
        return not (raw is None or (isinstance(raw, float) and np.isnan(raw))
                    or str(raw).strip() == "")

    rows, rejected, n_corpus_rows = [], defaultdict(list), 0
    for dc, dm, y in zip(dc50_raw, dmax_pct_raw, labels):
        n_corpus_rows += 1
        if not (present(dc) or present(dm)):
            continue
        cells = {}
        for kind, raw in (("dc50", dc), ("dmax", dm)):
            if not present(raw):
                continue
            cell = _endpoint_cell(raw, kind)
            if "rejected" in cell:
                rejected[f'{kind}: {cell["rejected"]}'].append(str(raw))
                continue
            cells[kind] = cell
        rows.append((cells, int(y), present(dc), present(dm)))

    def verdicts(dc50_threshold):
        """(upstream, repository) verdicts per row at a DC50 threshold."""
        for cells, y, _, _ in rows:
            dc = (_cell_below(cells["dc50"], Decimal(dc50_threshold))
                  if "dc50" in cells else None)
            dm = (_cell_below(cells["dmax"], Decimal(DMAX_THRESHOLD_PCT))
                  if "dmax" in cells else None)
            high = None if dm is None else not dm  # Dmax at or above 80%
            # the deposit's rule: low degradation iff DC50 is at or above the
            # threshold and Dmax is below 80%, so positive iff either clause
            # fails; a clause whose string is absent or undecided leaves the
            # conjunction undecided unless the other already settles it
            if dc is True or high is True:
                upstream = 1
            elif dc is False and high is False:
                upstream = 0
            else:
                upstream = None
            # the same rule under the reading that an absent or undecided clause
            # does not block the low-degradation conjunction: it decides every
            # row carrying a string, so it is reported beside the strict reading
            # rather than chosen over it
            permissive = 1 if upstream == 1 else 0
            # this repository's rule: every clause carrying a measurement passes
            clauses = (((dc,) if "dc50" in cells else ())
                       + ((high,) if "dmax" in cells else ()))
            if any(c is False for c in clauses):
                repository = 0
            elif clauses and all(c is True for c in clauses):
                repository = 1
            else:
                repository = None
            yield upstream, permissive, repository, y

    def agreement(dc50_threshold):
        counts = dict(upstream=[0, 0], upstream_permissive=[0, 0],
                      repository=[0, 0])
        for upstream, permissive, repository, y in verdicts(dc50_threshold):
            for name, v in (("upstream", upstream),
                            ("upstream_permissive", permissive),
                            ("repository", repository)):
                if v is None:
                    continue
                counts[name][1] += 1
                counts[name][0] += int(v == y)
        return {name: dict(agreeing=a, determinate=n,
                           agreement=None if not n else round(a / n, 4))
                for name, (a, n) in counts.items()}

    # the same population rule as agreement(), applied within each endpoint
    # subset: per convention, the subset's rows that convention decides and the
    # agreeing ones among them. n_rows is the subset's size and is never a
    # denominator, so the per-convention counts of the three subsets sum to that
    # convention's agreeing and determinate counts in agreement().
    names = ("upstream", "upstream_permissive", "repository")
    subsets = {k: dict(n_rows=0, **{n: [0, 0] for n in names})
               for k in ("both", "dc50_only", "dmax_only")}
    for (cells, y, has_dc, has_dm), vs in zip(rows, verdicts(100)):
        key = ("both" if has_dc and has_dm else
               "dc50_only" if has_dc else "dmax_only")
        subsets[key]["n_rows"] += 1
        for name, v in zip(names, vs[:3]):
            if v is None:
                continue
            subsets[key][name][1] += 1
            subsets[key][name][0] += int(v == y)
    return dict(
        scope="data/row_endpoints.csv, the retained raw endpoint strings of this "
              "corpus, against the inherited labels of data/protac_bench.csv",
        n_rows=len(rows), n_corpus_rows=n_corpus_rows,
        n_with_dc50=sum(r[2] for r in rows), n_with_dmax=sum(r[3] for r in rows),
        n_with_both=sum(r[2] and r[3] for r in rows),
        n_with_one=sum(r[2] != r[3] for r in rows),
        n_corpus_rows_without_a_string=n_corpus_rows - len(rows),
        conventions=dict(
            upstream="the rule the PROTAC-8K deposit documents (zenodo.org/"
                     "records/14715718, read 2026-12-27): 'A PROTAC is "
                     "considered to have low degradation activity if DC50 is "
                     "greater than or equal to 100 nM and Dmax is below 80%', "
                     "otherwise high degradation activity, so positive iff DC50 "
                     "is below 100 nM or Dmax is at or above 80%",
            upstream_permissive="the deposit's rule read so that an absent or "
                                "undecided clause does not block the "
                                "low-degradation conjunction, which decides "
                                "every row carrying a string",
            repository="the rule this repository implements: positive iff every "
                       "clause carrying a measurement passes, at DC50 below "
                       "100 nM and Dmax at or above 80%"),
        agreement=agreement(100),
        agreement_by_subset=dict(
            population="within a subset, each convention's agreeing count and "
                       "its determinate denominator are measured over that "
                       "convention's determinate rows of the subset alone, the "
                       "same population rule as agreement; n_rows is the "
                       "subset's size and is not a denominator. The three "
                       "subsets partition the audited rows, so per convention "
                       "their agreeing and determinate counts sum to that "
                       "convention's counts in agreement",
            **{k: dict(n_rows=v["n_rows"],
                       **{n: dict(agreeing=v[n][0], determinate=v[n][1],
                                  agreement=None if not v[n][1]
                                  else round(v[n][0] / v[n][1], 4))
                          for n in names})
               for k, v in subsets.items()}),
        threshold_sensitivity={
            f"dc50_{t}nM": agreement(t) for t in DC50_THRESHOLDS_NM},
        determinacy="a row counts under a convention only where that "
                    "convention's verdict is determinate; an inequality that "
                    "leaves the clause undecided, a cell whose measurements "
                    "disagree and a missing endpoint leave the row out of that "
                    "convention's denominator and out of no other",
        rejected=dict(
            n_cells=sum(len(v) for v in rejected.values()),
            by_reason={reason: dict(n=len(v), examples=sorted(set(v))[:3])
                       for reason, v in sorted(rejected.items())},
            treatment="a rejected cell is recorded here and its endpoint is "
                      "absent from every verdict; nothing is coerced to a "
                      "number and no row is dropped from the row counts"))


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
        resolution="none: the rows are retained and scored as they stand",
        decision="taken: the inherited labels stand, the conflicts are recorded "
                 "and the bound is reported. The labels are upstream curation "
                 "taken unmodified, and overriding these rows on our own "
                 "judgement would reintroduce the curation discretion the corpus "
                 "replacement removed. results/corpus.json records which primary "
                 "folds hold them, how many held-out rows of each fold they are, "
                 "and the bound under label_conflicts.bound; reproduce.py asserts "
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

        staged_endpoints = endpoints.loc[endpoints.pb_index < N_PRIMARY]
        staged_endpoints.to_csv(stage / "row_endpoints.csv", index=False)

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

        # the legacy key is an object array, which only pickle can load; it is
        # restaged as a fixed-width unicode array of the same identifiers in the
        # same order, so every reader loads it with allow_pickle=False
        legacy_ids = np.load(old / "target_ids.npy", allow_pickle=True)
        np.save(ed / "target_ids.npy",
                np.array([str(x) for x in legacy_ids], dtype=np.str_))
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
        ep["molformer_input"] = molformer_input(
            list(primary.source_smiles.astype(str)),
            ep["matrices"]["molformer_rows.npy"]["maxlen"])
        ep["target_ids"] = target_ids_record(legacy_ids)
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
            row_endpoints=row_endpoints_block(staged_endpoints),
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
            v2_label_audit=label_audit(
                *(staged_endpoints.set_index("pb_index")
                  .reindex(range(N_PRIMARY))[c].tolist()
                  for c in ("dc50_nm_raw", "dmax_pct_raw")),
                [int(v) for v in primary.label]),
            label_conflicts=label_conflicts(primary),
            licences=licences_block(
                [p.relative_to(stage).as_posix()
                 for p in sorted(stage.rglob("*")) if p.is_file()]
                + list(FOLD_FILES), ep["matrices"]),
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
