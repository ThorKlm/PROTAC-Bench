# PROTAC-Bench

Benchmark corpus and evaluation suite for PROTAC degradation activity prediction.

## Setup

Python 3.12.16, which `reproduce.py` checks at startup and fails by name on a
mismatch. A CUDA device is required for the graph-head experiments; a CPU-only
host records those blocks as an explicit absence naming CUDA and still produces
the document. Reproducing from a git checkout needs `git` on `PATH` so each
artefact can record the commit; a release unpacked from an archive (no repository)
runs without git and records the commit as an explicit `unknown` with its reason.

    python -m venv .venv
    .venv/bin/pip install -r requirements.txt

## Reproduce

    .venv/bin/python reproduce.py

One invocation runs every experiment and writes one timestamped document,
`results/reproduce_<UTC timestamp>.txt`, with one block per experiment: a
header followed by the raw fields of that experiment's artefact. A plain run
recomputes every artefact; pass `--resume` to skip an experiment whose artefact
already exists.

The document reads as five contiguous core experiments, numbered in order: (1)
the resource, (2) protocol dependence, (3) the baseline panel, (4) contribution
and labelled budget, and (5) calibration and applicability domain, followed by
one supplementary group. The baseline panel is the first half of experiment 3;
its second half, the hyperparameter search and selection bias, renders only under
`--hpo` (below) into its own document, whose single block is numbered 3 to match,
and block 3 of the default document names that mode. Every supplementary arm reports
the primary cohort, except the non-kinase subsets, which use the exclusions-off
eligible cohort, as those rows and the block header record. The renderer writes
one figure per core experiment to `results/figures/`, and the search figure under
`--hpo`.

Every reported value is a mean over ten seeds, 42 and 0 through 8, with the
per-seed values recorded in each artefact alongside the spread across them. The
list is declared once in `src/seeds.py`, so no experiment defines its own. In
the few-shot arm at ten labelled shots the cohort falls from 61 targets to 56,
because five held-out sets lose class balance once ten of their rows move into
training; the dropped folds are named in that artefact.

Before the experiments run, the entry point builds any missing inputs from the
corpus: the leave-one-target-out and leave-one-family-out fold files, and the
ChemBERTa and ESM-2 embedding matrices (downloading two checkpoints on first
run). `PB_NJOBS` sets the number of worker processes for the forest arms. The
graph-head experiments require a CUDA device and raise a named error without
one; an experiment whose input is absent fails by name rather than being
silently skipped.

Every deposited file listed in `data/croissant.json` is verified against its recorded sha256 when the suite first reads data, and the run fails by name on a mismatch. The LOTO and LOFO fold files are additionally verified against a fresh rebuild at startup and fail by name if stale; the cross-publication and temporal-prospective fold files cannot be rebuilt without the unreleased `data/master_df.csv` and so are not rebuild-checked.

The reported cohort is `primary`: the LOTO single-accession targets with constituent
exclusion and SMILES deduplication. The `retained` cohort — the 65 LOTO-eligible
targets with both exclusions off — is a disclosed exclusions-off sensitivity cohort,
not a co-primary one: thousands of its training rows are identical by SMILES to its
held-out test rows. Each arm is evaluated on both.

The `bond_mpnn` arm keeps the reverse bond and omits the initial-message residual, so
it is a simplified undirected bond-message network, not Chemprop's directed MPNN, and
is displayed with that qualification.

The sklearn and XGBoost arms are bit-reproducible given a seed and independent of
worker count. The graph arms are seed-fixed but not bit-identical, because cuDNN and
`index_add` are nondeterministic. The reported expected calibration error is a ten-bin
equal-width estimate with a known downward bias and sensitivity to the bin count.

## Hyperparameter search

    .venv/bin/python reproduce.py --hpo
    .venv/bin/python reproduce.py --hpo-search

`--hpo` renders the hyperparameter-optimisation document from a search you run
yourself: run `--hpo-search` first, which writes its studies under `data/hpo_rerun/`
(set by `--storage-dir`, never `data/hpo/`), then point `--hpo` at that directory
with `--hpo-dir` (the rendered document states which directory and studies it used).
`--hpo-search` needs a CUDA device, and the finetuning levels of the search space are
reachable only under `--enable-encoder-finetune`. The two deposited studies are no
longer shipped in this code release — they predate a search-space axis and fail strict
replay — and remain in the dataset's archival deposit at
<https://huggingface.co/datasets/ThorKl/protac-bench>; a rerun is a fresh search, not
a reproduction of them.

## Directory structure

    reproduce.py        entry point: runs every experiment and renders the document
    README.md           this file
    requirements.txt    pinned dependencies
    LICENSE             code licence
    src/                code shared by more than one experiment (cohort, engine, features, seeds)
    experiments/        one script per experiment family, plus the fold and embedding builders
    CITATION.cff        how to cite this resource
    tests/              a standalone smoke test of the reference arm (`python tests/test_smoke.py`
                        or under pytest; completes in under a minute)
    results/            artefacts and the reproduction document
    results/figures/    figures generated from the artefacts
    data/               corpus, ADMET scores, fold files, sequences and embeddings

## Data provenance and licences

The dataset is described in `data/croissant.json` and released under
[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) at
<https://huggingface.co/datasets/ThorKl/protac-bench>.

    data/protac_bench.csv      corpus of 10,748 PROTAC entries (SMILES, target, E3 ligase, label),
                               merged from PROTAC-DB 3.0 and published assay collections
    data/admet_scores.csv      seven precomputed ADMET cascade scores, row-aligned to the corpus;
                               a deposited input with no builder: it cannot be regenerated from the
                               release and would need the original ADMET cascade scoring pipeline, not released
    data/loto_folds.json       base leave-one-target-out eligibility
    data/loto_primary_folds.json, data/lofo_folds.json
                               primary LOTO and leave-one-family-out folds (built by experiments/build_folds.py)
    data/cross_lab_folds.json, data/temporal_prospective_folds.json
                               cross-publication and temporal-prospective folds; deposited inputs built
                               from per-row publication metadata (doi, pub_year) in data/master_df.csv,
                               which is not released, so they cannot be rebuilt or verified from the release
    data/target_sequences.json UniProt sequences for the targets
    data/embeddings/           ChemBERTa, MolFormer and ESM-2 matrices with their provenance.json
                               (deposited; experiments/build_embeddings.py rebuilds them when absent)

Molecule embeddings use `seyonec/ChemBERTa-zinc-base-v1` (revision
`761d6a18cf99db371e0b43baf3e2d21b3e865a20`); protein embeddings use
`facebook/esm2_t33_650M_UR50D` (revision
`08e4846e537177426273712802403f7ba8261b6c`). The T5 protein encoders use the
canonical `Rostlab/ProstT5` (revision `d7d097d5bf9a993ab8f68488b4681d6ca70db9e5`)
and `Rostlab/prot_t5_xl_uniref50` (revision
`973be27c52ee6474de9c945952a8008aeb2a1a73`); history does not record the checkpoints
the deposited search used, so these canonical ones may differ. The code is released
under the terms in `LICENSE`.

