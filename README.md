# PROTAC-Bench

Benchmark corpus and evaluation suite for PROTAC degradation activity prediction.

## Setup

Python 3.12.16. A CUDA device is required for the graph-head experiments.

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
and block 3 of the default document names that mode. Every supplementary arm
reports the primary cohort only, as its block header records. The renderer writes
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

The LOTO and LOFO fold files are verified against a fresh rebuild at startup and fail by name if stale; the cross-publication and temporal-prospective fold files cannot be rebuilt without the unreleased `data/master_df.csv` and so are not checked.

Results are reported on two co-primary cohorts: `primary`, the LOTO single-accession
targets with constituent exclusion and SMILES deduplication, and `retained`, the 65
LOTO-eligible targets with both exclusions off. Each arm is evaluated on both.

## Hyperparameter search

    .venv/bin/python reproduce.py --hpo
    .venv/bin/python reproduce.py --hpo-search

`--hpo` renders the hyperparameter-optimisation document from the deposited studies
in `data/hpo/` (choose another directory with `--hpo-dir`; the rendered document
states which directory and studies it used). `--hpo-search` runs a fresh search and
writes its studies under `data/hpo_rerun/` (set by `--storage-dir`, never `data/hpo/`);
it needs a CUDA device, and the finetuning levels of the search space are reachable
only under `--enable-encoder-finetune`. A rerun is a fresh search, not a reproduction
of the deposited studies.

## Directory structure

    reproduce.py        entry point: runs every experiment and renders the document
    README.md           this file
    requirements.txt    pinned dependencies
    LICENSE             code licence
    src/                code shared by more than one experiment (cohort, engine, features, seeds)
    experiments/        one script per experiment family, plus the fold and embedding builders
                        `architecture.py` compares an external published architecture and is
                        not part of a default run: it requires third-party data and weights
                        under data/external/ and raises a named error without them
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
    data/admet_scores.csv      seven precomputed ADMET cascade scores, row-aligned to the corpus
    data/loto_folds.json       base leave-one-target-out eligibility
    data/loto_primary_folds.json, data/lofo_folds.json
                               primary LOTO and leave-one-family-out folds (built by experiments/build_folds.py)
    data/cross_lab_folds.json, data/temporal_prospective_folds.json
                               cross-publication and temporal-prospective folds
    data/target_sequences.json UniProt sequences for the targets
    data/embeddings/           ChemBERTa, MolFormer and ESM-2 matrices with their provenance.json
                               (deposited; experiments/build_embeddings.py rebuilds them when absent)
    data/hpo/                  the two deposited hyperparameter searches as Optuna databases, with
                               their analysis; the search itself is not rerun by the suite, which reads
                               these studies for the trial population, the importance decomposition and
                               the validation of the top configurations

Molecule embeddings use `seyonec/ChemBERTa-zinc-base-v1` (revision
`761d6a18cf99db371e0b43baf3e2d21b3e865a20`); protein embeddings use
`facebook/esm2_t33_650M_UR50D` (revision
`08e4846e537177426273712802403f7ba8261b6c`). The T5 protein encoders use the
canonical `Rostlab/ProstT5` (revision `d7d097d5bf9a993ab8f68488b4681d6ca70db9e5`)
and `Rostlab/prot_t5_xl_uniref50` (revision
`973be27c52ee6474de9c945952a8008aeb2a1a73`); history does not record the checkpoints
the deposited search used, so these canonical ones may differ. The code is released
under the terms in `LICENSE`.

