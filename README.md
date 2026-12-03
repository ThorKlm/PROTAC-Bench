# PROTAC-Bench

Benchmark corpus and evaluation suite for PROTAC degradation activity prediction.

## Setup

Python 3.12.16. A CUDA device is required for the graph-head and protein-language-model experiments.

    python -m venv .venv
    .venv/bin/pip install -r requirements.txt

## Reproduce

    .venv/bin/python reproduce.py

One invocation runs every experiment and writes one timestamped document,
`results/reproduce_<UTC timestamp>.txt`, with one block per experiment: a
header followed by the raw fields of that experiment's artefact. A plain run
recomputes every artefact; pass `--resume` to skip an experiment whose artefact
already exists.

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
graph-head and protein-language-model experiments require a CUDA device and
raise a named error without one; an experiment whose input is absent fails by
name rather than being silently skipped.

The LOTO and LOFO fold files are verified against a fresh rebuild at startup and fail by name if stale; the cross-publication and temporal-prospective fold files cannot be rebuilt without the unreleased `data/master_df.csv` and so are not checked.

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
    data/embeddings/           ChemBERTa and ESM-2 matrices (deposited; experiments/build_embeddings.py rebuilds them when absent)
    data/hpo/                  the three deposited hyperparameter searches as Optuna databases, with
                               their analysis; the search itself is not rerun by the suite, which reads
                               these studies for the trial population, the importance decomposition and
                               the validation of the top configurations

Molecule embeddings use `seyonec/ChemBERTa-zinc-base-v1` (revision
`761d6a18cf99db371e0b43baf3e2d21b3e865a20`); protein embeddings use
`facebook/esm2_t33_650M_UR50D` (revision
`08e4846e537177426273712802403f7ba8261b6c`). The code is released under the
terms in `LICENSE`.

