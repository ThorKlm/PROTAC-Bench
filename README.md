# PROTAC-Bench

Benchmark corpus and evaluation suite for PROTAC degradation activity prediction.

## Setup

Python 3.12.16, which `reproduce.py` checks at startup and fails by name on a
mismatch. Create the virtual environment with that interpreter, shown below as
`python3.12`, which must itself be 3.12.16 and need not be named `python`. A CUDA device is required for the graph-head experiments; a CPU-only
host records those blocks as an explicit absence naming CUDA and still produces
the document. Reproducing from a git checkout needs `git` on `PATH` so each
artefact can record the commit; a release unpacked from an archive (no repository)
runs without git and records the commit as an explicit `unknown` with its reason.

    python3.12 -m venv .venv
    .venv/bin/pip install -r requirements.txt

## Reproduce

    .venv/bin/python reproduce.py

One invocation runs every experiment and writes one timestamped document,
`results/reproduce_<UTC timestamp>.txt`, with one block per experiment: a
header followed by the raw fields of that experiment's artefact. A plain run
recomputes every artefact; pass `--resume` to skip an experiment whose artefact
already exists.

Regenerating the default document recomputes every arm in sequence; the per-arm
wall times, summed in the provenance block, come to about 1,550 minutes (roughly a
day) at the recorded scale. Only the graph-head arms — GIN and bond-MPNN, in both
the baseline panel and the protocol ladder — need a CUDA device; every other arm is
CPU-only. The forest arms' recorded times assume `PB_NJOBS=24` worker processes (the
default), and the figures are rendered from the finished artefacts at negligible cost.

The document reads as five contiguous core experiments, numbered in order: (1)
the resource, (2) protocol dependence, (3) the baseline panel, (4) contribution
and labelled budget, and (5) calibration and applicability domain, followed by
one supplementary group. The baseline panel is the first half of experiment 3;
its second half, the hyperparameter search and selection bias, renders only under
`--hpo` (below) into its own document, whose single block is numbered 3 to match,
and block 3 of the default document names that mode. Every supplementary arm reports
the primary cohort, except the non-kinase subsets, which use the exclusions-off
eligible cohort, as those rows and the block header record. The renderer writes
one figure per core experiment to `results/figures/`, and the search figure whenever
the hyperparameter artefacts are present.

Every reported value is a mean over ten seeds, 42 and 0 through 8, with the
per-seed values recorded in each artefact alongside the spread across them. The
list is declared once in `src/seeds.py`, so no experiment defines its own. In
the few-shot arm at ten labelled shots the cohort falls from 61 targets to 56,
because five held-out sets lose class balance once ten of their rows move into
training; the dropped folds are named in that artefact.

Before the experiments run, the entry point regenerates the four rebuildable fold
files when they are absent — the leave-one-target-out, leave-one-family-out,
cross-publication and temporal-prospective folds, the first two from the released
corpus and the latter two from the corpus and `data/row_provenance.csv` — names each
regeneration in the document, and verifies it against its recorded sha256. Every
other deposited input, the embedding matrices included, stops the run by name when
absent rather than being silently rebuilt or skipped. `PB_NJOBS` sets the number of
worker processes for the forest arms; set it from the cgroup CPU quota in
`/sys/fs/cgroup/cpu.max` rather than from `nproc`, which on a shared host can report
several times the cores actually granted, and expect wall time to scale as 24
divided by the effective core count. The graph-head experiments require a CUDA
device and raise a named error without one.

Every deposited file listed in `data/croissant.json` — the corpus, ADMET scores, fold files, sequences and every embedding matrix the suite reads — is verified against its recorded sha256 when the suite first reads data, and the run fails by name on a mismatch, and by name when a non-rebuildable deposit is absent (a removed deposit is never used silently). The four rebuildable fold files (LOTO, LOFO, cross-publication and temporal-prospective) are additionally regenerated when absent, named in the document, and compared against a fresh rebuild when present, failing by name if stale; `data/loto_folds.json`, the base LOTO eligibility input, has no builder and stops the run by name when absent.

The reported cohort is `primary`: the LOTO single-accession targets with constituent
exclusion and SMILES deduplication. The `retained` cohort — the 65 LOTO-eligible
targets with both exclusions off — is a disclosed exclusions-off sensitivity cohort,
not a co-primary one: thousands of its training rows are identical by SMILES to its
held-out test rows. Each arm is evaluated on both.

The cohort eligibility gates — a minimum of 10 rows per target and an activity rate in
[0.1, 0.9], which admit 61 of the 173 targets — are a declared choice, not a tuned one.
The supplementary cohort eligibility-gate sensitivity analysis holds the reference arm
fixed and varies these gates one factor at a time, reporting whether the reference value
is stable at the suite's own resolution; the primary definition is unchanged throughout.

The `bond_mpnn` arm keeps the reverse bond and omits the initial-message residual, so
it is a simplified undirected bond-message network, not Chemprop's directed MPNN, and
is displayed with that qualification.

The sklearn and XGBoost arms of the engine are bit-reproducible given a seed and
independent of the worker count, which parallelises folds rather than fits; where a
script fits forests multi-threaded the parallel float summation reorders reductions
and values can differ at the order of 1e-16, below the reported precision. The graph
arms are seed-fixed but not bit-identical, because cuDNN and `index_add` are
nondeterministic. The reported expected calibration error is a ten-bin equal-width
estimate; binning cancels error within a bin, so the value can understate the true
calibration error, and it is sensitive to the bin count and to the binning scheme.

## Interpretation

The reproduction document carries only field names, values, computed verdict labels
and recorded absences; the reasons and claims live here, not in the document:

- The declared equivalence margin (SESOI) of 0.02 AUROC is the smallest AUROC
  difference that would alter a practical held-out-target screening decision.
- The temporal-prospective experiment is reported as a disclosed limit rather than
  a result: publication years exist for 3,150 of 10,748 rows, leaving 1,866 training
  and 132 test rows and 8 of 16 test targets evaluable, so at the reported
  `target_se` of 0.0981 the interval half-width is 0.1923 and no difference against
  any reference is supported.
- The hyperparameter search detects no improvement over the reference. This is
  absence of evidence, not evidence of absence (Altman & Bland, BMJ 1995,
  doi:10.1136/bmj.311.7003.485); a target-clustered equivalence verdict is not
  computed because the search objective is single-seed, selection-biased and scored
  on 61 targets.

## Provenance of the committed artefacts

The committed artefacts do not all record the same commit in their `git_commit`
field, because reporting-only regenerations after the tagged release rewrote some
artefacts' recorded commit without touching any model, fold, cohort or metric. Most
artefacts were produced at the release, tag `v1.0`; the `calibration`, `contrasts`,
`equivalence` and `multiplicity` artefacts were regenerated at `aa180e4`,
`plm_scaling` at `79cf4cc`, and the three hyperparameter-search artefacts
(`hpo_fanova`, `hpo_trials`, `hpo_validate`) at `0634056`, all three commits on
`main`. `corpus.json` alone records a commit that is on no published branch or tag
and so cannot be resolved; the two prediction dumps (`cell_1000_predictions`,
`retained_65_predictions`) record no commit. Re-running the suite at `HEAD`
reproduces every committed value, which an audit has verified by recomputation.

## Hyperparameter search

    .venv/bin/python reproduce.py --hpo
    .venv/bin/python reproduce.py --hpo-search

`--hpo` renders the hyperparameter-optimisation document from a search you run
yourself: run `--hpo-search` first, which writes its studies under `data/hpo_search/`
(set by `--storage-dir`), never over the deposited studies in `data/hpo_rerun/`, then
point `--hpo` at that directory with `--hpo-dir` (the rendered document states which
directory and studies it used). `--hpo-search` needs a CUDA device, and the finetuning
levels of the search space are reachable only under `--enable-encoder-finetune`.

The search runs in two stages. The screening stage is an affordable budget of two studies
of 500 trials each, 400 of them random; this budget is declared once as `N_TRIALS` (500)
and `N_RANDOM` (400) in `experiments/script_15_hpo_search.py`, which the command-line
defaults (`--n-trials`, `--n-random`) and the study manifest both read, so they cannot
diverge. Passing `--screening-targets 15` scores each trial on a deterministic, recorded
subset of the primary cohort — a uniform sample without replacement under the canonical
seed, its rule, count and ranked identifiers stored in the study manifest — so the stage
is cheap, while the flag absent keeps the objective on the full primary cohort. The
screening objective is single-seed and selection-biased and so is not on the scale of the
suite's ten-seed reference value; the validation stage, `--hpo` running
`experiments/script_18_hpo_validate.py`, re-evaluates the top configurations over the full
61-target cohort at the full canonical seed list and is the comparable, reference-scale
stage. The two studies are deposited in `data/hpo_rerun/` and registered in
`data/croissant.json`, so `--hpo` renders the document from a clone without launching a
search; they predate a search-space axis and fail strict replay, so `--hpo-search`
performs a fresh search rather than a reproduction of them.

The molecule-encoder level that computes twenty RDKit descriptors is named `rdkit_20`
in the search space (it was formerly mislabelled `rdkit_200`); the three committed
hyperparameter artefacts and their rendered document still carry the old `rdkit_200`
label because they record the deposited studies and are not re-run.

## Directory structure

    reproduce.py        entry point: runs every experiment and renders the document
    README.md           this file
    requirements.txt    pinned dependencies
    LICENSE             code licence
    src/                code shared by more than one experiment (cohort, engine, features, seeds)
    experiments/        one script per experiment family, named script_NN_keywords.py and numbered
                        in the order its output first appears in the document; the two deposited-input
                        builders (fold files, embedding matrices) are numbered first and the figure
                        renderer (script_20_figures.py) last
    CITATION.cff        how to cite this resource
    tests/              a standalone smoke test of the reference arm (`python tests/test_smoke.py`
                        or under pytest; completes in under a minute)
    results/            artefacts and the reproduction document
    results/figures/    figures generated from the artefacts, all written by script_20_figures.py
    data/               corpus, ADMET scores, fold files, sequences and embeddings

The numbered scripts are not a one-to-one map of the experiments: many arms — the
architecture panel, the factorial cells, the one-at-a-time configuration sweep, the
few-shot arms, leave-one-family-out and cross-E3 — are not standalone scripts but
engine arms declared in the `ARMS` registry in `reproduce.py` and dispatched by its
`run_core`, so they carry no script number.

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
                               primary LOTO and leave-one-family-out folds (built by experiments/script_01_build_folds.py)
    data/cross_lab_folds.json, data/temporal_prospective_folds.json
                               cross-publication and temporal-prospective folds; rebuilt from the released
                               corpus and data/row_provenance.csv by experiments/script_01_build_folds.py and
                               verified against their recorded sha256; each file's _meta records its
                               construction rule, and every fold is checkable against the released labels:
                               the cross-publication folds record the DOI, entry count and activity rate of
                               each held-out paper, the temporal file its train and test counts, rates and
                               target counts
    data/row_provenance.csv    per-row publication DOI and year, row-aligned to the corpus by pb_index
                               (doi for 3,191 rows, pub_year for 3,150, blank where unknown); the input the
                               two publication-based fold builders read
    data/target_sequences.json UniProt sequences for the targets
    data/embeddings/           deposited molecule and protein embedding matrices; a removed matrix stops the
                               run by name (experiments/script_02_build_embeddings.py rebuilds them out of band). The
                               default document reads chemberta_rows.npy (the chemberta arm), esm2_650m_targets.npy
                               (the morgan_esm arm), the five esm2_8m/35m/150m/650m/3b_targets.npy scales (the
                               plm_scaling arm) and target_ids.npy (the target row key). The remaining matrices are
                               inputs of the optional --hpo search only, kept so a rerun has its encoder levels and
                               read by nothing in the default document: molformer_rows.npy is the molformer
                               mol_encoder level; ankh_large_targets.npy, prostt5_targets.npy and
                               prot_t5_xl_targets.npy are the Ankh-large and T5 prot_encoder levels; provenance.json
                               records how each matrix was built.

Molecule embeddings use `seyonec/ChemBERTa-zinc-base-v1` (revision
`761d6a18cf99db371e0b43baf3e2d21b3e865a20`); protein embeddings use
`facebook/esm2_t33_650M_UR50D` (revision
`08e4846e537177426273712802403f7ba8261b6c`). The T5 protein encoders use the
canonical `Rostlab/ProstT5` (revision `d7d097d5bf9a993ab8f68488b4681d6ca70db9e5`)
and `Rostlab/prot_t5_xl_uniref50` (revision
`973be27c52ee6474de9c945952a8008aeb2a1a73`); history does not record the checkpoints
the deposited search used, so these canonical ones may differ. The code is released
under the terms in `LICENSE`.

`data/row_provenance.csv` is the released slice of a larger recovered provenance
chain — the extraction scripts, intermediate tables and raw LLM outputs — deposited at
`ThorKl/vast-manifests` under `protac-bench/metadata_provenance/` and deliberately kept
out of this code release. That deposit includes a `metadata.csv` whose cell-line field is
partly LLM-derived: it was extracted with two models, which agreed on 0.9608 of the 4,033
cell lines and 0.9988 of the 2,537 timepoints where both answered. Its `readout_method`
field is effectively single-model — one model supplies 88.4% of the values — with 0.8033
agreement on the overlap where both answered. No released result consumes either field;
`metadata.csv` is not part of this code release.
