# PROTAC-Bench

Benchmark corpus and evaluation suite for PROTAC degradation activity prediction.

## Setup

Python 3.12.16, which `reproduce.py` checks at startup and fails by name on a
mismatch. Create the virtual environment with that interpreter, shown below as
`python3.12`, which must itself be 3.12.16 and need not be named `python`. A
CUDA device is required: the graph heads, the neural prediction heads and the
hyperparameter search all raise a named error without one, and no block is
recorded as an absence in their place. The pinned CUDA 13.x runtime requires
NVIDIA driver R580 or newer under minor-version compatibility, which is the
regime a prebuilt wheel runs in; the matched branch of this build's CUDA 13.2 is
R595. Verify compatibility with `--cuda-check`. Forward compatibility
(`cuda-compat`) is unavailable on consumer GeForce cards, so an older driver
cannot be worked around in the container.
Reproducing from a git checkout needs
`git` on `PATH` so each artefact can record the commit; a release unpacked from
an archive (no repository) runs without git and records the commit as an
explicit `unknown` with its reason.

    python3.12 -m venv .venv
    .venv/bin/pip install -r requirements.txt

## Reproduce

From a fresh install, with no frozen studies in the tree, the sequence is:

    export PB_NJOBS=24
    export PYTHONHASHSEED=42
    export CUBLAS_WORKSPACE_CONFIG=:4096:8
    .venv/bin/python reproduce.py --preflight --hpo-search
    .venv/bin/python reproduce.py --cuda-check --hpo-search
    .venv/bin/python reproduce.py --hpo-search
    .venv/bin/python reproduce.py

`--hpo-search` is required in the first two steps as well: every other
invocation verifies the frozen studies before anything else and stops by name
while they do not exist. The expected output of each step, in order: `CPU
preflight passed.` (about ten seconds, no file written, nothing under `data/`
modified); `CUDA preflight passed: <device>` (seconds, no file written); the two
studies in `data/hpo_studies/` with their digests recorded under `studies` in
`data/v2_manifest.json`; and then the 72 artefacts, seven figures and one
timestamped document in `results/`. Once the studies are frozen,
`reproduce.py --preflight` is the standing CPU check and the plain run the
standing reproduction, and neither needs the flag again.

Resource profile: one CUDA device and `PB_NJOBS` CPU worker processes; the
search is two sequential studies of 500 trials each and is the largest single
cost of the four steps; the evaluation run fits 38 engine arms over 52 folds at
ten seeds plus the graph, protocol, calibration and hyperparameter stages. No
end-to-end run has been timed at the current corpus scale, so no wall-clock
total is stated anywhere in this repository; each artefact records its own
`elapsed_min` and the completion block the whole run's elapsed seconds.

`reproduce.py --verify-inputs` is a dependency-light check for a reviewer with
no GPU and no environment: using the standard library alone — no torch, RDKit,
Optuna, pandas or numpy, and it fails if any of them is imported — it verifies
every digest in `data/v2_manifest.json`, re-measures every count the manifest
declares from the file it describes (row and key counts, endpoint coverage, the
excluded records, the secondary cohort, the ADMET columns, the
contradictory-label pairs against the corpus labels, and the 52-target
eligibility recomputed under the gates the primary fold file records), and
compares whatever `results/` holds against the artefact, figure and document
inventory the step registry declares. It runs in under a second in a plain
system interpreter and is not a substitute for `--preflight`, which also
rebuilds the fold files, loads the cohort and validates every arm
specification.

One invocation runs the evaluation suite and writes one timestamped document,
`results/reproduce_<UTC timestamp>.txt`, with one block per experiment: a
`=== name ===` header followed by the raw fields of that experiment's artefact,
one dotted field path and value per line, with nested sequence items encoded
as JSON values. A plain run requires an empty results
directory and recomputes every artefact; the document is opened with mode `x`,
so a second run never overwrites one. `--preflight` runs the CPU and frozen
study checks; `--cuda-check` additionally exercises the graph and neural heads;
`--hpo-search` beside either of them skips the study check so those checks are
reachable before the studies exist, and launches no search.
`--verify-against DIR` compares the JSON artefacts of `results/` against a
reference directory leaf by leaf. It is a same-host instrument: the torch arms
are not guaranteed bit-identical across hardware, driver and library versions
(see below), so a cross-host comparison can fail on those arms without either run
being wrong. The comparison is every numeric leaf at the absolute tolerance
declared in `reproduce.py`, every string, boolean, null and empty container
exactly. Both directories must hold exactly the artefact inventory the step
registry declares, by filename. Only the execution metadata `git_commit`,
`timestamp`, `elapsed_min` and `n_jobs` is not compared, so agreement is
agreement of results, not proof of identical code; the figures and the document
are not compared.

Only the graph-head arms — GIN and bond-MPNN, in both the baseline panel and the
protocol ladder — the neural heads of the hyperparameter stages, and the search
itself need a CUDA device; every other arm is CPU-only. Each artefact records
its own `elapsed_min`, and the completion block records the whole run's elapsed
seconds; no end-to-end run has been timed at the current corpus scale, so no
total is claimed here. The forest arms' times scale with `PB_NJOBS` worker
processes. The hyperparameter search is not part of a plain run (see below) and
is the single largest cost when it is regenerated.

The repeated evaluation arms use ten seeds, 42 and 0 through 8, with the
per-seed values recorded in each artefact alongside the spread across them. The
list is declared once in `src/seeds.py`, so no experiment defines its own. In
the few-shot arms the cohort can fall below the full target count, because a
held-out set loses class balance once k of its rows move into training; the
dropped folds and the dropped repetitions are named per seed in those artefacts,
and `shot_rows` records, per seed, fold and repetition, the `pb_index` of every
row given as a shot, the distinct compounds among them and the query rows left
after every row sharing a shot compound is removed, so which compounds were
given and what the removal cost are both recoverable from the artefact.

Before the experiments run, the preflight rebuilds the five fold files — the
base and primary leave-one-target-out, leave-one-family-out, cross-publication
and temporal-prospective folds, the first three from the released corpus and
`src/families.py` and the latter two additionally from
`data/row_provenance.csv` — and compares each against the deposited file,
raising by name on the first differing key rather than overwriting it. Every
other deposited input, the embedding matrices included, stops the run by name
when absent rather than being silently rebuilt or skipped. `PB_NJOBS` sets the
number of worker processes for the forest arms; set it from the cgroup CPU quota
in `/sys/fs/cgroup/cpu.max` rather than from `nproc`, which on a shared host can
report several times the cores actually granted, and expect wall time to scale
inversely with the effective core count. The default is 24 workers.

Every frozen input listed in `data/v2_manifest.json` — the corpus, the
ADMET-AI predicted-property block, fold files, sequences, the secondary cohort,
the row sidecars and every embedding matrix the suite reads — is
sha256-verified at the start of the run
and again at the end, and the run fails by name on a mismatch and by name when a
declared input is absent (a removed input is never used silently). The manifest
also records the two headline cohort counts and the digests of the deposited
hyperparameter studies.

The reported cohort is `primary`: the LOTO single-accession targets with
constituent exclusion and SMILES deduplication. No corpus target carries more
than one accession, so on a fold held out by target the accession rule removes
no training row that the held-out mask does not already remove: it is the
identity on all 52 leave-one-target-out and all 23 leave-one-family-out folds,
and the `retained` cohort — the same 52 LOTO-eligible targets with both
exclusions set off — therefore differs from `primary` by SMILES deduplication
alone. The rule is load-bearing where a held-out set spans several targets,
which here is the three E3-ligase folds of `cross_e3` — CRBN, VHL and a residual
`Other` group (CRBN trains on 272 rows with the rule and 1,241 without) — and
that is why that arm sets it off. Each artefact records the measurement beside
the setting (`composite_targets`, `constituent_exclusion_effect`). `retained` is
a disclosed exclusions-off sensitivity cohort, not a co-primary one: many of its
training rows are identical by SMILES to its held-out test rows. Each panel arm
is evaluated on both.

The cohort eligibility gates — a minimum of 10 rows per target and an activity
rate in [0.1, 0.9], which admit 52 of the 158 targets — are a declared choice,
not a tuned one. The supplementary cohort eligibility-gate sensitivity analysis
holds the reference arm fixed and varies these gates one factor at a time,
reporting whether the reference value is stable at the suite's own resolution;
the primary definition is unchanged throughout. The activity-rate gate is
computed over the released labels, so eligibility conditions on a function of
the outcome and every per-cohort figure holds conditionally on that selection.
The same eligibility gates apply to the secondary cohort.

The `bond_mpnn` arm keeps the reverse bond and omits the initial-message
residual, so it is a simplified undirected bond-message network, not Chemprop's
directed MPNN, and is displayed with that qualification. The `gin` arm is
faithful to the paper at the layer level — GIN-0 convolutions over two-layer
MLPs with batch normalisation — but reads out the mean of the final layer only,
where the paper's Weisfeiler-Lehman equivalence result needs a sum readout
concatenated across layers, so the expressiveness guarantee does not carry over.
Both graph arms train under one declared regime, `GRAPH_TRAIN` in
`experiments/script_07_graph_heads.py`: hidden width 64, depth 3, Adam at
1e-3, unweighted logit cross-entropy, at most 100 epochs with early stopping on
validation AUROC at patience 10 and the best epoch's parameters restored,
batches of 64, and one part in ten of the fold's training rows held out for that
early stopping, grouped by canonical SMILES and stratified on the label. The
constants are declared once and consumed by the models, the trainer, the splitter
and the loaders, and the dict is recorded in the `_meta` of both graph arms and
of the two graph protocol heads, which otherwise carried the input dimensions
alone.

The sklearn and XGBoost arms of the engine are bit-reproducible given a seed and
independent of the worker count, which parallelises folds rather than fits; where
a script fits forests multi-threaded the parallel float summation reorders
reductions and values can differ at the order of 1e-16, below the reported
precision. The torch arms request deterministic algorithms through
`src/seeds.py`'s `use_deterministic_algorithms(True, warn_only=False)`, which
also sets `CUBLAS_WORKSPACE_CONFIG`; in the pinned torch build that variable is
a workspace-size setting only and no longer gates deterministic cuBLAS GEMM, so
`tests/test_determinism.py` — two processes compared bitwise — is the only check
that the neural heads are bit-stable, and it requires a CUDA device. Exact
numerical identity across different hardware, driver and library versions is not
guaranteed. The reported expected calibration error is a ten-bin equal-width
estimate; binning cancels error within a bin, so the value can understate the
true calibration error, and it is sensitive to the bin count and to the binning
scheme.

## Interpretation

The reproduction document carries only experiment names, field names and values:

- The declared equivalence margin (SESOI) is 0.02 AUROC. A verdict is about the
  implemented recipes and not about the architectures in general: the panel's
  arms are not trained alike, the forest arms fitting every training row of a
  fold under balanced class weights, the graph arms holding one part in ten of
  those rows back for early stopping under an unweighted loss and the boosted
  arm fitting every row unweighted. `results/equivalence.json` records that
  asymmetry as the measured row counts of each arm on one fold under
  `training_regimes`.
- The temporal-prospective experiment uses 1,850 training and 134 test
  rows over 16 test targets before compound exclusions and evaluation-specific
  filtering. Publication years are available for 3,140 of 3,181 rows; the
  2023 gap year excludes 1,156 rows. Only 8 of those 16 test targets carry both
  classes and are therefore scoreable, holding 111 of the 134 test rows; the
  other 8 admit no AUROC and are absent from `per_target`, so the reported macro
  is an 8-target measurement. `results/temporal.json` records the counts under
  `scoreability` and the per-target rows and actives under
  `test_target_profile`.
- Calibration reports two estimands under their own names: the pooled
  row-weighted value and the target-macro value, each with its across-seed
  dispersion, plus the target-clustered standard error of the seed-averaged
  per-target values. Across-seed dispersion is a dispersion, not the sampling
  uncertainty of the estimand. Every calibration curve describes one fitted
  model per (seed, fold) — the reference forest fitted on four of five
  group-disjoint parts of that fold's training rows, the calibrators fitted on
  the fifth, since a probability calibrator must be fitted on predictions the
  model did not train on. The raw curve is that model's own and is not the
  calibration of the reference arm `cell_1000`, which fits on all of the fold's
  training rows; `results/calibration.json` states this under `fitted_model`,
  with the measured fit and calibrator row counts, and every
  raw-against-calibrated difference in that artefact is within the one fitted
  model.
- `results/main_table.json` holds the main table's fields, read from the
  artefacts rather than retyped: per arm the macro AUROC, its 95%
  target-clustered interval (or the recorded reason an arm carries none), the
  average precision of the same predictions with its across-seed dispersion,
  the equivalence verdict where one was made, the seed count, the cohort and the
  folds scored, and the kind of arm with the query set its AUROC was computed
  over, since the column holds zero-shot and post-adaptation values alike, each
  field with the artefact field path it came from. Its `supplementary` block
  carries every quantity of the eight artefacts no other step and no figure
  reads — `cohort_cells`, `cohort_sensitivity`, `overlap`, `plm_scaling`,
  `similarity_sweep`, `cross_publication`, `temporal` and `tpddb_dc50` — each
  with its source field path, and states under `hand_transcribed` what is not
  emitted there and why. The step runs last for that reason.
- `results/contrasts.json` carries the protocol ladder as a contrast under
  `protocol_ladder`: per head each adjacent step of the four rungs and each rung
  against random cross-validation, as the mean paired per-target difference with
  a 95% target-clustered interval, the rungs asserted to score the same rows of
  the same targets first. It is a protocol contrast, outside the declared
  multiplicity family, and no hypothesis test is made on it.
- `results/cell_1000_predictions.json` and `results/retained_predictions.json`
  carry, per seed and fold, the `pb_index` of every scored row beside its label
  and its predicted probability, so a stored prediction is keyed to a corpus
  record rather than to array order; the arm's own artefact declares that key
  under `stored_predictions`, and `experiments/script_06_overlap.py` reads the
  rows through it.
- `results/figure_statistics.json` carries the values drawn in all seven
  figures, keyed by the `FIGURE_STATISTICS` map of `script_20_figures.py`,
  which the renderer checks is onto before writing. Every error bar is named
  there under `error_bar`: the protocol ladder, the contribution panels and the
  hyperparameter re-evaluation draw the target-clustered standard error, the
  equivalence panel its artefact's target-clustered interval, and the
  calibration bins, the family bars and the fANOVA importances draw a seed or
  study dispersion, labelled as such on the axis because no target axis exists
  within those units to cluster over. The stage comparison draws no identity
  line and no identity framing: its two axes are different stages, so they
  neither share their limits nor hold a square aspect.

## Hyperparameter search

The first three steps of the sequence under Reproduce generate the frozen
studies; that sequence is the canonical one and is not repeated here.

The search is two Optuna studies, seeded 0 and 1, of 500 trials each with 400
random startup trials, run sequentially in one process. The budget is declared
once as `N_TRIALS` (500) and `N_RANDOM` (400) in
`experiments/script_15_hpo_search.py`, which the command-line defaults and the
recorded study manifest both read, so they cannot diverge. A CUDA device is
required.

The studies are a frozen input, not a per-run computation: `--hpo-search`
writes them to `data/hpo_studies/` and records their sha256 digests under
`studies` in `data/v2_manifest.json`; a plain run verifies them against those
digests, input provenance, search source hashes and library versions before
reading them. With no record and no flag the run stops and names
`--hpo-search`; it never falls back to a fresh search or to partial defaults,
and it never overwrites an existing study directory. `--preflight --hpo-search`
skips the study check without launching the search.

What the studies pin, and therefore what must not change after the search runs:
`study_context()` in `experiments/script_15_hpo_search.py` digests that file
itself, `requirements.txt` and every `src/*.py`, and hashes every field of
`data/v2_manifest.json` except `studies`; `read_study()` refuses a study whose
context differs, and it recomputes the screening cohort, so the corpus, the
cohort definition and the eligibility gates are pinned too. Editing any of those
after a search invalidates the deposited studies and requires a new one. The
other numbered scripts, `reproduce.py`, this file, `CITATION.cff` and `tests/`
are not in that context and can be corrected afterwards. The digests are of
whole files, so a comment changed in `src/` is as fatal to a deposited study as
a changed computation. `PB_NJOBS` is recorded in the study but not compared, and
XGBoost is not guaranteed reproducible across thread counts, so hold one value
for the search and every replay.

The reproduction document carries each study's summary and then one line per
trial, holding that trial's parameters, seed and objective value; the frozen
study databases remain the authoritative, digest-gated per-trial record.

Interrupted runs are not resumable. Preserve an incomplete study directory
outside the checkout before restarting an unfrozen search. Restore completed
studies with their matching manifest. To restart an interrupted evaluation,
archive the partial results directory and retain the frozen studies unchanged.

Each trial is scored on a deterministic 15-target screening subset of the
52-target primary cohort — a uniform sample without replacement under the
canonical seed, its rule, count and identifiers stored in the study manifest —
at one model seed per trial. That objective is single-seed and selection-biased,
so it is not on the scale of the suite's ten-seed reference value. The
re-evaluation stage, `experiments/script_18_hpo_reevaluate.py`, re-evaluates the
ten distinct top configurations over all 52 primary targets at the full canonical
seed list and is the comparable, reference-scale stage, written to
`results/hpo_reevaluation.json`. Those 52 targets include
the 15 screening targets, so the re-evaluation is an expanded-cohort
re-evaluation and not an independent validation set, and its margin over the
reference carries the screening stage's selection. The artefact asserts that the
screened and never-screened targets partition the 52 and carries, as a
prespecified secondary under `unscreened_secondary`, each configuration's macro
AUROC over the 37 targets the search never scored and its paired difference
against the reference there with a 95% target-clustered interval; no
configuration was selected on those targets, no hypothesis test is made on them
and none joins the declared eighteen-test family. Those targets were never
scored by the search objective, but their labels were not unseen: a mask audit
recorded beside the secondary under `label_exposure` measures that all 37, and
all 1,570 of their labelled rows, lie in the training set of at least one of the
15 screened folds. The secondary is therefore a secondary analysis and not
independent validation, and no claim of independent validation rests on it. The
ten configurations are ranked by the search objective alone; the script raises
rather than rank or choose them by anything measured on the re-evaluated
cohort, which would add a second selection layer over the targets those
quantities are taken over.

## Directory structure

    reproduce.py        entry point: runs every experiment and writes the document
    README.md           this file
    requirements.txt    pinned dependencies
    LICENSE             code licence
    src/                shared code (cohort, data_utils, engine, evaluation,
                        families, features, seeds)
    experiments/        numbered experiment families, offline data preparation,
                        frozen-input builders and figure renderer
    CITATION.cff        how to cite this resource
    tests/              three tests, each a standalone script (pytest is not a pinned
                        dependency): `test_smoke.py`
                        (reference arm, CPU, under a minute), `test_validation.py`
                        (specification rejection surface, CPU, seconds) and
                        `test_determinism.py` (two-process bitwise determinism of the torch heads, CUDA)
    results/            artefacts and the reproduction document
    results/figures/    seven figures generated from the artefacts, all by script_20_figures.py
    data/               corpus, ADMET-AI properties, fold files, sequences, embeddings and HPO studies

Run the CPU smoke test with:

    PB_NJOBS=2 .venv/bin/python tests/test_smoke.py

Run the linter over every module with:

    .venv/bin/python -m pyflakes reproduce.py experiments src tests

The numbered scripts are not a one-to-one map of the experiments: 38 arms — the
architecture panel, the fourteen factorial cells, the one-at-a-time
configuration sweep, the few-shot arms, leave-one-family-out and cross-E3 — are
not standalone scripts but engine arms declared in the `ARMS` registry in
`reproduce.py` and dispatched by its `run_core`, so they carry no script number.
The five panel arms run on both cohorts, giving 43 engine artefacts. The
one-at-a-time sweep is the reference configuration with a single factor changed
— Morgan at 512 and 1,024 bits, radius 3, minimum leaf 1, no class weighting,
100 trees, and XGBoost at depth 3, depth 10, learning rate 0.03 and subsample
0.8 — and `sensitivity` in `results/main_table.json` lists each with the factor
it varies and its paired difference from the reference, the all-defaults arm
reported apart as the one that varies three at once.

`experiments/script_00_prepare_data.py`,
`experiments/script_02_build_embeddings.py` and
`experiments/script_22_admet_ai.py` are offline: the entry point never calls
them, they write outside the frozen inputs they describe, and
`script_00_prepare_data.py` needs the recorded upstream and legacy inputs, which
the repository does not ship. `script_22_admet_ai.py` builds
`data/admet_ai_2_0_1_predicted_properties.csv`, the registered ADMET block; it
runs only in a separate environment, since `admet-ai` pulls Chemprop and its
torch constraint conflicts with the pinned `torch`, and it is never installed
into `.venv`. The historical `data/admet_scores.csv`, seven ADMET cascade scores
on [0, 1] whose generating pipeline was not recovered, is no longer part of the
release: it is neither shipped nor registered in the manifest.

## Data provenance and licences

The software is licensed under the MIT licence (`LICENSE`). Third-party data and
model artefacts remain subject to their respective upstream terms; no blanket
redistribution licence is asserted for those inputs. The primary corpus derives
from the DegradeMaster PROTAC-8K release
(<https://zenodo.org/records/14715718>, CC BY 4.0), whose archive is pinned in
`experiments/script_00_prepare_data.py` by md5 and whose `protac.csv` is pinned
by sha256. PROTAC-8K derives from PROTAC-DB 3.0
(<https://cadd.zju.edu.cn/protacdb/downloads>), whose download agreement states
that neither the raw data nor derivative data may be redistributed to third
parties without written authorisation. Those terms conflict with redistributing
this corpus, and no resolution of that conflict is claimed here. The secondary
cohort derives from TPDdb (<https://tpddb.idrblab.net/download>), pinned by the
sha256 of both source tables; TPDdb states no licence or redistribution terms on
any of its pages.

The encoder checkpoints state: ESM-2 and ProstT5 MIT, MoLFormer Apache-2.0,
DeepChem/ChemBERTa-100M-MLM MIT. Target sequences come from UniProtKB (CC BY
4.0).

The same information is carried as structured fields in the `licences` block of
`data/v2_manifest.json`, so every deposited file and every checkpoint maps to
its origin without reading this paragraph: `sources` gives each upstream its URL
and the terms its own page states, `classes` gives what each asset class derives
from and its redistribution status (the PROTAC-DB chain recorded as unresolved,
not as a grant), `files` assigns one class to each of the 23 deposited inputs,
and `checkpoints` gives the licence of each pinned model and records that no
checkpoint is redistributed here. `experiments/script_00_prepare_data.py`
refuses to write a manifest in which a staged file has no class or a matrix was
built with a checkpoint whose terms are not declared.

    data/protac_bench.csv      corpus of 3,181 labelled PROTAC-8K entries (canonical SMILES,
                               source SMILES, target, E3 ligase, label) over 158 targets and
                               2,494 distinct compounds, 37.66% active; dc50_nm and dmax_pct are
                               present as columns but empty for every row. Of 3,260 labelled
                               PROTAC-8K source records, 79 were excluded from the inherited
                               cohort; these are exactly the labelled source records with blank
                               UniProt identifiers, listed in data/excluded_labelled_records.csv.
                               Models train on the canonical SMILES; the molecule embeddings are
                               built from source_smiles, which differs on 5 rows. Two duplicate
                               counts are reported of it, under duplication in results/corpus.json:
                               126 groups of rows identical in every column span 278 of the 3,181
                               rows, 152 of them repeats of a row already present, and 148 of the
                               3,004 (compound, target) pairs carry more than one row, over 325
                               rows. No row is dropped on either count
    data/tpddb_dc50.csv        secondary quantitative cohort: 1,621 (compound, target) pairs over
                               23 targets, 1,210 active, labelled by DC50 < 100 nM. Pairs with no
                               interpretable concentration and pairs with contradictory
                               classifications are excluded; 12 targets and 931 rows pass the
                               eligibility gates. The activity table matches the upstream
                               download; the historical main table differs from the current file.
    data/admet_ai_2_0_1_predicted_properties.csv
                               six ADMET properties predicted by ADMET-AI 2.0.1 (chemprop 2.3.1),
                               row-aligned to the corpus, the model's own values with no
                               clipping, imputation or probability conversion: caco2_wang
                               (log10 apparent permeability, log10(cm/s)), pampa_ncats
                               (probability of PAMPA permeability), hia_hou (probability of human
                               intestinal absorption), solubility_aqsoldb (log10 aqueous
                               solubility, log(mol/L)), pgp_broccatelli (probability of
                               P-glycoprotein inhibition) and lipophilicity_astrazeneca
                               (octanol/water logD at pH 7.4). A seventh endpoint,
                               clearance_hepatocyte_az (uL/min/10^6 cells), is excluded globally
                               — for every row, not per compound — because the model returns a
                               negative hepatocyte clearance for 904 of the 3,181 molecules
                               (worst -115.157), which the quantity cannot take, and clipping
                               into range was not acceptable. Excluding it does not make the
                               retained six in-domain: two of them reach values of the same
                               impossible kind, caco2_wang at -26.687 (a permeability of
                               10^-26.7 cm/s) and lipophilicity_astrazeneca at -15.261, on a
                               corpus whose molecules are almost all outside the drug-like range
                               these predictors were trained on, so the block is descriptive and
                               out of domain and no endpoint is a permeability or lipophilicity
                               estimate for these molecules. The exclusion is declared in the
                               builder's ENDPOINTS table and in the manifest, and the block's
                               descriptive statistics — per endpoint the count, minimum,
                               quartiles, median, maximum and extreme rows, the pairwise
                               correlations, the corpus molecular-weight distribution and the
                               excluded endpoint with its measurement — are written by
                               experiments/script_03_corpus.py into the admet_ai block of
                               results/corpus.json. The historical data/admet_scores.csv is no
                               longer part of the release
    data/loto_folds.json       base leave-one-target-out eligibility, 52 targets
    data/loto_primary_folds.json, data/lofo_folds.json
                               primary LOTO (52 targets) and leave-one-family-out folds
                               (23 family/superfamily groups over 52 targets), with all members
                               of the held-out group excluded from training; protein kinase
                               superfamily and BET assignments follow UniProtKB annotations,
                               built by experiments/script_01_build_folds.py
    data/cross_lab_folds.json, data/temporal_prospective_folds.json
                               cross-publication (30 targets, 84 qualifying paper holdouts, every
                               target a member of the 52-target primary cohort) and
                               temporal-prospective folds; rebuilt from the released corpus and
                               data/row_provenance.csv by experiments/script_01_build_folds.py and
                               compared against the deposited file at every run; each file's _meta
                               records its construction rule, and every fold is checkable against
                               the released labels: the cross-publication folds record the DOI,
                               entry count and activity rate of each held-out paper, the temporal
                               file its train and test counts, rates and target counts
    data/row_provenance.csv    per-row publication DOI and year, row-aligned to the corpus by
                               pb_index (a DOI for all 3,181 rows over 356 distinct DOI strings, pub_year
                               for 3,140), plus the upstream source row each assignment came from;
                               the input the two publication-based fold builders read. The DOIs
                               are re-derived from the upstream archive's own Article DOI column
                               by record identity and source-order alignment, not verified per row
                               against the literature; five rows carry a composite two-DOI string
                               inherited verbatim as one holdout identity; training excludes
                               any shared constituent DOI
    data/row_endpoints.csv     raw DC50 and Dmax strings retained in the curation record, keyed by
                               pb_index for the 1,913 of 3,181 corpus rows carrying at least one
                               (60.1% coverage): 1,552 carry a DC50 string, 1,176 a Dmax string and
                               815 both, of which 1,203 rows parse as a number and 567 parse as
                               both; the counts are recorded under row_endpoints in
                               data/v2_manifest.json. Recovered from that record
                               rather than re-extracted from the literature, which is a weaker
                               warrant than the rest of the deposit
    data/primary_row_ids.csv   compound_id and label per pb_index: the key back to the upstream
                               archive
    data/target_sequences.json UniProt sequences for the targets
    data/v2_manifest.json      cohort counts, the digests of the upstream archive and of the four
                               legacy inputs script_00_prepare_data.py reads (legacy_hashes), the sha256
                               of every frozen input and of the deposited HPO studies, and the
                               preparation audits (publication reassignment, DC50 parsing, the
                               excluded records), the recovered label rule (primary_labels), the
                               two label conventions audited against the inherited labels over the
                               released endpoint strings (v2_label_audit) and the
                               contradictory-label pairs (label_conflicts), and the
                               cross-publication arm's eligibility gate, primary-cohort
                               membership, with the decision that set it and the five targets
                               it removed (cross_publication_eligibility)
    data/hpo_studies/          the two deposited Optuna studies, digest-gated by the manifest and
                               regenerated only by reproduce.py --hpo-search
    data/embeddings/           frozen molecule and protein embedding matrices; a removed matrix
                               stops the run by name (experiments/script_02_build_embeddings.py
                               rebuilds them out of band, writing elsewhere). The default document
                               reads chemberta_rows.npy (the chemberta arm), esm2_650m_targets.npy
                               (the morgan_esm arm), the five esm2_8m/35m/150m/650m/3b_targets.npy
                               scales (the plm_scaling arm) and target_ids.npy (the target row
                               key). The remaining matrices are searched levels of the
                               hyperparameter search and are used in full-cohort replay when
                               selected: molformer_rows.npy is the molformer mol_encoder level and
                               prostt5_targets.npy is the T5 prot_encoder level;
                               provenance.json records how each matrix was built

The primary binary labels are inherited from upstream curation. The raw DC50 and
Dmax strings retained in `data/row_endpoints.csv`, covering 1,913 of 3,181 rows,
do not establish the binarisation rule for every record. The upstream deposit
does document a rule — low degradation when DC50 is at or above 100 nM and Dmax
is below 80%, high otherwise — but it does not reproduce the inherited labels,
so the rule recorded here was recovered by fitting: a positive label requires
every clause carrying a measurement to pass, at DC50 below 100 nM and Dmax at or
above 80%, which is the best of 120 conventions tried, three of them within 0.01
of it, and agrees with 1,626 of the 1,656 audited curation-record rows, 30
contradicting it and 14 of those under any monotone reading. Measured over the
1,913 released endpoint rows, the deposit's rule agrees with 859 of the 1,071
rows it decides — 1,632 of 1,913 when an absent or undecided clause is read as
not blocking its conjunction — against 1,509 of the 1,537 the fitted rule
decides; `v2_label_audit` in `data/v2_manifest.json` and `label_audit` in
`results/corpus.json` carry that audit with its parser's rejections and the
agreement at DC50 thresholds of 50, 100 and 1,000 nM. The `primary_labels` block
of `data/v2_manifest.json` carries the fitted record, including the superseded
rule and the scope of the curation-record audit; a result measured through these
labels therefore cannot exclude the labelling rule as its cause. Twenty-five
(compound, target) pairs carry contradictory labels across 54 rows, 24 of the
pairs inside the held-out set of 8 of the 52 primary folds and 52 of the rows
held out there, with byte-identical retained endpoint strings wherever both rows
carry them. The decision taken is to retain the inherited labels, record the
conflicts and report the ceiling: the labels are upstream curation taken
unmodified, and overriding 54 rows on our own judgement would reintroduce the
curation discretion the corpus replacement removed. The two rows of such a pair
agree in every corpus column but the label and in every ADMET-AI row, so every
model here scores them identically and exactly one of them is scored against a
label it cannot match; a tied pair with opposite labels contributes exactly one
half, so the value attainable on an affected fold is below its maximum. That is
a ceiling on the value measured under these labels and not a one-sided bound on
the value correct labels would give: correcting a label changes which
positive-negative pairs exist, so a corrected value can be lower as well as
higher. The other 44 primary folds carry no such ceiling.
`manifest.label_conflicts` lists the pairs and the decision, the
`label_conflicts` block of `results/corpus.json` adds the affected folds, the
affected held-out rows per fold and that ceiling under `bound`, and
`reproduce.py` fails by name if the count changes. No arm excludes these rows
and no sensitivity variant is reported: the options and their costs are recorded
under `label_conflicts.sensitivity`, the excluding variant being roughly one
additional reference-arm pass over the 52 primary folds at the ten canonical
seeds, so the ceiling is what this release says about their effect.

Molecule embeddings use `DeepChem/ChemBERTa-100M-MLM` (revision
`f5c45f44d3061f0346888f5c09db17ec1146d29d`); protein embeddings use
`facebook/esm2_t33_650M_UR50D` (revision
`08e4846e537177426273712802403f7ba8261b6c`). The T5 protein encoder is
`Rostlab/ProstT5` (revision `d7d097d5bf9a993ab8f68488b4681d6ca70db9e5`), whose
matrix is built to its model card's protocol: rare and ambiguous residues
(`[UZOB]`) mapped to X, one residue per whitespace-delimited token, the
`<AA2fold>` prefix that tells the bilingual encoder which of its two alphabets
it is reading, and a per-protein vector pooled over the residue positions alone,
with the prefix token, the terminator and the padding excluded. Every protein
matrix was built at a 1,022-token context, which truncates 29 of the 158 corpus
targets (32 of the 173 deposited sequences) to their N-terminal residues, so on
those targets every protein-encoder comparison here compares prefix
representations; the build and that truncation are recorded per matrix in
`data/embeddings/provenance.json` (`prostt5_input`, `protein_truncation`).
`molformer_rows.npy`, the searched `molformer` level, was built through the same
generic path as the ChemBERTa matrix — a masked mean of the final hidden states
at a 512-token context over `source_smiles` — and so without the
`deterministic_eval` setting and the `pooler_output` the
`ibm-research/MoLFormer-XL-both-10pct` model card's example uses, on SMILES
neither RDKit-canonicalised nor stripped of isomeric information as the card
reports its training data was, and over which 3 of the 2,494 encoded SMILES
exceed the card's 202-token training limit while none exceeds the builder's 512
(longest 326); the deviations and those counts are recorded under
`molformer_input` in `data/embeddings/provenance.json`.
`chemberta_rows.npy` is a different checkpoint from the one earlier releases
used, not a rebuild of it: the matrix and every number computed from it change.
Because it is not derived from the legacy copy,
`experiments/script_00_prepare_data.py` takes it as a required `--chemberta`
argument, pins it by sha256, stages it unmodified and writes its
`provenance.json` record from its own declaration, so the staged
`data/embeddings` tree equals the one the manifest gates with no step outside
the script. Every revision is pinned in the
`REVISIONS` table of `experiments/script_02_build_embeddings.py`; the matrices
themselves are frozen and digest-gated; regeneration writes separate files.

The recovered intermediate provenance archive is not required to reproduce
the experiments from the frozen inputs. Its LLM-derived cell-line, timepoint
and readout metadata are not used in these experiments.

## Submission archive

The supplement is the tracked tree at the commit under review, without `.git`,
`.venv`, `results/` or any other untracked file, since `git archive` writes
only tracked content:

    git archive --format=tar --prefix=protac-bench/ HEAD \
        -o ../protac-bench-supplement.tar
    sha256sum ../protac-bench-supplement.tar
    tar -tf ../protac-bench-supplement.tar | wc -l

Check it where it will be read, in an empty directory and against the deposited
digests, with the standard library alone:

    mkdir /tmp/supplement && tar -xf ../protac-bench-supplement.tar -C /tmp/supplement
    cd /tmp/supplement/protac-bench && python3 reproduce.py --verify-inputs

That pass verifies all 23 input digests and the declared counts they describe;
it imports no third-party package and asserts that at the end. No tag or release
is required: the archive names its commit through the `HEAD` it was written
from.

See `CITATION.cff` for the citation; it also names arXiv:2605.11764, the
version 1 preprint this release supersedes.
