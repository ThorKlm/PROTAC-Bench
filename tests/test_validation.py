"""Regression test over the specification rejection surface.

Every arm reaches the engine through src.engine.validate_spec, and src.engine.run
calls it before anything is fitted. This test holds that surface in place: each
invalid specification must raise the named error -- the exception type and the
message that identifies the fault -- not merely raise, and it must do so through
run() as well as through validate_spec(). Every specification the ARMS registry
declares, on both cohorts, and every forest override value at a boundary of its
constraint must be accepted, so a validator that rejected everything could not
pass. The checks run() makes on the matrices it is handed are covered too, as
are the ADMET-AI loader's column check and the agreement between the recorded
graph training regime and the code that consumes it. Nothing is fitted and no
deposited data file is read; the loader cases read CSVs this test writes into a
temporary directory. Standalone (python tests/test_validation.py) or under
pytest; completes in seconds on CPU.
"""
import inspect
import json
import os
import re
import sys
import tempfile

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
os.chdir(ROOT)  # the suite addresses its inputs by paths relative to the repo root

import numpy as np

from src.cohort import folds_from_file
from src.data_utils import admet_ai_columns, load_admet_ai
from src.engine import run, validate_spec
from src.seeds import CANONICAL
from reproduce import ARMS, COHORTS, DUAL_COHORT

try:
    import pytest
    parametrize = pytest.mark.parametrize
except ImportError:  # standalone, without pytest installed
    def parametrize(*args, **kwargs):
        return lambda f: f

XGB = dict(morgan=True, model='xgb')

# (label, specification, exception type, message pattern)
REJECTED = [
    # unknown specification keys
    ('legacy admet key', dict(admet=False), ValueError, r"Unknown specification keys: \{'admet'\}"),
    ('unknown key', dict(morgan=True, bogus=1), ValueError, r"Unknown specification keys: \{'bogus'\}"),
    ('graph key on an engine arm', dict(morgan=True, graph={}), ValueError, r"Unknown specification keys: \{'graph'\}"),
    ('not a dict: string', 'morgan', TypeError, r'Specification must be a dict'),
    ('not a dict: list', ['morgan'], TypeError, r'Specification must be a dict'),
    ('not a dict: None', None, TypeError, r'Specification must be a dict'),
    # invalid parameter values
    ('feature flag is an int', dict(morgan=1), ValueError, r'morgan must be boolean'),
    ('feature flag is a string', dict(morgan=True, esm='yes'), ValueError, r'esm must be boolean'),
    ('feature flag is None', dict(morgan=True, admet_ai=None), ValueError, r'admet_ai must be boolean'),
    ('negative k', dict(morgan=True, k=-1), ValueError, r'Invalid k: -1'),
    ('float k', dict(morgan=True, k=1.0), ValueError, r'Invalid k: 1\.0'),
    ('boolean k', dict(morgan=True, k=True), ValueError, r'Invalid k: True'),
    ('zero reps', dict(morgan=True, k=5, reps=0), ValueError, r'Invalid reps: 0'),
    ('zero nbits', dict(morgan=True, nbits=0), ValueError, r'Invalid nbits: 0'),
    ('string nbits', dict(morgan=True, nbits='2048'), ValueError, r'Invalid nbits: 2048'),
    ('negative radius', dict(morgan=True, radius=-1), ValueError, r'Invalid radius: -1'),
    ('unknown shot selection', dict(morgan=True, k=5, shots='top'), ValueError, r'Invalid shot selection'),
    ('xgb n_estimators 0', dict(XGB, xgb=dict(n_estimators=0)), ValueError, r'Invalid XGBoost n_estimators'),
    ('xgb max_depth 0', dict(XGB, xgb=dict(max_depth=0)), ValueError, r'Invalid XGBoost max_depth'),
    ('xgb float max_depth', dict(XGB, xgb=dict(max_depth=3.5)), ValueError, r'Invalid XGBoost max_depth'),
    ('xgb boolean max_depth', dict(XGB, xgb=dict(max_depth=True)), ValueError, r'Invalid XGBoost max_depth'),
    ('xgb learning_rate 0', dict(XGB, xgb=dict(learning_rate=0)), ValueError, r'Invalid XGBoost learning_rate'),
    ('xgb learning_rate above 1', dict(XGB, xgb=dict(learning_rate=1.5)), ValueError, r'Invalid XGBoost learning_rate'),
    ('xgb boolean learning_rate', dict(XGB, xgb=dict(learning_rate=True)), ValueError, r'Invalid XGBoost learning_rate'),
    ('xgb subsample above 1', dict(XGB, xgb=dict(subsample=1.2)), ValueError, r'Invalid XGBoost subsample'),
    ('xgb negative subsample', dict(XGB, xgb=dict(subsample=-0.5)), ValueError, r'Invalid XGBoost subsample'),
    # invalid random-forest override values
    ('rf negative n_estimators', dict(morgan=True, rf=dict(n_estimators=-5)), ValueError, r'Invalid forest n_estimators: -5'),
    ('rf n_estimators 0', dict(morgan=True, rf=dict(n_estimators=0)), ValueError, r'Invalid forest n_estimators: 0'),
    ('rf float n_estimators', dict(morgan=True, rf=dict(n_estimators=100.0)), ValueError, r'Invalid forest n_estimators: 100\.0'),
    ('rf boolean n_estimators', dict(morgan=True, rf=dict(n_estimators=True)), ValueError, r'Invalid forest n_estimators: True'),
    ('rf None n_estimators', dict(morgan=True, rf=dict(n_estimators=None)), ValueError, r'Invalid forest n_estimators: None'),
    ('rf string min_samples_leaf', dict(morgan=True, rf=dict(min_samples_leaf='3')), ValueError, r"Invalid forest min_samples_leaf: '3'"),
    ('rf min_samples_leaf 0', dict(morgan=True, rf=dict(min_samples_leaf=0)), ValueError, r'Invalid forest min_samples_leaf: 0'),
    ('rf min_samples_leaf 1.0', dict(morgan=True, rf=dict(min_samples_leaf=1.0)), ValueError, r'Invalid forest min_samples_leaf: 1\.0'),
    ('rf boolean min_samples_leaf', dict(morgan=True, rf=dict(min_samples_leaf=True)), ValueError, r'Invalid forest min_samples_leaf: True'),
    ('rf max_features above 1', dict(morgan=True, rf=dict(max_features=7.5)), ValueError, r'Invalid forest max_features: 7\.5'),
    ('rf max_features 0', dict(morgan=True, rf=dict(max_features=0)), ValueError, r'Invalid forest max_features: 0'),
    ('rf max_features 0.0', dict(morgan=True, rf=dict(max_features=0.0)), ValueError, r'Invalid forest max_features: 0\.0'),
    ('rf removed max_features auto', dict(morgan=True, rf=dict(max_features='auto')), ValueError, r"Invalid forest max_features: 'auto'"),
    ('rf boolean max_features', dict(morgan=True, rf=dict(max_features=True)), ValueError, r'Invalid forest max_features: True'),
    ('rf unknown class_weight', dict(morgan=True, rf=dict(class_weight='bogus')), ValueError, r"Invalid forest class_weight: 'bogus'"),
    ('rf class_weight list', dict(morgan=True, rf=dict(class_weight=[{0: 1, 1: 2}])), ValueError, r'Invalid forest class_weight: \['),
    ('rf class_weight missing a class', dict(morgan=True, rf=dict(class_weight={0: 1})), ValueError, r'Invalid forest class_weight: \{0: 1\}'),
    ('rf class_weight negative', dict(morgan=True, rf=dict(class_weight={0: 1, 1: -2})), ValueError, r'Invalid forest class_weight: \{0: 1, 1: -2\}'),
    ('rf class_weight zero', dict(morgan=True, rf=dict(class_weight={0: 0, 1: 1})), ValueError, r'Invalid forest class_weight: \{0: 0, 1: 1\}'),
    ('rf class_weight nan', dict(morgan=True, rf=dict(class_weight={0: 1, 1: float('nan')})), ValueError, r'Invalid forest class_weight: \{0: 1, 1: nan\}'),
    ('rf class_weight boolean keys', dict(morgan=True, rf=dict(class_weight={False: 1, True: 2})), ValueError, r'Invalid forest class_weight: \{False: 1, True: 2\}'),
    # unsupported models
    ('unsupported model: svm', dict(morgan=True, model='svm'), ValueError, r'Unknown model: svm'),
    ('unsupported model: graph head', dict(morgan=True, model='gin'), ValueError, r'Unknown model: gin'),
    ('unsupported model: None', dict(morgan=True, model=None), ValueError, r'Unknown model: None'),
    ('unsupported model: wrong case', dict(morgan=True, model='RF'), ValueError, r'Unknown model: RF'),
    # incompatible configurations
    ('no feature block', dict(morgan=False), ValueError, r'No feature block selected'),
    ('every feature block off',
     dict(morgan=False, transfer=False, admet_ai=False, chemberta=False, esm=False),
     ValueError, r'No feature block selected'),
    ('rf overrides on an xgb arm', dict(XGB, rf=dict(n_estimators=10)), ValueError, r'Inapplicable model overrides: rf'),
    ('xgb overrides on an rf arm', dict(morgan=True, xgb=dict(max_depth=3)), ValueError, r'Inapplicable model overrides: xgb'),
    ('rf overrides on a knn arm', dict(morgan=True, model='knn', rf=dict(n_estimators=10)), ValueError, r'Inapplicable model overrides: rf'),
    ('rf overrides not a dict', dict(morgan=True, rf=5), ValueError, r'Inapplicable model overrides: rf'),
    ('unknown rf parameter', dict(morgan=True, rf=dict(bootstrap=False)), ValueError, r"Unknown rf parameters: \{'bootstrap'\}"),
    ('rf n_jobs is not overridable', dict(morgan=True, rf=dict(n_jobs=4)), ValueError, r"Unknown rf parameters: \{'n_jobs'\}"),
    ('unknown xgb parameter', dict(XGB, xgb=dict(gamma=1)), ValueError, r"Unknown xgb parameters: \{'gamma'\}"),
    ('shot selection without k', dict(morgan=True, shots='band'), ValueError, r'Invalid shot selection'),
    ('shot selection at k=0', dict(morgan=True, k=0, shots='random'), ValueError, r'Invalid shot selection'),
    ('Morgan geometry without a Morgan block', dict(morgan=False, chemberta=True, nbits=512), ValueError, r'Morgan geometry without a Morgan feature block'),
    ('Morgan radius without a Morgan block', dict(morgan=False, esm=True, radius=3), ValueError, r'Morgan geometry without a Morgan feature block'),
    ('kNN with a second block', dict(morgan=True, esm=True, model='knn'), ValueError, r'Tanimoto kNN requires Morgan-only features'),
    ('kNN without Morgan', dict(morgan=False, chemberta=True, model='knn'), ValueError, r'Tanimoto kNN requires Morgan-only features'),
    # malformed exclusions
    ('exclusions not a dict', dict(morgan=True, exclusions=['family']), ValueError, r'Invalid exclusions'),
    ('exclusions None', dict(morgan=True, exclusions=None), ValueError, r'Invalid exclusions'),
    ('unknown exclusion', dict(morgan=True, exclusions=dict(scaffold=True)), ValueError, r'Invalid exclusions'),
    ('exclusion flag is an int', dict(morgan=True, exclusions=dict(family=1)), ValueError, r'Exclusion flags must be boolean'),
    ('exclusion flag is a string', dict(morgan=True, exclusions=dict(dedup='no')), ValueError, r'Exclusion flags must be boolean'),
]

# every specification the registry declares, as run_core hands it to the engine
DECLARED = [(f'{name}/{cohort[0]}', dict(spec, exclusions=cohort[2]) if cohort[2] else spec)
            for name, spec, _, _ in ARMS
            for cohort in (COHORTS if name in DUAL_COHORT else COHORTS[:1])]

# forest override values at and inside each boundary of the constraint, which
# must be accepted, so the value checks cannot pass by refusing every override
RF_ACCEPTED = [(f'rf {k}={v!r}', dict(morgan=True, rf={k: v})) for k, v in (
    ('n_estimators', 1), ('n_estimators', 500),
    ('min_samples_leaf', 1), ('min_samples_leaf', 0.25),
    ('max_features', 'sqrt'), ('max_features', 'log2'), ('max_features', None),
    ('max_features', 1), ('max_features', 0.5), ('max_features', 1.0),
    ('class_weight', None), ('class_weight', 'balanced'),
    ('class_weight', 'balanced_subsample'), ('class_weight', {0: 1, 1: 2.5}))]
DECLARED += RF_ACCEPTED

# the checks run() makes on what it is handed, after the specification is valid:
# (label, specification, Morgan width, ADMET-AI matrix builder, message pattern)
N = 4
MISMATCHED = [
    ('Morgan matrix narrower than the default geometry', dict(morgan=True), 1024,
     lambda: None, r'Morgan matrix does not match declared geometry'),
    ('Morgan matrix wider than the declared nbits', dict(morgan=True, nbits=512), 2048,
     lambda: None, r'Morgan matrix does not match declared geometry'),
    ('ADMET-AI block selected, matrix absent', dict(morgan=True, admet_ai=True), 2048,
     lambda: None, r'Invalid ADMET-AI matrix'),
    ('ADMET-AI matrix of the superseded seven columns', dict(morgan=True, admet_ai=True), 2048,
     lambda: np.zeros((N, 7)), r'Invalid ADMET-AI matrix'),
    ('ADMET-AI matrix with the wrong row count', dict(morgan=True, admet_ai=True), 2048,
     lambda: np.zeros((N + 1, 6)), r'Invalid ADMET-AI matrix'),
    ('ADMET-AI matrix holding a NaN', dict(morgan=True, admet_ai=True), 2048,
     lambda: np.full((N, 6), np.nan), r'Nonfinite ADMET-AI values'),
]


# the ADMET-AI loader: the block is addressed by column position everywhere, so a
# renamed, reordered, missing or additional column must be named here, not fitted.
# (label, columns written, message pattern)
ADMET_COLUMNS = list(admet_ai_columns())
ADMET_REJECTED = [
    ('a renamed endpoint', ['admet_' + c for c in ADMET_COLUMNS],
     r'must be the 6 declared endpoints'),
    ('the endpoints reordered', list(reversed(ADMET_COLUMNS)),
     r'must be the 6 declared endpoints'),
    ('one endpoint missing', ADMET_COLUMNS[:-1], r"missing \['lipophilicity_astrazeneca'\]"),
    ('the excluded endpoint appended', ADMET_COLUMNS + ['clearance_hepatocyte_az'],
     r"unexpected \['clearance_hepatocyte_az'\]"),
    ('the superseded seven cascade scores', [f'admet_{i}' for i in range(7)],
     r'7 columns'),
]


def write_admet_csv(directory, columns, rows=4):
    path = os.path.join(directory, 'block.csv')
    with open(path, 'w') as f:
        f.write(','.join(columns) + '\n')
        for _ in range(rows):
            f.write(','.join('0.5' for _ in columns) + '\n')
    return path


# released fold files are read by index, and NumPy takes a negative index from
# the end of the corpus, so a fold file naming one would hold out a row it does
# not list. (label, the fold entry written, message pattern)
FOLD_REJECTED = [
    ('a negative row index', {'F': {'test_indices': [0, -1]}},
     r'holds negative row indices \[-1\]'),
    ('a duplicate row index', {'F': {'test_indices': [0, 1, 1]}},
     r'holds duplicate row indices \[1\]'),
    ('a row index beyond the corpus', {'F': {'test_indices': [0, 4]}},
     r'holds row indices at or beyond the 4 corpus rows: \[4\]'),
    ('a bare list of row indices', {'F': [0, -2]},
     r'holds negative row indices \[-2\]'),
]


def write_fold_file(directory, entry):
    path = os.path.join(directory, 'folds.json')
    with open(path, 'w') as f:
        json.dump(dict(_meta={'n_targets': 1}, **entry), f)
    return path


def raises_named(call, exc, pattern, label):
    """The call must raise exactly `exc`, with a message matching `pattern`."""
    try:
        call()
    except Exception as e:
        assert type(e) is exc, f'{label}: raised {type(e).__name__}, not {exc.__name__}: {e}'
        assert re.search(pattern, str(e)), f'{label}: message {str(e)!r} does not match {pattern!r}'
        return
    raise AssertionError(f'{label}: accepted, expected {exc.__name__} matching {pattern!r}')


def engine_run(spec, width=2048, Xa=None):
    """run() on a four-row stand-in cohort: it must refuse before it reads more."""
    return run('rejected', spec, {'y': np.zeros(N)}, np.zeros((N, width)), Xa,
               list(CANONICAL)[:1])


@parametrize('label,spec,exc,pattern', REJECTED, ids=[c[0] for c in REJECTED])
def test_invalid_specification_is_rejected_by_name(label, spec, exc, pattern):
    raises_named(lambda: validate_spec(spec), exc, pattern, label)
    # the engine itself refuses the same specification with the same error
    raises_named(lambda: engine_run(spec), exc, pattern, f'{label} (through run)')


@parametrize('label,spec', DECLARED, ids=[c[0] for c in DECLARED])
def test_declared_specification_is_accepted(label, spec):
    validate_spec(spec)


@parametrize('label,spec,width,Xa,pattern', MISMATCHED, ids=[c[0] for c in MISMATCHED])
def test_mismatched_inputs_are_rejected_by_name(label, spec, width, Xa, pattern):
    validate_spec(spec)  # the specification is valid; the mismatch is in the inputs
    raises_named(lambda: engine_run(spec, width, Xa()), ValueError, pattern, label)


@parametrize('label,columns,pattern', ADMET_REJECTED, ids=[c[0] for c in ADMET_REJECTED])
def test_admet_ai_block_columns_are_rejected_by_name(label, columns, pattern):
    with tempfile.TemporaryDirectory() as d:
        path = write_admet_csv(d, columns)
        raises_named(lambda: load_admet_ai(path), ValueError, pattern, label)


def test_declared_admet_ai_block_is_accepted():
    with tempfile.TemporaryDirectory() as d:
        A = load_admet_ai(write_admet_csv(d, ADMET_COLUMNS))
    assert A.shape == (4, 6) and A.dtype == np.float32


def test_graph_training_regime_matches_the_code():
    """GRAPH_TRAIN is what the graph code actually uses: each recorded value is
    checked against the signature default or the constant that consumes it."""
    from experiments.script_07_graph_heads import (
        GIN, BondMPNN, GRAPH_TRAIN, train_gnn, graph_split, BATCH_SIZE, INNER_SPLITS)

    def default(fn, name):
        return inspect.signature(fn).parameters[name].default

    for name in ('lr', 'epochs', 'patience'):
        assert GRAPH_TRAIN[name] == default(train_gnn, name), name
    for cls in (GIN, BondMPNN):
        assert GRAPH_TRAIN['hidden'] == default(cls, 'hidden'), cls.__name__
        assert GRAPH_TRAIN['depth'] == default(cls, 'depth'), cls.__name__
    assert GRAPH_TRAIN['batch_size'] == BATCH_SIZE
    assert GRAPH_TRAIN['inner_splits'] == INNER_SPLITS
    # the inner split is the one graph_split builds, named in the declaration
    source = inspect.getsource(graph_split)
    assert 'StratifiedGroupKFold' in source and 'n_splits=INNER_SPLITS' in source
    assert 'groups = [g.smiles for g in graphs]' in source
    for term in ('StratifiedGroupKFold', 'Adam', 'validation AUROC'):
        assert any(term in str(v) for v in GRAPH_TRAIN.values()), term


@parametrize('label,entry,pattern', FOLD_REJECTED, ids=[c[0] for c in FOLD_REJECTED])
def test_invalid_fold_indices_are_rejected_by_name(label, entry, pattern):
    c = {'tg': np.array(['A', 'A', 'B', 'B'])}
    with tempfile.TemporaryDirectory() as d:
        path = write_fold_file(d, entry)
        raises_named(lambda: folds_from_file(c, path), ValueError, pattern, label)


def test_declared_fold_indices_are_accepted():
    c = {'tg': np.array(['A', 'A', 'B', 'B'])}
    with tempfile.TemporaryDirectory() as d:
        folds = folds_from_file(c, write_fold_file(d, {'F': {'test_indices': [1, 3]}}))
    assert [nm for nm, _ in folds] == ['F']
    assert folds[0][1].tolist() == [False, True, False, True]


def test_wilcoxon_resolution_is_what_the_call_does():
    """The recorded resolution of scipy.stats.wilcoxon at method="auto" must be
    the branch the call actually took, including under ties, where the exact
    null no longer holds: the declared metadata is checked against the library,
    not against its docstring."""
    from scipy.stats import wilcoxon
    from experiments.script_08_contrasts import _resolution, paired

    def p_at(d, method):
        return float(wilcoxon(np.asarray(d, float), method=method,
                              zero_method='wilcox').pvalue)

    untied = np.random.RandomState(1).normal(size=20)
    tied_large = np.array([0.1] * 7 + [-0.2] * 6 + [0.3, 0.4, -0.5, 0.6, 0.7,
                                                    0.8, 0.9])
    tied_small = np.array([0.1, 0.1, 0.1, -0.2, -0.2, 0.3, 0.4, -0.5, 0.6, 0.7])
    with_zeros = np.array([0.0, 0.0, 0.0] + tied_small.tolist())
    # an untied 52-pair vector carrying two zeros: the case that separates the
    # branch rule from the statistic's effective n. Fifty non-zero differences
    # would be inside the exact branch's cut-off, but the decision is made on
    # the full vector of 52 and the two zeros disqualify the exact branch twice
    # over, so scipy returns the asymptotic p.
    signs = np.where(np.arange(50) % 2, 1.0, -1.0)
    untied_52_with_zeros = np.concatenate(
        [np.arange(1, 51) / 100 * signs, [0.0, 0.0]])

    assert _resolution(untied)['method'] == 'exact'
    assert p_at(untied, 'auto') == p_at(untied, 'exact')

    r = _resolution(tied_large)
    assert r['method'] == 'asymptotic' and r['tied_absolute_differences']
    assert p_at(tied_large, 'auto') == p_at(tied_large, 'asymptotic')
    assert p_at(tied_large, 'auto') != p_at(tied_large, 'exact')

    r = _resolution(tied_small)
    assert r['method'] == 'exhaustive permutation' and r['n_differences'] == 10
    assert p_at(tied_small, 'auto') not in (p_at(tied_small, 'exact'),
                                            p_at(tied_small, 'asymptotic'))

    # a zero difference disqualifies the exact branch as a tie does, and both
    # cut-offs are on the full paired vector: 13 pairs of which 3 are zero is
    # resolved by permutation, not by the exact branch the 10 non-zero
    # differences would otherwise reach
    r = _resolution(with_zeros)
    assert r['method'] == 'exhaustive permutation'
    assert (r['n_pairs'], r['n_differences'], r['n_zero_differences']) == (13, 10, 3)

    r = _resolution(untied_52_with_zeros)
    assert r['method'] == 'asymptotic' and not r['tied_absolute_differences']
    assert (r['n_pairs'], r['n_differences'], r['n_zero_differences']) == (52, 50, 2)
    assert (p_at(untied_52_with_zeros, 'auto')
            == p_at(untied_52_with_zeros, 'asymptotic')
            != p_at(untied_52_with_zeros, 'exact'))

    # every difference zero: no test is made and the reason is recorded
    keys = [f't{i}' for i in range(5)]
    flat = {k: 0.5 for k in keys}
    t, dl, p = paired(flat, dict(flat))
    assert p is None and _resolution(dl) is None
    assert len(t) == len(keys) and not dl.any()


def test_case_labels_are_unique():
    for cases in (REJECTED, DECLARED, MISMATCHED, ADMET_REJECTED, FOLD_REJECTED):
        labels = [c[0] for c in cases]
        assert len(labels) == len(set(labels))


if __name__ == '__main__':
    for case in REJECTED:
        test_invalid_specification_is_rejected_by_name(*case)
    for case in DECLARED:
        test_declared_specification_is_accepted(*case)
    for case in MISMATCHED:
        test_mismatched_inputs_are_rejected_by_name(*case)
    for case in ADMET_REJECTED:
        test_admet_ai_block_columns_are_rejected_by_name(*case)
    for case in FOLD_REJECTED:
        test_invalid_fold_indices_are_rejected_by_name(*case)
    test_declared_fold_indices_are_accepted()
    test_declared_admet_ai_block_is_accepted()
    test_graph_training_regime_matches_the_code()
    test_wilcoxon_resolution_is_what_the_call_does()
    test_case_labels_are_unique()
    print(f'validation test passed: {len(REJECTED)} specifications rejected by name, '
          f'{len(DECLARED) - len(RF_ACCEPTED)} declared specifications and '
          f'{len(RF_ACCEPTED)} boundary forest overrides accepted, '
          f'{len(MISMATCHED)} input mismatches rejected by name, '
          f'{len(ADMET_REJECTED)} ADMET-AI column layouts rejected by name, '
          f'{len(FOLD_REJECTED)} fold-index faults rejected by name, '
          f'graph training regime agrees with the code, '
          f'Wilcoxon resolution agrees with scipy under ties, zeros and the '
          f'52-pair cut-off')
