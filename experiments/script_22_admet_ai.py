#!/usr/bin/env python
"""Offline ADMET-AI feature builder: the six-endpoint block over the corpus.

This replaces the historical ADMET cascade scores, whose generating pipeline was
not recovered, with the outputs of a named, versioned, MIT-licensed predictor.
It is a different feature-generation method, not a regeneration of the frozen
file: the endpoints carry physical units where the historical columns were all
on [0, 1], and the two do not agree. The block is predicted ADMET properties,
not the historical cascade scores.

Seven endpoints were considered; six are retained. `clearance_hepatocyte_az` is
excluded globally — from every row, not per compound — because ADMET-AI 2.0.1
extrapolates 904 of the 3,181 corpus molecules to a negative hepatocyte
clearance (worst -115.157 uL/min/10^6 cells), and clipping an impossible value
into range is not acceptable: it would silently change what the factor measures.
The exclusion is declared in the ENDPOINTS table below rather than left as an
absence, and the plausibility check still runs over the six retained endpoints,
so a rebuild on different predictions still raises. The exclusion itself is
re-measured on both build paths, scored here and read from a saved prediction
table alike, and raises rather than reports where the source column is absent or
the measurement has moved.

Not a runtime dependency of reproduce.py. admet-ai pulls Chemprop, whose torch
constraint conflicts with the frozen torch==2.15.0+cu132, so this runs in a
throwaway environment outside the project and never inside .venv:

    /usr/bin/python3.12 -m venv /tmp/admet/venv
    /tmp/admet/venv/bin/pip install --index-url https://download.pytorch.org/whl/cpu torch==2.15.0
    /tmp/admet/venv/bin/pip install admet-ai            # 2.0.1, checkpoints ship in the wheel
    /tmp/admet/venv/bin/python experiments/script_22_admet_ai.py --out <path>

A saved prediction table can be subset without re-scoring:

    python experiments/script_22_admet_ai.py --predictions <admet_predict.csv>

Scored from the corpus's canonical `smiles` column, in corpus order, one output
row per corpus row. The values are the model's own: no clipping, no imputation
and no probability conversion is applied anywhere in this file.
"""
import argparse
import pathlib

import numpy as np
import pandas as pd

CORPUS = 'data/protac_bench.csv'
SMILES_COLUMN = 'smiles'
ADMET_AI_VERSION = '2.0.1'

# project column -> (ADMET-AI column, task, unit, plausible range, exclusion)
#
# The range is a physical-plausibility check, not a calibration band: it rejects
# values the quantity cannot take, and nothing else. A regression on a log scale
# is unbounded in both directions, so a negative log solubility or a negative
# log permeability is ordinary and is not rejected; a negative hepatocyte
# clearance is physically impossible and is. Probabilities are rejected outside
# [0, 1]. `None` is no bound on that side.
#
# The fifth element is the exclusion: `None` for a retained endpoint, otherwise
# the reason the endpoint is excluded from the block for every row, with the
# measurement that excluded it. An excluded endpoint is neither written nor
# checked; it is kept in this table so the exclusion is a declared decision with
# its evidence attached rather than a silent absence.
# The measurement that excluded the hepatocyte-clearance endpoint, as numbers
# and not only as prose: the reason string below is built from them, and
# check_exclusion re-measures them wherever the source column is still present.
EXCL_ROWS, EXCL_N, EXCL_WORST = 3181, 904, -115.157

ENDPOINTS = {
    'caco2_wang': ('Caco2_Wang', 'regression',
                   'log10 apparent permeability, log10(cm/s)', (None, None), None),
    'pampa_ncats': ('PAMPA_NCATS', 'classification',
                    'probability of PAMPA permeability', (0.0, 1.0), None),
    'hia_hou': ('HIA_Hou', 'classification',
                'probability of human intestinal absorption', (0.0, 1.0), None),
    'solubility_aqsoldb': ('Solubility_AqSolDB', 'regression',
                           'log10 aqueous solubility, log(mol/L)', (None, None), None),
    'pgp_broccatelli': ('Pgp_Broccatelli', 'classification',
                        'probability of P-glycoprotein inhibition', (0.0, 1.0), None),
    'lipophilicity_astrazeneca': ('Lipophilicity_AstraZeneca', 'regression',
                                  'octanol/water logD at pH 7.4', (None, None), None),
    'clearance_hepatocyte_az': ('Clearance_Hepatocyte_AZ', 'regression',
                                'hepatocyte clearance, uL/min/10^6 cells',
                                (0.0, None),
                                'excluded globally from the block: ADMET-AI '
                                f'{ADMET_AI_VERSION} returns a negative hepatocyte clearance '
                                f'for {EXCL_N} of the {EXCL_ROWS:,} corpus molecules '
                                f'({100 * EXCL_N / EXCL_ROWS:.1f}%), worst '
                                f'{EXCL_WORST} uL/min/10^6 cells, which is physically impossible; '
                                'clipping into range is not acceptable, so the endpoint is '
                                'dropped for every row rather than per compound'),
}

# the endpoints the block is built from and the check is applied to
RETAINED = {k: v for k, v in ENDPOINTS.items() if v[4] is None}
EXCLUDED = {k: v[4] for k, v in ENDPOINTS.items() if v[4] is not None}


def check_plausible(df):
    """Raise on any physically impossible value, naming the endpoint, the count
    and the worst offender. A prediction outside an endpoint's physical range is
    an out-of-domain extrapolation, not a feature: it is rejected here rather
    than clipped, because clipping is a scientific choice that would have to be
    declared and would change what the factor measures. The check stays active
    over the retained endpoints, so a rebuild on other predictions still
    raises; the excluded endpoint is not checked because it is not built."""
    for column, (_, _, unit, (low, high), _) in RETAINED.items():
        values = df[column].to_numpy(dtype=np.float64)
        if not np.isfinite(values).all():
            raise ValueError(f'{column}: {(~np.isfinite(values)).sum()} '
                             f'non-finite values')
        for bound, bad, worst in ((low, values < low if low is not None else None, values.min()),
                                  (high, values > high if high is not None else None, values.max())):
            if bad is not None and bad.any():
                raise ValueError(
                    f'{column}: {int(bad.sum())} of {len(values)} values outside '
                    f'the physically possible range for {unit} (bound {bound}, '
                    f'worst {worst:.6g})')


def check_exclusion(preds):
    """Re-measure the exclusion wherever the supplied predictions still carry
    the excluded endpoint's source column: the row count, how many values fall
    below the endpoint's physical floor and the worst of them, against the
    declared measurement. The declaration is then a checked number and not a
    claim about a file nobody reads again."""
    for column, (source, _, unit, (low, _), reason) in ENDPOINTS.items():
        if reason is None:
            continue
        if source not in preds.columns:
            raise ValueError(
                f'{column}: these predictions carry no {source} column, so the '
                f'exclusion cannot be re-measured. The exclusion is what keeps '
                f'the endpoint out of the block for every row, and it is not '
                f'taken on trust: supply predictions carrying {source} or '
                f're-state EXCL_ROWS, EXCL_N and EXCL_WORST against the source '
                f'that is available.')
        values = preds[source].to_numpy(dtype=np.float64)
        got = (len(values), int((values < low).sum()), round(float(values.min()), 3))
        want = (EXCL_ROWS, EXCL_N, EXCL_WORST)
        if got != want:
            raise ValueError(
                f'{column}: these predictions give {got} as (rows, values below '
                f'{low} {unit}, worst), not the declared {want}; the exclusion '
                f'rests on a different measurement, so EXCL_ROWS, EXCL_N and '
                f'EXCL_WORST must be re-stated before the block is rebuilt')
        print('re-measured exclusion:', column, got)


def predict(smiles):
    """Every ADMET-AI column for a list of SMILES, in input order.

    The whole prediction frame is returned, the excluded endpoint's source
    column included, so check_exclusion re-measures the exclusion on this path
    as it does on the saved-prediction path."""
    from admet_ai import ADMETModel
    model = ADMETModel()
    preds = model.predict(smiles=list(smiles))
    if len(preds) != len(smiles):
        raise ValueError(f'ADMET-AI returned {len(preds)} rows for '
                         f'{len(smiles)} molecules')
    return preds


def retained_block(preds, n):
    """The six retained project columns from a prediction frame, in its order."""
    return pd.DataFrame(
        {column: preds[source].to_numpy(dtype=np.float32)
         for column, (source, _, _, _, _) in RETAINED.items()},
        index=range(n))


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--out', default='data/admet_ai_2_0_1_predicted_properties.csv',
                    help='destination CSV; an existing file is never overwritten')
    ap.add_argument('--predictions',
                    help='a saved admet_predict CSV to subset instead of '
                         'scoring here; must be row-aligned to the corpus')
    a = ap.parse_args()
    dest = pathlib.Path(a.out)
    if dest.exists():
        raise FileExistsError(f'{dest} exists; frozen inputs are not overwritten')

    smiles = pd.read_csv(CORPUS)[SMILES_COLUMN].astype(str).tolist()
    if a.predictions:
        preds = pd.read_csv(a.predictions)
        if len(preds) != len(smiles) or list(preds[SMILES_COLUMN]) != smiles:
            raise ValueError(f'{a.predictions} is not row-aligned to {CORPUS}')
    else:
        preds = predict(smiles)
    # both paths re-measure the exclusion before the block is built
    check_exclusion(preds)
    df = retained_block(preds, len(smiles))

    if df.shape != (len(smiles), len(RETAINED)):
        raise ValueError(f'built {df.shape}, expected '
                         f'({len(smiles)}, {len(RETAINED)})')
    check_plausible(df)
    df.to_csv(dest, index=False)
    print('wrote', dest, df.shape)
    for column, reason in EXCLUDED.items():
        print('excluded', column + ':', reason)


if __name__ == '__main__':
    main()
