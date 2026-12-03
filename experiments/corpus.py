#!/usr/bin/env python
"""Corpus composition of the benchmark: row count, unique targets and SMILES,
overall activity rate and E3 ligase breakdown. Written to results/corpus.json.
"""
import json, sys
import pandas as pd
sys.path.insert(0, '.')
from src.engine import versions


def main():
    out = 'results/corpus.json'
    df = pd.read_csv('data/protac_bench.csv')
    res = dict(n_rows=int(len(df)),
               n_unique_targets=int(df.target_uniprot.nunique()),
               n_unique_smiles=int(df.smiles.nunique()),
               activity_rate=round(float(df.label.mean()), 4),
               e3_type={k: int(x) for k, x in df.e3_type.value_counts().items()},
               _meta=dict(**versions()))
    json.dump(res, open(out, 'w'), indent=1)
    print('wrote', out, file=sys.stderr)


if __name__ == '__main__':
    main()
