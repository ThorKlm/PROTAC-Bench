"""Target-family subsets of the primary LOTO results."""
import json
import sys
import numpy as np
sys.path.insert(0, '.')
from scipy.stats import wilcoxon
from experiments.script_08_contrasts import _resolution
from src.families import FAMILY_MAP, KINASE_TARGETS, BET_TARGETS
from src.seeds import CANONICAL
from src.engine import versions


def main():
    ref = json.load(open("results/cell_1000.json"))
    full = json.load(open("results/cell_1110.json"))
    for d in (ref, full):
        if d["_meta"]["seeds"] != list(CANONICAL):
            raise ValueError("Unexpected seed list")

    a, b = ref["per_target"], full["per_target"]
    if set(a) != set(b):
        raise ValueError("Nonmatching reference and full-feature targets")

    targets = sorted(a)
    if any(FAMILY_MAP[t] == "Other" for t in targets):
        raise ValueError("Unassigned evaluation target")
    subsets = {
        "C0_all": targets,
        "C1_nonkinase": [t for t in targets if t not in KINASE_TARGETS],
        "C2_kinaseonly": [t for t in targets if t in KINASE_TARGETS],
        "C3_nobet": [t for t in targets if t not in BET_TARGETS],
        "C4_nokinase_nobet": [
            t for t in targets if t not in KINASE_TARGETS | BET_TARGETS]
    }

    conditions = {}
    for name, ts in subsets.items():
        if not ts:
            raise ValueError(f"Empty target subset: {name}")
        x = np.array([a[t] for t in ts])
        y = np.array([b[t] for t in ts])
        delta = y - x
        nz = int(np.count_nonzero(delta))
        # the same explicit defaults as script_08.WILCOXON, which declares this
        # test for every member of the multiplicity family
        p = (float(wilcoxon(delta, method='auto', zero_method='wilcox').pvalue)
             if len(ts) >= 2 and nz else None)
        conditions[name] = dict(
            n_targets=len(ts),
            n_targets_paired=len(ts),
            targets=list(ts),
            morgan_auroc=float(x.mean()),
            full_auroc=float(y.mean()),
            delta_full_vs_morgan=float(delta.mean()),
            wilcoxon_p=p,
            wilcoxon_resolution=_resolution(delta),
            n_nonzero_pairs=nz,
            wilcoxon_p_undefined=None if p is not None else "Fewer than two targets or all differences zero"
        )

    c0 = conditions["C0_all"]["morgan_auroc"]
    for row in conditions.values():
        row["morgan_mean_minus_all_targets"] = row["morgan_auroc"] - c0

    with open("results/nonkinase.json", "x") as f:
        json.dump(dict(
            conditions=conditions,
            _meta=dict(
                seeds=list(CANONICAL),
                sources=["cell_1000", "cell_1110"],
                **versions()
            )
        ), f, indent=2, allow_nan=False)


if __name__ == "__main__":
    main()
