"""Reference LOTO evaluation on the quantitative TPDdb cohort."""
import json
import numpy as np
from src.cohort import load
from src.data_utils import compute_morgan
from src.engine import run
from src.seeds import CANONICAL


def main():
    c = load(
        data="data/tpddb_dc50.csv",
        gates=dict(min_n=10, min_rate=0.1, max_rate=0.9)
    )

    actual = (
        len(c["df"]),
        int(c["y"].sum()),
        len(c["eligible"]),
        int(np.isin(c["tg"], c["eligible"]).sum())
    )

    if actual != (1621, 1210, 12, 931):
        raise ValueError(f"Unexpected TPDdb cohort: {actual}")

    X = compute_morgan(c["smi"])
    result = run("tpddb_dc50", dict(morgan=True),
                 c, X, None, CANONICAL, store=False)

    if set(result["per_target"]) != set(c["eligible"]):
        raise ValueError("TPDdb evaluation target mismatch")

    result["audit"] = json.load(open("data/v2_manifest.json"))["secondary"]

    with open("results/tpddb_dc50.json", "x") as f:
        json.dump(result, f, indent=2, allow_nan=False)


if __name__ == "__main__":
    main()
