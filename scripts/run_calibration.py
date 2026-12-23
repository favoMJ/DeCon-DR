import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np

from decondr.calibration import evaluate_triage


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--preds-npz", type=Path, required=True)
    ap.add_argument("--gamma", type=float, default=1.75)
    ap.add_argument("--severity-weight", type=int, default=3)
    ap.add_argument("--budget", type=float, default=0.10)
    args = ap.parse_args()

    with np.load(args.preds_npz, allow_pickle=False) as d:
        res = evaluate_triage(
            d["p_cal"],
            d["y_cal"],
            d["p_test"],
            d["y_test"],
            gamma=args.gamma,
            severity_weight=args.severity_weight,
            budget=args.budget,
        )
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
