"""Summarize validation macro F1 across three seeds after 2330 training steps."""

import argparse
import json
from pathlib import Path
from statistics import mean, stdev

from .data import GRID
from .engine import ROLES


def read_report(root, role, seed, steps):
    path = root / role / f"seed{seed}_step{steps}" / "metrics.json"
    result = json.loads(path.read_text())
    if (result["role"], result["seed"], result["updates"]) != (role, seed, steps):
        raise ValueError(f"Model, seed or step count mismatch in {path}")
    values = result["validation"]
    clean = values["clean"]["macro_f1"]
    noise, blur = (
        [values[f"{kind}_{i}"]["macro_f1"] for i in range(1, 6)] for kind in ("noise", "blur")
    )
    if any(sum(map(sum, values[k]["confusion"])) != 338 for k in GRID):
        raise ValueError(f"Expected 338 validation pairs per condition in {path}")
    return clean, mean(noise), mean(blur), mean(noise + blur)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("runs/experiments"))
    parser.add_argument("--roles", nargs="+", choices=ROLES, default=["full"])
    args = parser.parse_args()
    print("Model\tClean (%)\tNoise (%)\tBlur (%)\tDegraded mean (%)\tDegraded SD (pp)")
    for role in args.roles:
        columns = list(zip(*(read_report(args.out, role, s, 2330) for s in (17, 29, 43))))
        print(
            role,
            *(f"{100*mean(c):.2f}" for c in columns),
            f"{100*stdev(columns[-1]):.2f}",
            sep="\t",
        )


if __name__ == "__main__":
    main()
