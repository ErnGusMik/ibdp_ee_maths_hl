
"""Estimate time-complexity exponents from experiment CSV data."""

import csv
import math
from pathlib import Path


RESULTS = Path("results")


def read_csv(path):
    with path.open(
        newline="", encoding="utf-8"
    ) as file:
        return list(csv.DictReader(file))


def regression(data):
    """
    Fit T(n) = c*n^alpha using log-log regression.

    Returns:
        alpha: power-law exponent
        c: multiplicative coefficient
        r2: goodness of fit in logarithmic space
    """

    xs = [math.log(n) for n, t in data]
    ys = [math.log(t) for n, t in data]

    xm = sum(xs) / len(xs)
    ym = sum(ys) / len(ys)

    sxx = sum(
        (x - xm)**2 for x in xs
    )

    if len(xs) < 3 or sxx == 0:
        raise ValueError(
            "Need at least three distinct subgroup sizes"
        )

    alpha = sum(
        (x - xm)*(y - ym)
        for x, y in zip(xs, ys)
    ) / sxx

    intercept = ym - alpha*xm

    fitted = [
        intercept + alpha*x
        for x in xs
    ]

    sst = sum(
        (y - ym)**2 for y in ys
    )

    r2 = (
        1 - sum(
            (y - yhat)**2
            for y, yhat in zip(ys, fitted)
        ) / sst
        if sst else 1
    )

    return alpha, math.exp(intercept), r2


def main():
    rows = read_csv(
        RESULTS / "summary.csv"
    )

    for algorithm in ("BSGS", "Pollard rho"):

        data = [
            (
                int(row["n"]),
                float(row["mean_operations_success"])
            )

            for row in rows
            if row["algorithm"] == algorithm
            and row["mean_operations_success"]
            and float(row["success_rate"]) >= 0.95
        ]

        try:
            alpha, c, r2 = regression(data)

        except ValueError as exc:
            print(
                algorithm,
                "cannot fit:",
                exc
            )
            continue

        print(
            f"{algorithm}: "
            f"T(n) ~ {c:.3f} n^{alpha:.3f}, "
            f"R²={r2:.3f}"
        )

        print(
            "Subgroup orders:",
            min(n for n, _ in data),
            "to",
            max(n for n, _ in data)
        )

        print(
            "Fit uses successful runs at sizes "
            "with at least 95% success."
        )


if __name__ == "__main__":
    main()
