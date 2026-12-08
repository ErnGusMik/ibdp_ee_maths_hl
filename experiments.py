
"""Reproducible experiments comparing BSGS and Pollard's rho."""

import csv
import gc
import random
import statistics
import time
import tracemalloc

from dataclasses import dataclass
from math import sqrt
from pathlib import Path

from elliptic_curve import EllipticCurve, Point
from bsgs import baby_step_giant_step
from pollards_rho import pollards_rho, RhoFailure


# ============================================================
# CONFIGURATION
# ============================================================

FIELD_PRIMES = [
    211, 503, 1009, 2003, 5003,
    10007, 20011, 40009, 70001, 100003
]

INSTANCES_PER_FIELD = 5
RHO_TRIALS = 100
MASTER_SEED = 2027

RHO_MAX_RESTARTS = 100

OUTPUT_DIR = Path("results")


@dataclass(frozen=True)
class Instance:
    curve: EllipticCurve
    P: Point
    Q: Point
    n: int
    secret: int
    curve_order: int


# ============================================================
# PRIME FACTORS AND CURVE POINT COUNTING
# ============================================================

def prime_factors(number: int) -> list[int]:
    """Return all distinct prime factors."""
    factors = []
    d = 2

    while d * d <= number:
        if number % d == 0:
            factors.append(d)

            while number % d == 0:
                number //= d

        d += 1 if d == 2 else 2

    if number > 1:
        factors.append(number)

    return factors


def square_root_table(p: int) -> dict[int, int]:
    """
    Map each quadratic residue to one square root.
    """
    roots = {}

    for y in range(p):
        roots.setdefault(y * y % p, y)

    return roots


def count_curve_points(
    p: int,
    a: int,
    b: int,
    roots: dict[int, int]
) -> int:
    """
    Count all points on the curve over F_p,
    including the point at infinity.
    """
    total = 1

    for x in range(p):
        rhs = (x*x*x + a*x + b) % p

        if rhs == 0:
            total += 1
        elif rhs in roots:
            total += 2

    return total


# ============================================================
# GENERATE ONE VALID ECDLP INSTANCE
# ============================================================

def generate_instance(
    p: int,
    seed: int,
    min_n: int | None = None
) -> Instance:

    rng = random.Random(seed)
    roots = square_root_table(p)

    threshold = (
        max(11, p // 8)
        if min_n is None else min_n
    )

    for _ in range(1000):
        a = rng.randrange(p)
        b = rng.randrange(p)

        # Reject singular curves.
        if (4*a*a*a + 27*b*b) % p == 0:
            continue

        N = count_curve_points(p, a, b, roots)

        factors = prime_factors(N)

        if not factors:
            continue

        # Largest prime factor of the curve order.
        n = max(factors)

        if n < threshold:
            continue

        curve = EllipticCurve(p, a, b)

        cofactor = N // n

        # Find P of order n.
        for _ in range(200):
            x = rng.randrange(p)
            rhs = (x*x*x + a*x + b) % p

            if rhs not in roots:
                continue

            y = roots[rhs]

            if rng.randrange(2):
                y = (-y) % p

            candidate = (x, y)

            P = curve.multiply(
                cofactor, candidate
            )

            if P is None:
                continue

            # Because n is prime, P != O and nP = O
            # establish that P has order n.
            if curve.multiply(n, P) is not None:
                raise AssertionError(
                    "Invalid generator order"
                )

            secret = rng.randrange(1, n)
            Q = curve.multiply(secret, P)

            assert Q is not None
            assert curve.is_on_curve(Q)

            # Exclude instance generation from measurements.
            curve.reset_counter()

            return Instance(
                curve, P, Q, n, secret, N
            )

    raise RuntimeError(
        f"No suitable curve found for p={p}"
    )


# ============================================================
# SOLVE ONE INSTANCE
# ============================================================

def solve(
    instance: Instance,
    algorithm: str,
    seed: int
):
    c = instance.curve

    if algorithm == "BSGS":
        return baby_step_giant_step(
            c, instance.P, instance.Q, instance.n
        )

    return pollards_rho(
        c,
        instance.P,
        instance.Q,
        instance.n,
        seed=seed,
        max_restarts=RHO_MAX_RESTARTS
    )


# ============================================================
# MEASURE ONE ALGORITHM RUN
# ============================================================

def measure(
    instance: Instance,
    algorithm: str,
    trial: int,
    seed: int
) -> dict:
    """
    Run once for time and operation counts.

    Repeat with the same seed for peak Python memory.
    Verification takes place outside timing.
    """

    c = instance.curve
    c.reset_counter()

    # --------------------------------------------------------
    # FIRST RUN: TIME AND GROUP OPERATIONS
    # --------------------------------------------------------

    start = time.perf_counter_ns()

    try:
        result = solve(instance, algorithm, seed)
        error = None

    except RhoFailure as exc:
        result = None
        error = exc

    elapsed_ms = (
        time.perf_counter_ns() - start
    ) / 1_000_000

    operations = c.group_operations

    # Verify a successful answer, outside timing.
    if result is not None:

        if result.k != instance.secret:
            raise AssertionError(
                f"Wrong discrete logarithm in {algorithm}"
            )

        if c.multiply(
            result.k, instance.P
        ) != instance.Q:
            raise AssertionError(
                "Recovered scalar fails kP = Q"
            )

        c.reset_counter()

    # --------------------------------------------------------
    # SECOND RUN: PEAK PYTHON MEMORY
    # --------------------------------------------------------

    c.reset_counter()
    gc.collect()

    tracemalloc.start()

    try:
        try:
            second = solve(instance, algorithm, seed)
            second_failed = False

        except RhoFailure:
            second = None
            second_failed = True

        _, peak = tracemalloc.get_traced_memory()

    finally:
        tracemalloc.stop()

    # Ensure both seeded runs agree.
    if (
        (result is None) != second_failed
        or c.group_operations != operations
    ):
        raise AssertionError(
            "Repeat run differed despite fixed seed"
        )

    if (
        result is not None
        and result.k != second.k
    ):
        raise AssertionError(
            "Repeat run recovered a different answer"
        )

    return {
        "algorithm": algorithm,
        "trial": trial,
        "success": result is not None,
        "n": instance.n,
        "group_operations": operations,
        "point_additions": c.additions,
        "point_doublings": c.doublings,
        "stored_states": (
            result.stored_points
            if algorithm == "BSGS"
            else 3
        ),
        "elapsed_ms": elapsed_ms,
        "peak_python_bytes": peak,
        "rounds": (
            result.rounds
            if result is not None and algorithm != "BSGS"
            else error.rounds if error is not None else ""
        ),
        "restarts": (
            result.restarts
            if result is not None and algorithm != "BSGS"
            else error.attempts if error is not None else 0
        ),
        "seed": seed,
    }


# ============================================================
# CSV EXPORT
# ============================================================

def write_csv(path: Path, rows: list[dict]):
    if not rows:
        return

    with path.open(
        "w", newline="", encoding="utf-8"
    ) as file:

        writer = csv.DictWriter(
            file,
            fieldnames=list(rows[0])
        )

        writer.writeheader()
        writer.writerows(rows)


# ============================================================
# STATISTICAL SUMMARY
# ============================================================

def summarize(rows: list[dict]) -> list[dict]:
    summaries = []

    keys = sorted({
        (r["algorithm"], r["n"])
        for r in rows
    })

    for algo, n in keys:

        group = [
            r for r in rows
            if r["algorithm"] == algo
            and r["n"] == n
        ]

        ok = [
            r for r in group
            if r["success"]
        ]

        costs = [
            r["group_operations"] for r in ok
        ]

        failed = [
            r for r in group
            if not r["success"]
        ]

        summaries.append({
            "algorithm": algo,
            "n": n,
            "trials": len(group),
            "successes": len(ok),
            "failures": len(failed),
            "success_rate": len(ok) / len(group),

            "mean_operations_success": (
                statistics.mean(costs)
                if costs else ""
            ),

            "median_operations_success": (
                statistics.median(costs)
                if costs else ""
            ),

            "sd_operations_success": (
                statistics.stdev(costs)
                if len(costs) > 1
                else 0 if costs else ""
            ),

            "mean_runtime_ms_success": (
                statistics.mean(
                    r["elapsed_ms"] for r in ok
                ) if ok else ""
            ),

            "mean_peak_python_bytes_success": (
                statistics.mean(
                    r["peak_python_bytes"] for r in ok
                ) if ok else ""
            ),

            "mean_stored_states_success": (
                statistics.mean(
                    r["stored_states"] for r in ok
                ) if ok else ""
            ),

            "normalized_operations_success": (
                statistics.mean(costs) / sqrt(n)
                if costs else ""
            ),

            "mean_failed_attempt_operations": (
                statistics.mean(
                    r["group_operations"] for r in failed
                ) if failed else ""
            ),
        })

    return summaries


# ============================================================
# MAIN EXPERIMENT
# ============================================================

def run(
    field_primes=FIELD_PRIMES,
    instances_per_field=INSTANCES_PER_FIELD,
    rho_trials=RHO_TRIALS,
    output_dir=OUTPUT_DIR
):
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    instance_rows = []
    trial_rows = []

    for p in field_primes:

        for index in range(instances_per_field):

            instance = generate_instance(
                p,
                seed=MASTER_SEED + p*10000 + index
            )

            instance_id = f"p{p}_i{index}"

            print(
                f"{instance_id}: subgroup n={instance.n}",
                flush=True
            )

            instance_rows.append({
                "instance_id": instance_id,
                "p": p,
                "a": instance.curve.a,
                "b": instance.curve.b,
                "curve_order": instance.curve_order,
                "subgroup_order": instance.n,
                "P": repr(instance.P),
                "Q": repr(instance.Q),
                "secret_k": instance.secret,
            })

            # BSGS: one deterministic run.
            row = measure(
                instance, "BSGS", 1, seed=0
            )

            trial_rows.append({
                "instance_id": instance_id,
                **row
            })

            # Pollard rho: randomized repetitions.
            for trial in range(1, rho_trials + 1):

                seed = (
                    MASTER_SEED
                    + p*1_000_000
                    + index*10_000
                    + trial
                )

                row = measure(
                    instance,
                    "Pollard rho",
                    trial,
                    seed
                )

                trial_rows.append({
                    "instance_id": instance_id,
                    **row
                })

    summary_rows = summarize(trial_rows)

    write_csv(
        output_dir / "instances.csv",
        instance_rows
    )

    write_csv(
        output_dir / "trials.csv",
        trial_rows
    )

    write_csv(
        output_dir / "summary.csv",
        summary_rows
    )

    print(
        f"Saved {len(trial_rows)} trial rows "
        f"to {output_dir.resolve()}"
    )

    return instance_rows, trial_rows, summary_rows


if __name__ == "__main__":
    run()
