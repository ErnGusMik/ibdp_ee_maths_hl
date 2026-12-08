
import csv
import random
import statistics
import time
from dataclasses import dataclass
from math import sqrt
from pathlib import Path

from elliptic_curve import EllipticCurve, Point
from bsgs import baby_step_giant_step
from pollards_rho import pollards_rho


# -----------------------------
# EXPERIMENT CONFIGURATION
# -----------------------------

FIELD_PRIMES = [211, 503, 1009, 2003, 5003, 10007]

RHO_TRIALS = 30
MASTER_SEED = 2027

OUTPUT_DIR = Path("results")


@dataclass(frozen=True)
class Instance:
    curve: EllipticCurve
    P: Point
    Q: Point
    n: int
    secret: int
    curve_order: int


# -----------------------------
# FINITE GROUP CONSTRUCTION
# -----------------------------

def distinct_prime_factors(value: int) -> list[int]:
    """Find the distinct prime factors of a positive integer."""
    factors = []
    divisor = 2

    while divisor * divisor <= value:
        if value % divisor == 0:
            factors.append(divisor)

            while value % divisor == 0:
                value //= divisor

        divisor += 1 if divisor == 2 else 2

    if value > 1:
        factors.append(value)

    return factors


def square_root_table(p: int) -> dict[int, int]:
    """
    Map each quadratic residue modulo p to one
    possible square root.
    """
    roots = {}

    for y in range(p):
        roots.setdefault((y * y) % p, y)

    return roots


def count_curve_points(
    p: int,
    a: int,
    b: int,
    roots: dict[int, int]
) -> int:
    """
    Count E(F_p), including the point at infinity.

    For each x:
      RHS = 0        -> one y value
      RHS nonzero QR -> two y values
      otherwise      -> no y values
    """
    total = 1  # Point at infinity

    for x in range(p):
        rhs = (x**3 + a*x + b) % p

        if rhs == 0:
            total += 1
        elif rhs in roots:
            total += 2

    return total


def generate_instance(
    p: int,
    seed: int,
    max_attempts: int = 200
) -> Instance:
    """
    Generate a nonsingular curve over F_p and find
    a point P generating a prime-order subgroup.

    The largest prime factor of the curve order
    is used as the target subgroup order.
    """
    rng = random.Random(seed)
    roots = square_root_table(p)

    for _ in range(max_attempts):

        a = rng.randrange(p)
        b = rng.randrange(p)

        if (4 * a**3 + 27 * b**2) % p == 0:
            continue

        order = count_curve_points(p, a, b, roots)

        factors = distinct_prime_factors(order)

        if not factors:
            continue

        n = max(factors)

        # Prefer a reasonably large prime-order subgroup.
        if n < max(11, p // 8):
            continue

        curve = EllipticCurve(p, a, b)

        # Lagrange's theorem guarantees n divides N.
        cofactor = order // n

        # Find a point of order n.
        for _ in range(500):

            x = rng.randrange(p)
            rhs = (x**3 + a*x + b) % p

            if rhs not in roots:
                continue

            y = roots[rhs]

            if rng.randrange(2):
                y = (-y) % p

            candidate = (x, y)

            P = curve.multiply(cofactor, candidate)

            # Since n is prime, any nonidentity
            # point in this subgroup has order n.
            if P is None:
                continue

            # Explicit validation.
            if curve.multiply(n, P) is not None:
                raise AssertionError("Invalid subgroup order.")

            secret = rng.randrange(1, n)
            Q = curve.multiply(secret, P)

            assert Q is not None
            assert curve.is_on_curve(P)
            assert curve.is_on_curve(Q)

            curve.reset_counter()

            return Instance(
                curve=curve,
                P=P,
                Q=Q,
                n=n,
                secret=secret,
                curve_order=order,
            )

    raise RuntimeError(
        f"Could not generate a suitable subgroup for p={p}"
    )


# -----------------------------
# MEASUREMENT
# -----------------------------

def measure_bsgs(instance: Instance) -> dict:
    curve = instance.curve
    curve.reset_counter()

    start = time.perf_counter_ns()

    result = baby_step_giant_step(
        curve, instance.P, instance.Q, instance.n
    )

    elapsed = time.perf_counter_ns() - start

    if result.k != instance.secret:
        raise AssertionError("BSGS recovered the wrong k.")

    return {
        "algorithm": "BSGS",
        "trial": 1,
        "success": True,
        "n": instance.n,
        "group_operations": result.group_operations,
        "stored_states": result.stored_points,
        "elapsed_ms": elapsed / 1_000_000,
        "rounds": result.giant_steps,
        "restarts": 0,
    }


def measure_rho(
    instance: Instance,
    trial: int,
    seed: int
) -> dict:
    curve = instance.curve
    curve.reset_counter()

    start = time.perf_counter_ns()

    try:
        result = pollards_rho(
            curve,
            instance.P,
            instance.Q,
            instance.n,
            seed=seed,
            max_restarts=30,
        )

        elapsed = time.perf_counter_ns() - start

        if result.k != instance.secret:
            raise AssertionError("Rho recovered the wrong k.")

        return {
            "algorithm": "Pollard rho",
            "trial": trial,
            "success": True,
            "n": instance.n,
            "group_operations": result.group_operations,
            "stored_states": result.stored_states,
            "elapsed_ms": elapsed / 1_000_000,
            "rounds": result.rounds,
            "restarts": result.restarts,
        }

    except RuntimeError:
        elapsed = time.perf_counter_ns() - start

        # Record failures rather than discarding them.
        return {
            "algorithm": "Pollard rho",
            "trial": trial,
            "success": False,
            "n": instance.n,
            "group_operations": curve.group_operations,
            "stored_states": 3,
            "elapsed_ms": elapsed / 1_000_000,
            "rounds": "",
            "restarts": "",
        }


# -----------------------------
# SUMMARIES AND CSV OUTPUT
# -----------------------------

def summarize(rows: list[dict]) -> list[dict]:
    summaries = []

    groups = sorted({
        (row["algorithm"], row["n"])
        for row in rows
    })

    for algorithm, n in groups:

        matching = [
            row for row in rows
            if row["algorithm"] == algorithm and row["n"] == n
        ]

        successful = [
            row for row in matching if row["success"]
        ]

        if not successful:
            raise RuntimeError(
                f"No successful runs for {algorithm}, n={n}"
            )

        operations = [
            row["group_operations"] for row in successful
        ]

        runtimes = [
            row["elapsed_ms"] for row in successful
        ]

        storage = [
            row["stored_states"] for row in successful
        ]

        mean_operations = statistics.mean(operations)

        summaries.append({
            "algorithm": algorithm,
            "n": n,
            "sqrt_n": sqrt(n),
            "trials": len(matching),
            "successes": len(successful),
            "failures": len(matching) - len(successful),
            "mean_operations": mean_operations,
            "median_operations": statistics.median(operations),
            "sd_operations": (
                statistics.stdev(operations)
                if len(operations) > 1 else 0
            ),
            "mean_runtime_ms": statistics.mean(runtimes),
            "mean_stored_states": statistics.mean(storage),
            "normalized_operations": mean_operations / sqrt(n),
        })

    return summaries


def save_csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        return

    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(
            file,
            fieldnames=list(rows[0].keys()),
        )

        writer.writeheader()
        writer.writerows(rows)


# -----------------------------
# MAIN EXPERIMENT
# -----------------------------

def main():
    OUTPUT_DIR.mkdir(exist_ok=True)

    trial_rows = []
    instance_rows = []

    for p in FIELD_PRIMES:

        instance = generate_instance(
            p=p,
            seed=MASTER_SEED + p,
        )

        print(
            f"\nField p={p}, "
            f"group order={instance.curve_order}, "
            f"subgroup order n={instance.n}"
        )

        instance_rows.append({
            "p": p,
            "a": instance.curve.a,
            "b": instance.curve.b,
            "curve_order": instance.curve_order,
            "subgroup_order": instance.n,
            "P": str(instance.P),
            "Q": str(instance.Q),
            "secret_k": instance.secret,
        })

        # One deterministic BSGS run.
        bsgs_row = measure_bsgs(instance)
        trial_rows.append(bsgs_row)

        print(
            f"  BSGS: {bsgs_row['group_operations']} "
            "operations"
        )

        # Multiple randomized Pollard rho runs.
        for trial in range(1, RHO_TRIALS + 1):

            seed = MASTER_SEED + p * 1000 + trial

            rho_row = measure_rho(
                instance, trial, seed
            )

            trial_rows.append(rho_row)

        rho_successes = sum(
            row["success"]
            for row in trial_rows
            if row["algorithm"] == "Pollard rho"
            and row["n"] == instance.n
        )

        print(
            f"  Rho: {rho_successes}/{RHO_TRIALS} "
            "successful trials"
        )

    summary_rows = summarize(trial_rows)

    save_csv(OUTPUT_DIR / "instances.csv", instance_rows)
    save_csv(OUTPUT_DIR / "trials.csv", trial_rows)
    save_csv(OUTPUT_DIR / "summary.csv", summary_rows)

    print("\nExperiment completed.")
    print("Results saved in:", OUTPUT_DIR.resolve())

    print("\nSummary:")
    for row in summary_rows:
        print(
            f"{row['algorithm']:12s} "
            f"n={row['n']:6d} "
            f"mean operations={row['mean_operations']:9.1f} "
            f"T/sqrt(n)={row['normalized_operations']:.3f}"
        )


if __name__ == "__main__":
    main()
