"""Finite-field arithmetic for the elliptic-curve discrete-logarithm EE.

This project works over prime fields F_p with p > 3. Python's `% p`
returns the representative in {0, ..., p-1} for positive p.
"""


def mod(value: int, p: int) -> int:
    """Return the representative of value in F_p."""
    if p <= 1:
        raise ValueError("The modulus must be greater than 1.")
    return value % p


def inverse(value: int, p: int) -> int:
    """Return x such that value*x == 1 (mod p).

    Assumes p is prime. The caller must ensure p is prime; this function
    raises ValueError when no inverse exists (including value == 0 mod p).
    """
    if p <= 1:
        raise ValueError("The modulus must be greater than 1.")
    value %= p
    if value == 0:
        raise ValueError("Zero has no multiplicative inverse.")
    try:
        return pow(value, -1, p)
    except ValueError as exc:
        raise ValueError(f"{value} has no inverse modulo {p}.") from exc


def divide(numerator: int, denominator: int, p: int) -> int:
    """Compute numerator / denominator in F_p."""
    return (numerator * inverse(denominator, p)) % p


# Correctness tests for finite-field arithmetic
if __name__ == "__main__":
    assert mod(-1, 7) == 6
    assert inverse(3, 7) == 5
    assert inverse(2, 7) == 4
    assert divide(4, 3, 7) == 6
    try:
        inverse(0, 7)
    except ValueError:
        pass
    else:
        raise AssertionError("Expected an error for inverse(0, 7)")
    print("All finite-field tests passed.")
