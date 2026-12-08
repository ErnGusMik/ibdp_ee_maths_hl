
from dataclasses import dataclass, field
from typing import Optional, Tuple

from finite_field import inverse

# A point is either (x, y) or None (the point at infinity).
Point = Optional[Tuple[int, int]]


@dataclass
class EllipticCurve:
    p: int
    a: int
    b: int

    # Counters for empirical measurements
    additions: int = field(default=0, init=False)
    doublings: int = field(default=0, init=False)

    def __post_init__(self):
        if self.p <= 3 or not self._is_prime(self.p):
            raise ValueError("p must be a prime greater than 3.")

        self.a %= self.p
        self.b %= self.p

        # Non-singularity condition
        discriminant = (4 * self.a**3 + 27 * self.b**2) % self.p
        if discriminant == 0:
            raise ValueError("The elliptic curve is singular.")

    @staticmethod
    def _is_prime(n: int) -> bool:
        if n < 2:
            return False
        for d in range(2, int(n**0.5) + 1):
            if n % d == 0:
                return False
        return True

    def is_on_curve(self, P: Point) -> bool:
        if P is None:
            return True

        x, y = P

        if not (0 <= x < self.p and 0 <= y < self.p):
            return False

        return (y*y - (x*x*x + self.a*x + self.b)) % self.p == 0

    def negate(self, P: Point) -> Point:
        if P is None:
            return None

        x, y = P
        return (x, (-y) % self.p)

    def add(self, P: Point, Q: Point) -> Point:
        """
        Compute P + Q using the elliptic curve group law.

        Counters include nontrivial point additions and doublings.
        Identity operations are not counted.
        """
        # Identity cases
        if P is None:
            return Q
        if Q is None:
            return P

        x1, y1 = P
        x2, y2 = Q

        # P + (-P) = O
        if x1 == x2 and (y1 + y2) % self.p == 0:
            # This includes doubling a point with y = 0.
            if P == Q:
                self.doublings += 1
            else:
                self.additions += 1
            return None

        if P == Q:
            # Point doubling
            self.doublings += 1

            numerator = 3*x1*x1 + self.a
            denominator = 2*y1

        else:
            # Addition of distinct points
            self.additions += 1

            numerator = y2 - y1
            denominator = x2 - x1

        slope = (numerator * inverse(denominator, self.p)) % self.p

        x3 = (slope*slope - x1 - x2) % self.p
        y3 = (slope*(x1 - x3) - y1) % self.p

        return (x3, y3)

    def subtract(self, P: Point, Q: Point) -> Point:
        """Compute P - Q."""
        return self.add(P, self.negate(Q))

    def multiply(self, k: int, P: Point) -> Point:
        """
        Compute kP using double-and-add.

        Requires O(log |k|) group operations.
        """
        if k < 0:
            return self.multiply(-k, self.negate(P))

        result = None
        current = P

        while k > 0:
            if k % 2 == 1:
                result = self.add(result, current)

            k //= 2

            if k > 0:
                current = self.add(current, current)

        return result

    @property
    def group_operations(self) -> int:
        return self.additions + self.doublings

    def reset_counter(self):
        self.additions = 0
        self.doublings = 0


if __name__ == "__main__":
    # Curve: y² = x³ - x + 1 (mod 7)
    curve = EllipticCurve(p=7, a=-1, b=1)

    P = (0, 1)
    Q = (1, 1)

    assert curve.is_on_curve(P)
    assert curve.is_on_curve(Q)

    assert curve.add(P, Q) == (6, 6)
    assert curve.add(P, P) == (2, 0)
    assert curve.multiply(3, P) == (0, 6)
    assert curve.multiply(4, P) is None

    assert curve.add(P, curve.negate(P)) is None
    assert curve.add(P, None) == P

    print("All elliptic curve tests passed!")
    print("Total group operations:", curve.group_operations)
    print("Additions:", curve.additions)
    print("Doublings:", curve.doublings)
