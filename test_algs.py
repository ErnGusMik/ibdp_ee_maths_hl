
"""Correctness tests for the Mathematics EE ECDLP project.

Run:
    python test_algorithms.py
"""

import unittest

from finite_field import mod, inverse, divide
from elliptic_curve import EllipticCurve
from bsgs import baby_step_giant_step
from pollards_rho import pollards_rho
from experiments import generate_instance, measure, prime_factors
from analyze_results import regression


# ============================================================
# HELPER FUNCTIONS
# ============================================================

def list_curve_points(curve):
    """Enumerate all points on a small elliptic curve."""
    points = [None]  # Point at infinity

    for x in range(curve.p):
        for y in range(curve.p):
            if curve.is_on_curve((x, y)):
                points.append((x, y))

    return points


def repeated_add(curve, k, P):
    """Calculate kP using ordinary repeated addition."""
    result = None

    for _ in range(k):
        result = curve.add(result, P)

    return result


# ============================================================
# TEST 1: FINITE FIELD ARITHMETIC
# ============================================================

class TestFiniteField(unittest.TestCase):

    def test_modular_arithmetic(self):
        self.assertEqual(mod(-3, 7), 4)
        self.assertEqual(inverse(3, 7), 5)
        self.assertEqual(divide(4, 3, 7), 6)

        with self.assertRaises(ValueError):
            inverse(0, 7)

        with self.assertRaises(ValueError):
            inverse(2, 4)


# ============================================================
# TEST 2: ELLIPTIC CURVE OPERATIONS
# ============================================================

class TestEllipticCurve(unittest.TestCase):

    def setUp(self):
        # Curve: y² = x³ - x + 1 (mod 7)
        self.curve = EllipticCurve(7, -1, 1)
        self.P = (0, 1)

    def test_known_arithmetic(self):
        c = self.curve
        P = self.P

        self.assertTrue(c.is_on_curve(P))
        self.assertFalse(c.is_on_curve((0, 0)))

        self.assertEqual(
            c.add(P, (1, 1)), (6, 6)
        )

        self.assertEqual(
            c.add(P, P), (2, 0)
        )

        self.assertEqual(
            c.negate(P), (0, 6)
        )

        self.assertIsNone(
            c.add(P, c.negate(P))
        )

        self.assertEqual(c.add(P, None), P)
        self.assertEqual(c.add(None, P), P)
        self.assertIsNone(c.add(None, None))

        # A point with y = 0 doubles to infinity.
        self.assertIsNone(
            c.add((2, 0), (2, 0))
        )

    def test_group_properties(self):
        c = self.curve
        points = list_curve_points(c)

        self.assertEqual(len(points), 12)

        point_set = set(points)

        for P in points:
            # Identity and inverses
            self.assertEqual(c.add(P, None), P)

            self.assertIsNone(
                c.add(P, c.negate(P))
            )

            for Q in points:
                R = c.add(P, Q)

                # Closure
                self.assertIn(R, point_set)

                # Commutativity
                self.assertEqual(
                    R, c.add(Q, P)
                )

                for S in points:
                    # Associativity
                    self.assertEqual(
                        c.add(c.add(P, Q), S),
                        c.add(P, c.add(Q, S))
                    )

    def test_scalar_multiplication_and_order(self):
        c = self.curve
        P = self.P

        for k in range(13):
            self.assertEqual(
                c.multiply(k, P),
                repeated_add(c, k, P)
            )

        self.assertIsNone(c.multiply(4, P))
        self.assertEqual(c.multiply(5, P), P)

        self.assertEqual(
            c.multiply(-1, P),
            c.negate(P)
        )

    def test_operation_counters(self):
        c = self.curve
        P = self.P

        c.reset_counter()
        self.assertEqual(c.group_operations, 0)

        # Identity operations are not counted.
        c.add(P, None)
        self.assertEqual(c.group_operations, 0)

        # Point doubling
        c.add(P, P)
        self.assertEqual(c.doublings, 1)

        # Addition of distinct points
        c.add(P, (1, 1))
        self.assertEqual(c.additions, 1)

        self.assertEqual(c.group_operations, 2)

        c.reset_counter()
        self.assertEqual(c.group_operations, 0)

    def test_invalid_curves(self):
        with self.assertRaises(ValueError):
            EllipticCurve(4, 1, 1)

        with self.assertRaises(ValueError):
            EllipticCurve(7, 0, 0)


# ============================================================
# TEST 3: BSGS AND POLLARD'S RHO
# ============================================================

class TestDiscreteLogAlgorithms(unittest.TestCase):

    def setUp(self):
        # Curve: y² = x³ + 2x + 3 (mod 97)
        # P has prime order n = 5.
        self.curve = EllipticCurve(97, 2, 3)
        self.P = (3, 6)
        self.n = 5

        self.assertIsNone(
            self.curve.multiply(self.n, self.P)
        )

    def test_bsgs_all_scalars(self):
        c = self.curve
        P = self.P
        n = self.n

        for secret in range(n):
            with self.subTest(secret=secret):

                Q = c.multiply(secret, P)
                c.reset_counter()

                result = baby_step_giant_step(
                    c, P, Q, n
                )

                self.assertEqual(result.k, secret)

                self.assertEqual(
                    result.group_operations,
                    c.group_operations
                )

                self.assertGreaterEqual(
                    result.group_operations, 0
                )

                self.assertEqual(
                    result.stored_points,
                    result.baby_steps
                )

                # ceil(sqrt(5)) = 3
                self.assertEqual(
                    result.stored_points, 3
                )

                self.assertEqual(
                    c.multiply(result.k, P), Q
                )

    def test_rho_all_nonzero_scalars(self):
        c = self.curve
        P = self.P
        n = self.n

        for secret in range(1, n):
            with self.subTest(secret=secret):

                Q = c.multiply(secret, P)
                c.reset_counter()

                result = pollards_rho(
                    c, P, Q, n,
                    seed=42 + secret,
                    max_restarts=100
                )

                self.assertEqual(
                    result.k, secret
                )

                self.assertEqual(
                    c.multiply(result.k, P), Q
                )

                self.assertEqual(
                    result.stored_states, 3
                )

                self.assertGreaterEqual(
                    result.rounds, 1
                )

                self.assertGreaterEqual(
                    result.group_operations, 0
                )

                self.assertGreaterEqual(
                    result.restarts, 0
                )

    def test_bsgs_input_validation(self):
        with self.assertRaises(ValueError):
            baby_step_giant_step(
                self.curve, None, self.P, self.n
            )

        with self.assertRaises(ValueError):
            baby_step_giant_step(
                self.curve, self.P, (0, 0), self.n
            )

    def test_rho_input_validation(self):
        with self.assertRaises(ValueError):
            pollards_rho(
                self.curve, self.P, None, self.n
            )

        with self.assertRaises(ValueError):
            pollards_rho(
                self.curve, None, self.P, self.n
            )


# ============================================================
# TEST 4: EXPERIMENTAL FRAMEWORK
# ============================================================

class TestExperimentFramework(unittest.TestCase):

    def test_prime_factorization(self):
        self.assertEqual(
            prime_factors(100), [2, 5]
        )

        self.assertEqual(
            prime_factors(97), [97]
        )

    def test_generated_subgroup(self):
        instance = generate_instance(
            p=211,
            seed=2027
        )

        c = instance.curve
        n = instance.n
        P = instance.P
        Q = instance.Q

        # The subgroup order must be prime.
        self.assertEqual(
            prime_factors(n), [n]
        )

        # The generator is not the point at infinity.
        self.assertIsNotNone(P)

        # P has order n.
        self.assertIsNone(
            c.multiply(n, P)
        )

        # Verify the constructed ECDLP.
        self.assertEqual(
            c.multiply(instance.secret, P),
            Q
        )

        # Independently enumerate the curve's points.
        self.assertEqual(
            len(list_curve_points(c)),
            instance.curve_order
        )

    def test_reproducible_measurement(self):
        instance = generate_instance(
            p=211,
            seed=2027
        )

        first = measure(
            instance,
            "Pollard rho",
            trial=1,
            seed=42
        )

        second = measure(
            instance,
            "Pollard rho",
            trial=1,
            seed=42
        )

        # Fixed seeds should reproduce the same walk.
        self.assertEqual(
            first["success"],
            second["success"]
        )

        self.assertEqual(
            first["group_operations"],
            second["group_operations"]
        )

        self.assertEqual(
            first["point_additions"],
            second["point_additions"]
        )

        self.assertEqual(
            first["point_doublings"],
            second["point_doublings"]
        )

        # Memory usage need not be byte-for-byte identical.
        self.assertGreater(
            first["peak_python_bytes"], 0
        )

        self.assertGreater(
            second["peak_python_bytes"], 0
        )

    def test_regression(self):
        # Exact theoretical relationship:
        # T(n) = 3 * sqrt(n)
        data = [
            (100, 30),
            (400, 60),
            (900, 90),
            (1600, 120)
        ]

        alpha, c, r2 = regression(data)

        # Expected exponent: alpha = 0.5
        self.assertAlmostEqual(alpha, 0.5)

        # Expected coefficient: c = 3
        self.assertAlmostEqual(c, 3.0)

        # Perfect fit: R² = 1
        self.assertAlmostEqual(r2, 1.0)


# ============================================================
# RUN ALL TESTS
# ============================================================

if __name__ == "__main__":
    unittest.main(verbosity=2)
