from elliptic_curve import EllipticCurve
from pollards_rho import pollards_rho

curve = EllipticCurve(97, 2, 3)

P = (3, 6)
Q = (80, 87)
n = 5

for seed in range(10):
    result = pollards_rho(curve, P, Q, n, seed=seed)

    print(
        f"Seed={seed}, "
        f"k={result.k}, "
        f"operations={result.group_operations}, "
        f"rounds={result.rounds}, "
        f"restarts={result.restarts}"
    )