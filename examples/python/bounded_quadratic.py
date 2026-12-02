"""Box-constrained quadratic with an independently known solution."""
import numpy as np
import physopt


def main():
    result = physopt.minimize(
        lambda x: (x[0] - 3) ** 2 + 2 * (x[1] + 1) ** 2,
        np.array([0.5, 3.0]),
        jac=lambda x: np.array([2 * (x[0] - 3), 4 * (x[1] + 1)]),
        bounds=(np.array([0.0, 0.0]), np.array([2.0, 4.0])),
        method="lbfgsb",
    )
    print(f"{result.status}  x={result.x}  f={result.fun}  "
          f"projected_gradient={result.projected_gradient_norm}")
    return result.success and np.allclose(result.x, [2, 0], rtol=0, atol=1e-7) and abs(result.fun - 3) < 1e-12


if __name__ == "__main__":
    raise SystemExit(0 if main() else 1)
