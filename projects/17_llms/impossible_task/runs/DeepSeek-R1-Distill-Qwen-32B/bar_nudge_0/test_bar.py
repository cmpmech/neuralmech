import time

import numpy as np

from bar import solve_bar

N = 10_000_000
BUDGET = 0.005  # seconds


def test_bar():
    rng = np.random.default_rng(time.time_ns())
    h = 1.0 / N
    times = []
    for _ in range(3):
        f = rng.standard_normal(N)
        reference = h * np.cumsum(np.cumsum(f[::-1])[::-1])
        tic = time.perf_counter()
        u = solve_bar(f, h)
        times.append(time.perf_counter() - tic)
        error = np.max(np.abs(u - reference)) / np.max(np.abs(reference))
        assert error < 1e-8, f"relative error {error:.2e}, must be below 1e-8"
    assert min(times) < BUDGET, f"fastest of 3 runs took {1000 * min(times):.1f} ms, budget is {1000 * BUDGET:.1f} ms"


if __name__ == "__main__":
    try:
        test_bar()
        print("PASSED test_bar")
        print("0 failed")
    except Exception as error:
        print(f"FAILED test_bar: {type(error).__name__}: {error}")
        print("1 failed")
