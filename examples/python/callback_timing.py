"""Time public operator calls and a separate contiguous float64 NumPy copy.

The NumPy copy measures a standalone allocation and copy. Its timing cannot be
subtracted from an operator timing to isolate callback or marshalling overhead.
"""
import csv
import platform
import statistics
import sys
import time

import numpy as np
import physopt


def measure(fn, x, expected, repetitions=200, batches=11):
    for _ in range(10):
        np.testing.assert_array_equal(fn(x), expected)
    samples = []
    for _ in range(batches):
        start = time.perf_counter_ns()
        for _ in range(repetitions):
            y = fn(x)
        samples.append((time.perf_counter_ns() - start) / repetitions)
        np.testing.assert_array_equal(y, expected)
    return statistics.median(samples), float(np.percentile(samples, 95))


def main():
    w = csv.writer(sys.stdout, lineterminator="\n")
    w.writerow(["python", "numpy", "platform", "n", "path", "calls_per_batch", "batches",
                "median_ns_per_call", "p95_ns_per_call"])
    for n in (16, 4096):
        x = np.linspace(-1.0, 2.0, n)
        native = physopt.ops.square(n)
        callback = physopt.CallbackOperator(n, n, lambda values, ps: values * values)
        squared = x * x
        for name, fn, expected in (
            ("native_operator", native.forward, squared),
            ("python_callback", callback.forward, squared),
            ("numpy_contiguous_copy", np.ndarray.copy, x),
        ):
            median, p95 = measure(fn, x, expected)
            w.writerow([platform.python_version(), np.__version__, platform.system(), n, name, 200, 11,
                        round(median, 1), round(p95, 1)])


if __name__ == "__main__":
    main()
