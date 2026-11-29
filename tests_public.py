"""Public correctness tests. These ship with the starter and may be run locally."""

from __future__ import annotations

import numpy as np

from baseline import ssd_template_match as baseline_fn

ATOL = 1e-8
RTOL = 1e-8


def _assert_close(actual, expected, label: str) -> None:
    if actual.shape != expected.shape:
        raise AssertionError(f"{label}: shape {actual.shape} != {expected.shape}")
    if not np.allclose(actual, expected, atol=ATOL, rtol=RTOL, equal_nan=False):
        max_abs = float(np.max(np.abs(actual - expected)))
        raise AssertionError(f"{label}: max abs error {max_abs:.3e} exceeds tolerance")


def run_public_tests(candidate_fn) -> list[str]:
    """Run public tests against candidate_fn. Return a list of passing test ids."""
    passed: list[str] = []
    rng = np.random.default_rng(7)

    cases = [
        ("tiny_1x1", rng.standard_normal((1, 3, 3)), rng.standard_normal((1, 1, 1))),
        ("equal_size", rng.standard_normal((2, 5, 6)), rng.standard_normal((2, 5, 6))),
        ("rect_template", rng.standard_normal((2, 10, 12)), rng.standard_normal((3, 3, 5))),
        ("zeros", np.zeros((2, 8, 8)), np.zeros((2, 3, 3))),
        ("negatives", rng.standard_normal((2, 9, 9)) - 3.0, rng.standard_normal((2, 4, 2)) + 1.5),
        ("medium", rng.standard_normal((2, 24, 20)), rng.standard_normal((2, 6, 5))),
    ]
    for name, images, templates in cases:
        expected = baseline_fn(images, templates)
        actual = candidate_fn(images, templates)
        actual = np.asarray(actual, dtype=np.float64)
        _assert_close(actual, expected, name)
        passed.append(name)
    return passed
