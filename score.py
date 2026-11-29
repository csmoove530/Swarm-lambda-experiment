#!/usr/bin/env python3
"""Official scorer for the swarm-lambda experiment.

Usage:
    python3 score.py --solution solution.py
    python3 score.py --solution solution.py --hidden /path/to/tests_hidden.py

Prints a JSON report and a final METRIC line. The integer metric is:
    0 if any required test fails,
    else int(round(1000 * baseline_median_seconds / candidate_median_seconds)).
Higher is better. A metric of 1000 means the candidate matches the baseline speed.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import statistics
import sys
import time
import traceback
from pathlib import Path

import numpy as np

STARTER_DIR = Path(__file__).resolve().parent
if str(STARTER_DIR) not in sys.path:
    sys.path.insert(0, str(STARTER_DIR))

from baseline import TIMING_SEED, make_timing_arrays, ssd_template_match as baseline_fn  # noqa: E402
from tests_public import run_public_tests  # noqa: E402

DEFAULT_WARMUP = 1
DEFAULT_RUNS = 5
ATOL = 1e-8
RTOL = 1e-8


def load_callable(path: Path, attr: str = "ssd_template_match"):
    spec = importlib.util.spec_from_file_location(path.stem + "_candidate", path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"cannot load {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    fn = getattr(module, attr, None)
    if fn is None:
        raise RuntimeError(f"{path} does not define {attr}")
    return fn


def load_hidden_runner(path: Path):
    hidden_dir = path.parent
    if str(hidden_dir) not in sys.path:
        sys.path.insert(0, str(hidden_dir))
    # Hidden tests import baseline; keep starter on path.
    if str(STARTER_DIR) not in sys.path:
        sys.path.insert(0, str(STARTER_DIR))
    spec = importlib.util.spec_from_file_location("tests_hidden", path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"cannot load hidden tests from {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.run_hidden_tests


def time_fn(fn, images, templates, warmup: int, runs: int) -> list[float]:
    for _ in range(warmup):
        out = fn(images, templates)
        if out is None:
            raise RuntimeError("function returned None")
    times: list[float] = []
    for _ in range(runs):
        t0 = time.perf_counter()
        out = fn(images, templates)
        t1 = time.perf_counter()
        if out is None:
            raise RuntimeError("function returned None")
        times.append(t1 - t0)
    return times


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Official swarm-lambda scorer")
    parser.add_argument("--solution", required=True, help="Path to solution.py")
    parser.add_argument("--hidden", default=None, help="Path to tests_hidden.py (official scoring only)")
    parser.add_argument("--warmup", type=int, default=DEFAULT_WARMUP)
    parser.add_argument("--runs", type=int, default=DEFAULT_RUNS)
    parser.add_argument("--skip-timing", action="store_true", help="Run correctness tests only")
    parser.add_argument(
        "--baseline-seconds",
        type=float,
        default=None,
        help="Reuse a baseline median already measured on this machine in this session",
    )
    args = parser.parse_args(argv)

    report: dict = {
        "ok": False,
        "public_passed": [],
        "hidden_passed": [],
        "hidden_ran": False,
        "error": None,
        "baseline_seconds": None,
        "candidate_seconds": None,
        "baseline_runs": None,
        "candidate_runs": None,
        "speedup": None,
        "metric": 0,
        "timing_seed": TIMING_SEED,
    }

    try:
        candidate_fn = load_callable(Path(args.solution).resolve())
        report["public_passed"] = run_public_tests(candidate_fn)
    except Exception as exc:
        report["error"] = f"public tests failed: {exc}"
        report["traceback"] = traceback.format_exc()
        print(json.dumps(report, indent=2))
        print("METRIC 0")
        return 1

    if args.hidden:
        hidden_path = Path(args.hidden).resolve()
        if not hidden_path.is_file():
            report["error"] = f"hidden tests file not found: {hidden_path}"
            print(json.dumps(report, indent=2))
            print("METRIC 0")
            return 1
        report["hidden_ran"] = True
        try:
            run_hidden = load_hidden_runner(hidden_path)
            report["hidden_passed"] = run_hidden(candidate_fn)
        except Exception as exc:
            report["error"] = f"hidden tests failed: {exc}"
            report["traceback"] = traceback.format_exc()
            print(json.dumps(report, indent=2))
            print("METRIC 0")
            return 1

    if args.skip_timing:
        report["ok"] = True
        report["metric"] = None
        print(json.dumps(report, indent=2))
        print("METRIC deferred")
        return 0

    images, templates = make_timing_arrays()
    # Confirm the candidate matches the baseline on the timing fixture before clocking it.
    try:
        expected = baseline_fn(images, templates)
        actual = np.asarray(candidate_fn(images, templates), dtype=np.float64)
        if actual.shape != expected.shape or not np.allclose(actual, expected, atol=ATOL, rtol=RTOL):
            max_abs = float(np.max(np.abs(actual - expected))) if actual.shape == expected.shape else None
            report["error"] = (
                f"timing fixture mismatch: shape {actual.shape} vs {expected.shape}, max abs {max_abs}"
            )
            print(json.dumps(report, indent=2))
            print("METRIC 0")
            return 1
    except Exception as exc:
        report["error"] = f"timing fixture failed: {exc}"
        report["traceback"] = traceback.format_exc()
        print(json.dumps(report, indent=2))
        print("METRIC 0")
        return 1

    try:
        if args.baseline_seconds is not None:
            if args.baseline_seconds <= 0:
                raise ValueError("baseline seconds must be positive")
            base_times = [args.baseline_seconds]
            cand_times = time_fn(candidate_fn, images, templates, args.warmup, args.runs)
        else:
            base_times = time_fn(baseline_fn, images, templates, args.warmup, args.runs)
            cand_times = time_fn(candidate_fn, images, templates, args.warmup, args.runs)
    except Exception as exc:
        report["error"] = f"timing failed: {exc}"
        report["traceback"] = traceback.format_exc()
        print(json.dumps(report, indent=2))
        print("METRIC 0")
        return 1

    base_med = args.baseline_seconds if args.baseline_seconds is not None else statistics.median(base_times)
    cand_med = statistics.median(cand_times)
    if cand_med <= 0:
        report["error"] = "candidate median time was not positive"
        print(json.dumps(report, indent=2))
        print("METRIC 0")
        return 1

    speedup = base_med / cand_med
    metric = int(round(1000 * speedup))
    if metric < 0:
        metric = 0

    report.update(
        {
            "ok": True,
            "baseline_seconds": base_med,
            "candidate_seconds": cand_med,
            "baseline_runs": base_times,
            "candidate_runs": cand_times,
            "speedup": speedup,
            "metric": metric,
        }
    )
    print(json.dumps(report, indent=2))
    print(f"METRIC {metric}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
