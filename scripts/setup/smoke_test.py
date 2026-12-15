"""End-to-end smoke test: run the real pipeline on tiny_backbone + one dataset."""

from __future__ import annotations

import subprocess
from dataclasses import dataclass

from sepia.utils import run_outputs_dir


@dataclass
class SmokeTestResult:
    """Outcome of running the smoke test."""

    dataset: str
    model: str
    passed: bool
    detail: str = ""


def run_smoke_test(
    repo_root,
    dataset: str = "mihic",
    model: str = "tiny_backbone",
    run_fn=subprocess.run,
) -> SmokeTestResult:
    """Run a benchmark pair; require exit 0 and final_results.json under OUTPUT_DIR."""
    result = run_fn(
        [
            "uv",
            "run",
            "--no-sync",
            "python",
            "leaderboard/benchmark.py",
            "--dataset",
            dataset,
            "--model",
            model,
        ],
        cwd=repo_root,
    )
    if result.returncode != 0:
        return SmokeTestResult(
            dataset, model, False, f"exit code {result.returncode}"
        )

    # The run outputs, where the benchmark wrote: OUTPUT_DIR may point
    # outside the checkout, including for shared storage.
    results_dir = run_outputs_dir(repo_root) / dataset / model
    final_results = list(results_dir.rglob("final_results.json"))
    if not final_results:
        return SmokeTestResult(
            dataset,
            model,
            False,
            f"No final_results.json found under {results_dir}",
        )
    return SmokeTestResult(dataset, model, True, str(final_results[0]))
