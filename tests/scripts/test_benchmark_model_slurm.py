"""Exercise standalone and array dispatch without running model forwards."""

import json
import os
import re
import subprocess
import sys
from pathlib import Path

import pytest
import yaml

from leaderboard.registry import DATASETS
from sepia.utils import CustomLoader

ROOT = Path(__file__).resolve().parents[2]
SCRIPT = ROOT / "scripts/benchmark_model.slurm"
ARRAY = ROOT / "scripts/benchmark_model_array.slurm"
FAKE = "leaderboard/configs/master_fake.yaml"


@pytest.fixture
def invoke(tmp_path):
    srun = tmp_path / "srun"
    srun.write_text(
        "#!/usr/bin/env python3\nimport json, os, sys\n"
        "print(json.dumps(sys.argv[1:]))\n"
        "if os.getenv('FAIL_BENCHMARK') and 'leaderboard.benchmark' in sys.argv: sys.exit(7)\n"
    )
    srun.chmod(0o755)
    env = {
        **os.environ,
        "SEPIA_PYTHON": sys.executable,
        "PYTHONPATH": str(ROOT),
        "PATH": f"{tmp_path}{os.pathsep}{os.environ['PATH']}",
        "SLURM_SUBMIT_DIR": str(ROOT),
    }
    env.pop("SLURM_ARRAY_TASK_ID", None)
    env.pop("BENCHMARK_ARRAY", None)

    def run(*args, index=None, array=True, fail=False):
        task_env = dict(env)
        if index is not None:
            task_env["SLURM_ARRAY_TASK_ID"] = str(index)
        if fail:
            task_env["FAIL_BENCHMARK"] = "1"
        return subprocess.run(
            ["bash", str(ARRAY if array else SCRIPT), *args],
            cwd=tmp_path,
            env=task_env,
            capture_output=True,
            text=True,
        )

    return run


def calls(result):
    assert result.returncode == 0, result.stderr
    return [json.loads(line) for line in result.stdout.splitlines()]


def benchmark_args(dataset=None, config=FAKE):
    args = [
        "--ntasks=1",
        sys.executable,
        "-m",
        "leaderboard.benchmark",
        "--model",
        "tiny_backbone",
        "--config_path",
        config,
    ]
    return args + (["--dataset", dataset] if dataset else [])


def test_array_range_covers_the_dataset_registry(invoke):
    result = invoke("--array", "tiny_backbone", "--config-path", FAKE)
    assert result.returncode == 0, result.stderr
    assert result.stdout.strip() == f"0-{len(DATASETS) - 1}"


@pytest.mark.parametrize(
    "dataset", [DATASETS[0], "adel", "deepliif_256_20X", DATASETS[-1]]
)
def test_dispatches_one_parent_pair(invoke, dataset):
    result = invoke(
        "tiny_backbone", "--config-path", FAKE, index=DATASETS.index(dataset)
    )
    assert calls(result) == [benchmark_args(dataset)]


def test_standalone_runs_every_registered_dataset(invoke):
    result = invoke("tiny_backbone", "--config-path", FAKE, array=False)
    assert calls(result) == [benchmark_args()]


def test_standalone_fails_with_the_benchmark(invoke):
    result = invoke(
        "tiny_backbone", "--config-path", FAKE, array=False, fail=True
    )
    assert result.returncode == 7


@pytest.mark.parametrize("index", [None, "-1", str(len(DATASETS)), "invalid"])
def test_rejects_invalid_array_index(invoke, index):
    result = invoke("tiny_backbone", "--config-path", FAKE, index=index)
    assert result.returncode != 0
    assert "SLURM_ARRAY_TASK_ID must be in" in result.stderr
    assert not result.stdout


def test_standalone_rejects_array_environment(invoke):
    result = invoke(
        "tiny_backbone", "--config-path", FAKE, array=False, index=0
    )
    assert result.returncode != 0
    assert "Use benchmark_model_array.slurm" in result.stderr
    assert not result.stdout


@pytest.mark.parametrize(
    ("model", "config", "error"),
    [
        ("unknown", FAKE, "Unknown model"),
        ("tiny_backbone", "absent.yaml", "No such file"),
    ],
)
def test_rejects_invalid_model_or_config(invoke, model, config, error):
    result = invoke("--array", model, "--config-path", config)
    assert result.returncode != 0 and error in result.stderr
    assert not result.stdout


def test_rejects_incomplete_master(invoke, tmp_path):
    config = tmp_path / "master.yaml"
    config.write_text("tiny_backbone:\n  configs: [missing.yaml]\n")
    result = invoke("--array", "tiny_backbone", "--config-path", str(config))
    assert result.returncode != 0 and "Missing config layer" in result.stderr
    assert not result.stdout


@pytest.mark.parametrize("external", ["her2match", "deepliif_bc_256_20X"])
def test_rejects_missing_external_config(invoke, tmp_path, external):
    with (ROOT / FAKE).open() as stream:
        master = yaml.load(stream, Loader=CustomLoader)
    master.pop(external)
    for entry in master.values():
        if isinstance(entry, dict) and "configs" in entry:
            entry["configs"] = [str(layer) for layer in entry["configs"]]
    config = tmp_path / "master.yaml"
    config.write_text(yaml.safe_dump(master))
    result = invoke("--array", "tiny_backbone", "--config-path", str(config))
    assert (
        result.returncode != 0
        and f"Master config needs configs for {external}" in result.stderr
    )
    assert not result.stdout


def test_tldr_commands_execute_with_fixture_tools(tmp_path):
    text = (
        (ROOT / "docs/index.md")
        .read_text()
        .split("## Try a synthetic run", 1)[1]
    )
    commands = re.search(r"```bash\n(.*?)```", text, re.DOTALL).group(1)
    assert "make install" in commands
    commands = commands.replace("make install", ":")
    uv = tmp_path / "uv"
    uv.write_text(
        f"#!{sys.executable}\nimport json, sys\nprint(json.dumps(sys.argv[1:]))\n"
    )
    uv.chmod(0o755)
    result = subprocess.run(
        ["bash", "-eu", "-c", commands],
        cwd=ROOT,
        capture_output=True,
        text=True,
        env={
            **os.environ,
            "PATH": f"{tmp_path}{os.pathsep}{os.environ['PATH']}",
            "PYTHONPATH": str(ROOT),
        },
    )
    assert result.returncode == 0, result.stderr
    assert json.loads(result.stdout.splitlines()[0]) == [
        "run",
        "python",
        "leaderboard/benchmark.py",
        "--config_path",
        "leaderboard/configs/master_fake.yaml",
        "--dataset",
        "mihic",
        "--model",
        "tiny_backbone",
    ]
