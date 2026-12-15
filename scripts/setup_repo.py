"""One-command benchmark setup for a fresh clone of Sepia.

`all` runs five steps in order. `env` checks uv and git-lfs, pulls the
LFS files and makes sure `.env` holds HF_TOKEN and OUTPUT_DIR. `datasets`
downloads every dataset in `scripts/setup/datasets.py`'s DATASET_SPECS, at
its pinned Hub revision where it has one. `configs` checks that the dataset
configs name what was downloaded (they resolve their data directory
against OUTPUT_DIR themselves, so no tracked dataset config is rewritten).
`models` checks HuggingFace access and caches the current weights of every
model in `leaderboard.models.MODELS` (`scripts/setup/models.py`: each model
file's `HF_REPO`, `tiny_backbone` excepted). `smoke-test` runs `tiny_backbone`
on a downloaded dataset to prove the pipeline works end-to-end.

    uv run python -m scripts.setup_repo all      # everything, in order
    uv run python -m scripts.setup_repo env
    uv run python -m scripts.setup_repo datasets --datasets mihic --datasets her2_ihc_40x
    uv run python -m scripts.setup_repo verify-datasets   # hash vs Hub pins
    uv run python -m scripts.setup_repo configs
    uv run python -m scripts.setup_repo models --models h0_mini
    uv run python -m scripts.setup_repo smoke-test
"""

from __future__ import annotations

import os
from pathlib import Path

from dotenv import load_dotenv

REPO_ROOT = Path(__file__).resolve().parents[1]


def _load_dotenv(repo_root: Path) -> None:
    """Load .env before imports freeze huggingface_hub's cache-path constants."""
    load_dotenv(repo_root / ".env")


_load_dotenv(REPO_ROOT)

import typer  # noqa: E402
from rich.console import Console  # noqa: E402
from rich.table import Table  # noqa: E402

from scripts.setup.configs import (  # noqa: E402
    patch_master_use_fake,
    patch_model_device,
    patch_model_pin_memory,
    verify_dataset_config,
)
from scripts.setup.datasets import (  # noqa: E402
    DATASET_SPECS,
    download_all,
    registry_cohorts,
    verify_datasets,
)
from scripts.setup.env import (  # noqa: E402
    check_git_lfs_installed,
    check_uv_installed,
    detect_device,
    ensure_env_file,
    ensure_hf_home,
    ensure_output_dir,
    pull_git_lfs,
    resolve_output_dir,
    verify_lfs_manifests,
)
from scripts.setup.models import check_all_models, model_specs  # noqa: E402
from scripts.setup.smoke_test import run_smoke_test  # noqa: E402

app = typer.Typer(add_completion=False, help=__doc__)
console = Console()

MASTER_CONFIG = REPO_ROOT / "leaderboard" / "configs" / "master.yaml"
MODEL_CONFIG_DIR = REPO_ROOT / "leaderboard" / "configs" / "models"


def run_env(repo_root: Path, prompt_fn=input) -> bool:
    """Check tools and LFS manifests; ensure HF_TOKEN, OUTPUT_DIR and HF_HOME.

    Return success.
    """
    if not check_uv_installed():
        console.print(
            "[red]uv not found on PATH.[/red] Install: https://docs.astral.sh/uv/"
        )
        return False
    if not check_git_lfs_installed():
        console.print(
            "[red]git-lfs not found on PATH.[/red] Install: https://git-lfs.com/"
        )
        return False

    lfs_ok, lfs_detail = pull_git_lfs(repo_root)
    if not lfs_ok:
        console.print(
            f"[red]`git lfs pull` failed:[/red] {lfs_detail}\n"
            "[red]LFS-tracked files (dataset manifests, weights) may be "
            "missing or corrupt.[/red]"
        )
        return False

    # Verify actual manifest bytes even after a successful pull.
    manifests_ok, manifest_problems = verify_lfs_manifests(repo_root)
    if not manifests_ok:
        console.print(
            "[red]Split manifests are not readable after `git lfs pull`:[/red]"
        )
        for problem in manifest_problems:
            console.print(f"  [red]{problem}[/red]")
        console.print(
            "[red]Fix with `git lfs install && git lfs pull` in this "
            "checkout.[/red]"
        )
        return False

    token = ensure_env_file(repo_root, prompt_fn=prompt_fn)
    if not token:
        console.print(
            "[red]No HF_TOKEN provided -- most models need one.[/red]"
        )
        return False
    os.environ["HF_TOKEN"] = token

    output_dir = ensure_output_dir(repo_root)
    console.print(f"[green]OUTPUT_DIR set to {output_dir}[/green]")

    hf_home = ensure_hf_home(repo_root)
    os.environ["HF_HOME"] = str(hf_home)
    console.print(f"[green]HF_HOME set to {hf_home}[/green]")

    device = detect_device()
    console.print(f"[green]Detected device: {device}[/green]")
    return True


def run_datasets(
    repo_root: Path,
    only: list[str] | None = None,
    max_workers: int = 2,
):
    """Download selected datasets under OUTPUT_DIR, up to max_workers at a time."""
    output_dir_root = resolve_output_dir(repo_root)
    console.print(
        f"[cyan]Datasets will be downloaded under {output_dir_root} "
        f"(up to {max_workers} at a time)[/cyan]"
    )
    return download_all(
        repo_root,
        output_dir_root,
        only=only,
        progress_fn=lambda msg: console.print(f"[dim]  {msg}[/dim]"),
        max_workers=max_workers,
    )


def run_configs(repo_root: Path, device: str) -> list[str]:
    """Return dataset-config problems and patch model configs for non-cuda devices.

    Dataset paths stay portable (`!output` and repo-relative `!path`) and
    are verified without rewriting tracked configs.
    """
    patch_master_use_fake(MASTER_CONFIG, use_fake=False)

    config_dir = repo_root / "leaderboard" / "configs" / "datasets"
    problems: list[str] = []
    for spec in DATASET_SPECS:
        # Shared downloads can feed configs with different split manifests.
        manifest_overrides = dict(spec.manifest_path_by_config)
        for config_name in spec.config_names:
            manifest_path = manifest_overrides.get(
                config_name, spec.manifest_path
            )
            problems += verify_dataset_config(
                config_dir / f"{config_name}_2_client.yaml",
                output_subdir=spec.output_dir,
                manifest_path=repo_root / manifest_path
                if manifest_path
                else None,
            )
    for problem in problems:
        console.print(f"[red]{problem}[/red]")

    if device != "cuda":
        for model_spec in model_specs():
            model_config = MODEL_CONFIG_DIR / f"{model_spec.name}_client.yaml"
            patch_model_device(model_config, device)
            patch_model_pin_memory(model_config, pin_memory=False)
    return problems


def _resolve_configs_device(device: str | None) -> str:
    """Use an explicit device or default to cuda without patching model configs.

    A shared checkout's login node may lack the GPU used by compute nodes;
    CPU/MPS-only setups must opt in with --device.
    """
    if device is not None:
        return device
    detected = detect_device()
    if detected != "cuda":
        console.print(
            f"[yellow]No GPU detected on this machine ({detected}), but "
            "model configs were left untouched (assumed cuda) -- these "
            "config files may be shared with a cluster's GPU compute "
            "nodes. Pass --device cpu explicitly if this machine really "
            "is where jobs will run.[/yellow]"
        )
    return "cuda"


def run_models(only: list[str] | None = None):
    """Check Hub access and cache weights for models selected by `only`."""
    return check_all_models(only=only)


def run_smoke(repo_root: Path, dataset: str = "mihic"):
    """Run the smoke test against `dataset` (default `mihic`)."""
    return run_smoke_test(repo_root, dataset=dataset)


def _pick_smoke_dataset(dataset_results) -> str:
    """Prefer downloaded MIHIC, then HER2-IHC-40x."""
    available = {
        r.name
        for r in dataset_results
        if r.status in ("downloaded", "skipped_existing")
    }
    for candidate in ("mihic", "her2_ihc_40x"):
        if candidate in available:
            return candidate
    return "mihic"


def _failures(dataset_results) -> list[str]:
    """Return failed cohorts, excluding existing copies.

    download_all records exceptions; the CLI must turn failures into a nonzero exit.
    """
    return [r.name for r in dataset_results if r.status == "failed"]


def _print_table(title: str, rows: list[tuple[str, str, str]]) -> None:
    table = Table(title=title)
    table.add_column("Name")
    table.add_column("Status")
    table.add_column("Detail")
    for name, status, detail in rows:
        table.add_row(name, status, detail)
    console.print(table)


@app.command()
def env() -> None:
    """Check uv/git-lfs, ensure .env has HF_TOKEN and OUTPUT_DIR."""
    if not run_env(REPO_ROOT):
        raise typer.Exit(code=1)


@app.command()
def datasets(
    dataset: list[str] = typer.Option(  # noqa: B008
        None, "--datasets", help="Restrict to these dataset names (repeatable)."
    ),
    workers: int = typer.Option(
        2, "--workers", help="Max concurrent downloads."
    ),
) -> None:
    """Download every dataset in DATASET_SPECS, or only `--datasets`."""
    results = run_datasets(REPO_ROOT, only=dataset or None, max_workers=workers)
    _print_table("Datasets", [(r.name, r.status, r.detail) for r in results])
    if failed := _failures(results):
        console.print(f"[red]Failed to download: {', '.join(failed)}[/red]")
        raise typer.Exit(code=1)


@app.command(name="verify-datasets")
def verify_datasets_cmd(
    dataset: list[str] = typer.Option(  # noqa: B008
        None, "--datasets", help="Restrict to these dataset names (repeatable)."
    ),
    rehash: bool = typer.Option(
        False,
        "--rehash",
        help="Hash downloads already recorded at their pin too.",
    ),
) -> None:
    """Check every existing download against its Hub pin; download nothing.

    A download without `_hf_revision.txt` (every one made before the pins)
    has each file hashed against the Hub's LFS sha256 at the pin and, on a
    full match, gets the record written; any difference fails and names the
    files. The two cohorts off the Hub, MIHIC and HER2-IHC-40x, have their
    images counted per split instead. A cohort the benchmark reads that is
    not downloaded fails too: with a wrong OUTPUT_DIR every row would read
    "not_downloaded" and the command would exit 0.
    """
    output_dir_root = resolve_output_dir(REPO_ROOT)
    results = verify_datasets(
        output_dir_root,
        only=dataset or None,
        rehash=rehash,
        progress_fn=lambda msg: console.print(f"[dim]  {msg}[/dim]"),
    )
    _print_table(
        "Dataset revisions", [(r.name, r.status, r.detail) for r in results]
    )
    cohorts = registry_cohorts()
    missing = [
        r.name
        for r in results
        if r.status == "not_downloaded" and r.name in cohorts
    ]
    failed = _failures(results)
    if failed:
        console.print(f"[red]Off the pin: {', '.join(failed)}[/red]")
    if missing:
        console.print(
            f"[red]Not downloaded under {output_dir_root}: "
            f"{', '.join(missing)}[/red]"
        )
    if failed or missing:
        raise typer.Exit(code=1)


@app.command()
def configs(
    device: str = typer.Option(
        None,
        "--device",
        help='Explicitly patch model configs to this device ("cpu"/"mps"). '
        "Omit to leave model configs untouched (assumes cuda) -- the safe "
        "default for checkouts shared with a cluster's GPU compute nodes.",
    ),
) -> None:
    """Check dataset configs against the downloads; patch model configs."""
    if run_configs(REPO_ROOT, device=_resolve_configs_device(device)):
        raise typer.Exit(code=1)
    console.print("[green]Configs checked.[/green]")


@app.command()
def models(
    model: list[str] = typer.Option(  # noqa: B008
        None, "--models", help="Restrict to these model names (repeatable)."
    ),
) -> None:
    """Check HuggingFace access and cache weights for every in-scope model."""
    results = run_models(only=model or None)
    _print_table("Models", [(r.name, r.status, r.detail) for r in results])


@app.command(name="smoke-test")
def smoke_test_cmd(
    dataset: str = typer.Option(
        "mihic", help="Dataset to run the smoke test against."
    ),
) -> None:
    """Run tiny_backbone against real, downloaded data end-to-end."""
    result = run_smoke(REPO_ROOT, dataset=dataset)
    if result.passed:
        console.print(f"[green]Smoke test passed: {result.detail}[/green]")
    else:
        console.print(f"[red]Smoke test failed: {result.detail}[/red]")
        raise typer.Exit(code=1)


@app.command(name="all")
def run_all(
    workers: int = typer.Option(
        2, "--workers", help="Max concurrent dataset downloads."
    ),
    device: str = typer.Option(
        None,
        "--device",
        help='Explicitly patch model configs to this device ("cpu"/"mps"). '
        "Omit to leave model configs untouched (assumes cuda) -- the safe "
        "default for checkouts shared with a cluster's GPU compute nodes.",
    ),
) -> None:
    """Run env, datasets, configs, models, then smoke-test, in order."""
    console.print("[bold]== Step 1/5: env ==[/bold]")
    if not run_env(REPO_ROOT):
        raise typer.Exit(code=1)

    console.print("[bold]== Step 2/5: datasets ==[/bold]")
    dataset_results = run_datasets(REPO_ROOT, max_workers=workers)
    _print_table(
        "Datasets", [(r.name, r.status, r.detail) for r in dataset_results]
    )

    # Finish caching models, then report download failures in the final exit.
    problems = [f"dataset {name}" for name in _failures(dataset_results)]

    console.print("[bold]== Step 3/5: configs ==[/bold]")
    if run_configs(REPO_ROOT, device=_resolve_configs_device(device)):
        problems.append("dataset configs")
    else:
        console.print("[green]Configs checked.[/green]")

    console.print("[bold]== Step 4/5: models ==[/bold]")
    model_results = run_models()
    _print_table(
        "Models", [(r.name, r.status, r.detail) for r in model_results]
    )
    # Missing model gates/tokens are expected; report them without failing setup.

    console.print("[bold]== Step 5/5: smoke-test ==[/bold]")
    smoke_dataset = _pick_smoke_dataset(dataset_results)
    smoke_result = run_smoke(REPO_ROOT, dataset=smoke_dataset)
    if smoke_result.passed:
        console.print(
            f"[green]Smoke test passed: {smoke_result.detail}[/green]"
        )
    else:
        console.print(f"[red]Smoke test failed: {smoke_result.detail}[/red]")
        problems.append("smoke test")

    if problems:
        console.print(f"[red]Setup incomplete: {', '.join(problems)}[/red]")
        raise typer.Exit(code=1)


if __name__ == "__main__":
    app()
