"""Fine-grained smoke harness: every registered model, every task, on CPU.

`scripts/setup_repo.py smoke-test` runs ONE (model, dataset) pair through
`leaderboard/benchmark.py` end to end. That proves the pipeline works; it
says nothing about the other backbones or the other tasks. This CLI is
the complementary check -- one cheap CPU item per model and per task, so a
load or wiring break surfaces in minutes on a login or CPU node
instead of hours into a GPU job array.

    uv run python -m scripts.smoke_all tasks
    uv run python -m scripts.smoke_all models --models tiny_backbone
    uv run python -m scripts.smoke_all models          # all, needs weights
    uv run python -m scripts.smoke_all all

Every command exits non-zero if any item failed, and one item's failure
never ends the sweep -- see `scripts/smoke/result.py` for why that is the
module's headline contract.

`models` LOADS WEIGHTS. Only `tiny_backbone` needs none; for every other
model the weights must already be in the HF cache (`make setup`). Pass `--models tiny_backbone` for a check that
touches no network at all, or run with `HF_HUB_OFFLINE=1` to make a missing
cache entry a fast, explicit failure instead of a download.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Annotated

from dotenv import load_dotenv

REPO_ROOT = Path(__file__).resolve().parents[1]


def _load_dotenv(repo_root: Path) -> None:
    """Load `.env` before Hugging Face imports freeze cache paths.

    Loading it later updates the environment but leaves the Hub's
    import-time `HF_HOME`/`HF_HUB_CACHE` values unchanged.
    """
    load_dotenv(repo_root / ".env")


_load_dotenv(REPO_ROOT)

import typer  # noqa: E402
from rich.console import Console  # noqa: E402
from rich.table import Table  # noqa: E402

from scripts.smoke import models as smoke_models  # noqa: E402
from scripts.smoke import tasks as smoke_tasks  # noqa: E402
from scripts.smoke.result import (  # noqa: E402
    FAILED,
    OK,
    SKIPPED,
    SmokeResult,
    exit_code,
    sweep,
)

app = typer.Typer(add_completion=False, help=__doc__)
console = Console()

_STATUS_STYLE = {OK: "green", FAILED: "red", SKIPPED: "yellow"}


def _progress(row: SmokeResult) -> None:
    """Print each row immediately to expose progress during long sweeps."""
    console.print(f"  {row.status:8s} {row.kind:12s} {row.name}")


def _print_table(title: str, rows: list[SmokeResult]) -> None:
    """Render rows and their non-fatal notes in sweep order."""
    table = Table(title=title, show_lines=False)
    table.add_column("item", overflow="fold")
    table.add_column("check")
    table.add_column("status")
    table.add_column("detail / reason", overflow="fold")
    for row in rows:
        style = _STATUS_STYLE.get(row.status, "")
        detail = row.detail
        if row.notes:
            detail = "\n".join([detail, *(f"! {n}" for n in row.notes)]).strip()
        table.add_row(
            row.name,
            row.kind,
            f"[{style}]{row.status}[/{style}]" if style else row.status,
            detail,
        )
    console.print(table)


def _summarize(rows: list[SmokeResult], verbose: bool) -> None:
    """Print status counts, notes and optional failure tracebacks."""
    passed = sum(1 for row in rows if row.status == OK)
    failed = [row for row in rows if row.status == FAILED]
    skipped = sum(1 for row in rows if row.status == SKIPPED)
    console.print(
        f"[bold]{passed} ok, {len(failed)} failed, {skipped} skipped[/bold] "
        f"({len(rows)} checks)"
    )
    noted = [row for row in rows if row.notes]
    if noted:
        console.print("[yellow]Notes and config findings:[/yellow]")
        for row in noted:
            for note in row.notes:
                console.print(f"  {row.name} ({row.kind}): {note}")
    if verbose:
        for row in failed:
            console.print(f"[red]--- {row.name} ({row.kind}) ---[/red]")
            console.print(row.traceback or row.detail)


@app.command()
def configs(
    model: Annotated[
        list[str] | None,
        typer.Option("--models", help="Model key to check; repeatable."),
    ] = None,
    config_path: Annotated[
        Path,
        typer.Option("--config-path", help="Master config to layer from."),
    ] = smoke_models.MASTER_CONFIG,
    verbose: Annotated[
        bool,
        typer.Option("--verbose", help="Print a traceback per failed item."),
    ] = False,
) -> None:
    """Check every model's config and transform WITHOUT loading any weights.

    Seconds, no network, no checkpoint: the config layering of a tile
    pair and a dense pair, the internal agreement between `layer_indices`
    and `encoder_channels`, and the whole `model_transform` contract (pure
    numpy). Run this before submitting anything.
    """
    from leaderboard.models import MODELS

    config = smoke_models.load_master_config(config_path)
    keys = list(model) if model else list(MODELS)
    unknown = [key for key in keys if key not in MODELS]
    if unknown:
        console.print(f"[red]Unknown model key(s): {unknown}[/red]")
        raise typer.Exit(code=2)

    rows = sweep(
        keys,
        lambda key: smoke_models.check_model_config(key, config),
        on_row=_progress,
    )
    _print_table("Model configs", rows)
    _summarize(rows, verbose)
    raise typer.Exit(code=exit_code(rows))


def _public_models() -> list[str]:
    from docs.leaderboard.metadata import model_access
    from leaderboard.models import MODELS

    access = model_access()
    internal = [key for key in MODELS if access.get(key) == "internal"]
    if internal:
        console.print(
            f"[dim]Skipping internal model(s): {', '.join(internal)}[/dim]"
        )
    return [key for key in MODELS if key not in internal]


@app.command()
def models(
    model: Annotated[
        list[str] | None,
        typer.Option(
            "--models",
            help="Model key to check; repeatable. Default: every key in "
            "`leaderboard.models.MODELS`.",
        ),
    ] = None,
    tile_dataset: Annotated[
        str,
        typer.Option(
            "--tile-dataset",
            help="Offline dataset for the tile encoder's config.",
        ),
    ] = smoke_models.DEFAULT_TILE_DATASET,
    dense_dataset: Annotated[
        str,
        typer.Option(
            "--dense-dataset",
            help="Online dataset for the dense encoder's config.",
        ),
    ] = smoke_models.DEFAULT_DENSE_DATASET,
    tile_size: Annotated[
        list[int] | None,
        typer.Option(
            "--tile-size",
            help="Synthetic tile side in pixels; repeatable. Defaults to "
            "every tile size the dataset configs declare "
            "(256/224/200/128).",
        ),
    ] = None,
    dense_tile_size: Annotated[
        list[int] | None,
        typer.Option(
            "--dense-tile-size",
            help="Tile side for the dense half; repeatable. Defaults to "
            "the same sweep as the tile half.",
        ),
    ] = None,
    batch_size: Annotated[
        int, typer.Option("--batch-size", help="Batch size for the forwards.")
    ] = 2,
    device: Annotated[
        str, typer.Option("--device", help="Device to run on.")
    ] = "cpu",
    dense: Annotated[
        bool,
        typer.Option(
            "--dense/--no-dense",
            help="Also check the dense encoder.",
        ),
    ] = True,
    config_path: Annotated[
        Path,
        typer.Option("--config-path", help="Master config to layer from."),
    ] = smoke_models.MASTER_CONFIG,
    verbose: Annotated[
        bool,
        typer.Option("--verbose", help="Print a traceback per failed item."),
    ] = False,
) -> None:
    """Load, transform and forward the named models, else every non-internal one."""
    from leaderboard.models import MODELS

    config = smoke_models.load_master_config(config_path)
    keys = list(model) if model else _public_models()
    unknown = [key for key in keys if key not in MODELS]
    if unknown:
        console.print(f"[red]Unknown model key(s): {unknown}[/red]")
        raise typer.Exit(code=2)

    sizes = tuple(tile_size) if tile_size else smoke_models.DEFAULT_TILE_SIZES
    console.print(
        f"Checking {len(keys)} model(s) on {device}, tiles {list(sizes)}, "
        f"batch {batch_size}"
    )

    rows = sweep(
        keys,
        lambda key: smoke_models.check_model(
            key,
            config,
            tile_dataset=tile_dataset,
            dense_dataset=dense_dataset,
            tile_sizes=sizes,
            dense_tile_sizes=(
                tuple(dense_tile_size)
                if dense_tile_size
                else smoke_models.DEFAULT_TILE_SIZES
            ),
            batch_size=batch_size,
            device=device,
            dense=dense,
        ),
        on_row=_progress,
    )
    _print_table("Models", rows)
    _summarize(rows, verbose)
    raise typer.Exit(code=exit_code(rows))


@app.command()
def tasks(
    task: Annotated[
        list[str] | None,
        typer.Option(
            "--tasks",
            help="Task class name to check; repeatable. Default: all 9.",
        ),
    ] = None,
    dense_dataset: Annotated[
        str,
        typer.Option(
            "--dense-dataset",
            help="Dataset whose config is borrowed for a task no dataset "
            "selects.",
        ),
    ] = smoke_models.DEFAULT_DENSE_DATASET,
    device: Annotated[
        str, typer.Option("--device", help="Device to run on.")
    ] = "cpu",
    config_path: Annotated[
        Path,
        typer.Option("--config-path", help="Master config to layer from."),
    ] = smoke_models.MASTER_CONFIG,
    verbose: Annotated[
        bool,
        typer.Option("--verbose", help="Print a traceback per failed item."),
    ] = False,
) -> None:
    """Build, one-step-train and score every task on synthetic data."""
    config = smoke_models.load_master_config(config_path)
    specs = {spec.class_name: spec for spec in smoke_tasks.TASK_SPECS}
    wanted = list(task) if task else list(specs)
    unknown = [name for name in wanted if name not in specs]
    if unknown:
        console.print(f"[red]Unknown task name(s): {unknown}[/red]")
        raise typer.Exit(code=2)

    console.print(f"Checking {len(wanted)} task(s) on {device}")
    rows = sweep(
        wanted,
        lambda name: smoke_tasks.check_task(
            specs[name],
            config,
            dense_dataset=dense_dataset,
            device=device,
        ),
        on_row=_progress,
    )
    _print_table("Tasks", rows)
    _summarize(rows, verbose)
    raise typer.Exit(code=exit_code(rows))


@app.command("all")
def run_all(
    device: Annotated[
        str, typer.Option("--device", help="Device to run on.")
    ] = "cpu",
    config_path: Annotated[
        Path,
        typer.Option("--config-path", help="Master config to layer from."),
    ] = smoke_models.MASTER_CONFIG,
    verbose: Annotated[
        bool,
        typer.Option("--verbose", help="Print a traceback per failed item."),
    ] = False,
) -> None:
    """Run the task sweep, then the full model sweep, then exit non-zero
    if either half had a failure.

    Tasks first, deliberately: they need no weights and take seconds, so a
    broken task shows up before the multi-minute model sweep starts
    loading checkpoints.
    """
    config = smoke_models.load_master_config(config_path)
    specs = {spec.class_name: spec for spec in smoke_tasks.TASK_SPECS}

    console.print("[bold]== Tasks ==[/bold]")
    task_rows = sweep(
        list(specs),
        lambda name: smoke_tasks.check_task(
            specs[name],
            config,
            dense_dataset=smoke_models.DEFAULT_DENSE_DATASET,
            device=device,
        ),
        on_row=_progress,
    )
    _print_table("Tasks", task_rows)

    console.print("[bold]== Models ==[/bold]")
    model_rows = sweep(
        _public_models(),
        lambda key: smoke_models.check_model(key, config, device=device),
        on_row=_progress,
    )
    _print_table("Models", model_rows)

    rows = task_rows + model_rows
    _summarize(rows, verbose)
    raise typer.Exit(code=exit_code(rows))


if __name__ == "__main__":
    # Report the caller-selected cache-only mode: missing weights fail fast.
    if os.environ.get("HF_HUB_OFFLINE") == "1":
        console.print("[dim]HF_HUB_OFFLINE=1: cache-only, no downloads[/dim]")
    app()
