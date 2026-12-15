"""Aggregates the committed results (data/out/results/, git-tracked) and,
with --include-live-results, the run outputs ($OUTPUT_DIR/results, where
leaderboard/benchmark.py writes) final_results.json files into
docs/leaderboard/data/{models,datasets,results,rankings}.json for the
results page (`docs/leaderboard/build_page.py`): per-model average rank
across datasets, full per-(model,dataset) metrics, and static metadata
(access, task type, known-issue flags) from
docs/leaderboard/metadata.py (the access from model_facts.yaml).

The ranked columns are the page's (`docs/leaderboard/build_page.py`): the
trained datasets and the external test sets together, each with the same
weight in the overall and per-task-type ranks and the composite. An
external test set keeps its `is_external` flag and the dataset whose heads
score it in the datasets payload.

Usage:
    uv run --no-sync python -m docs.leaderboard.build_data
    uv run --no-sync python -m docs.leaderboard.build_data --allow-old-protocol
    uv run --no-sync python -m docs.leaderboard.build_data --include-live-results
    uv run --no-sync python -m docs.leaderboard.build_data --allow-unattributed
    uv run --no-sync python -m docs.leaderboard.build_data \
        --include-live-results --allow-unattributed-live
"""

from __future__ import annotations

import json
import warnings

import pandas as pd

from docs.leaderboard.metadata import (
    KNOWN_ISSUES_BY_DATASET,
    KNOWN_ISSUES_BY_MODEL,
    TASK_TYPE,
    model_access,
)
from leaderboard import registry
from leaderboard.datasets import DATASETS
from leaderboard.ranking import (
    MasterConfigHelper,
    code_provenance_summary,
    detect_mixed_primary_metrics,
    explode_pair_metrics,
    leaderboard_pivot,
    rank_complete_models,
    result_exclusion_reason,
    select_final_results,
)
from sepia.utils import Path, committed_results_dir, run_outputs_dir

REPO_ROOT = Path(__file__).resolve().parents[2]

# Row keys that are not metrics: a `results` row's `metrics` takes every
# other non-NaN scalar.
_ROW_META_KEYS = (
    "model",
    "dataset",
    "is_external",
    "source_dataset",
    "source",
    "source_file",
    "run_timestamp",
    "primary_metric_name",
    "primary_metric_mode",
    "primary_metric_value",
)


def _public_source_file(path: Path, repo_root: Path) -> str | None:
    """Return a repository-relative provenance path, never an outside path."""
    try:
        return path.resolve().relative_to(repo_root.resolve()).as_posix()
    except ValueError:
        return None


def scan_run_outputs(
    results_dir: Path,
    allow_old_protocol: bool = False,
    allow_unattributed: bool = False,
    *,
    repo_root: Path = REPO_ROOT,
) -> dict[tuple[str, str], dict]:
    """The run outputs' pairs, {(model, dataset): {"metrics",
    "run_timestamp", "source": "live"}}.

    For each `results_dir/<dataset>/<model>/` the run is the one
    `leaderboard.ranking.select_final_results` picks: never a smoke run,
    the newest whose `result_exclusion_reason` is None under
    `allow_old_protocol` and `allow_unattributed`. The tree is walked
    rather than a manifest's pairs read because it holds every run pair,
    which no manifest lists ahead of time.

    `main` reads this tree, `sepia.utils.run_outputs_dir()`
    (`$OUTPUT_DIR/results`), only under `--include-live-results`: it holds
    runs never pushed, whose predictions were never copied, and a later run
    there replaces the pushed result of its pair (`merge_sources`). With
    the default OUTPUT_DIR it is the committed tree too, whose own
    `<dataset>/<model>/final_results.json` `select_final_results` skips.
    """
    collected: dict[tuple[str, str], dict] = {}
    if not results_dir.exists():
        return collected
    for dataset_dir in sorted(p for p in results_dir.iterdir() if p.is_dir()):
        for model_dir in sorted(p for p in dataset_dir.iterdir() if p.is_dir()):
            result_path = select_final_results(
                results_dir,
                dataset_dir.name,
                model_dir.name,
                allow_old_protocol=allow_old_protocol,
                allow_unattributed=allow_unattributed,
            ).path
            if result_path is None:
                continue
            with open(result_path) as f:  # type: ignore[call-overload]
                metrics = json.load(f)
            payload = {
                "metrics": metrics,
                "run_timestamp": result_path.parent.name,
                "source": "live",
            }
            source_file = _public_source_file(result_path, repo_root)
            if source_file is not None:
                payload["source_file"] = source_file
            collected[(model_dir.name, dataset_dir.name)] = payload
    return collected


def scan_committed_results(
    committed_dir: Path,
    allow_old_protocol: bool = False,
    allow_unattributed: bool = False,
    *,
    repo_root: Path = REPO_ROOT,
) -> dict[tuple[str, str], dict]:
    """The committed pairs, {(model, dataset): payload}, each payload the
    `data/out/results/<dataset>/<model>/final_results.json` that
    the results push writes (`metrics`, `run_timestamp`,
    `source`), minus those `result_exclusion_reason` rejects.

    The push applies the same filter, but a pair whose rerun crashed keeps
    its older committed file, and a push may have passed
    `--allow-unattributed`, so it is applied here too. Rejected pairs are
    warned about by name and reason, so they read as missing rather than
    vanish.
    """
    collected: dict[tuple[str, str], dict] = {}
    if not committed_dir.exists():
        return collected
    excluded: list[str] = []
    for dataset_dir in sorted(p for p in committed_dir.iterdir() if p.is_dir()):
        for model_dir in sorted(p for p in dataset_dir.iterdir() if p.is_dir()):
            result_file = model_dir / "final_results.json"
            if not result_file.exists():
                continue
            with open(result_file) as f:  # type: ignore[call-overload]
                payload = json.load(f)
            reason = result_exclusion_reason(
                payload.get("metrics"),
                allow_old_protocol,
                allow_unattributed=allow_unattributed,
            )
            if reason is not None:
                excluded.append(
                    f"{dataset_dir.name}/{model_dir.name} ({reason})"
                )
                continue
            entry = dict(payload)
            entry.pop("source_file", None)
            source_file = _public_source_file(result_file, repo_root)
            if source_file is not None:
                entry["source_file"] = source_file
            collected[(model_dir.name, dataset_dir.name)] = entry
    if excluded:
        warnings.warn(
            f"{len(excluded)} committed result(s) excluded, shown as "
            "missing: "
            + ", ".join(excluded[:20])
            + (" ..." if len(excluded) > 20 else "")
            + ". --allow-old-protocol keeps older-protocol runs, "
            "--allow-unattributed unattributed ones.",
            stacklevel=2,
        )
    return collected


def _drop_deregistered_models(exploded_df: pd.DataFrame) -> pd.DataFrame:
    """Drop the rows of models not in `leaderboard.models.MODELS`, with a
    warning, so a drop is never silent.

    Models are discovered from the result directories (both scans
    `iterdir()`), not from `MODELS`, so a deleted model's stored results
    would otherwise still rank against the current field, with
    `access` silently None (every metadata lookup is
    `.get()`). A filter, not a deletion: the results stay under
    `data/out/results/` as provenance, and re-registering the model brings
    its numbers back with no re-run. `MODELS` is imported lazily because it
    pulls in every model loader, a cost the tooling that imports this
    module need not pay.
    """
    if exploded_df.empty or "model" not in exploded_df.columns:
        return exploded_df
    from leaderboard.models import MODELS

    orphans = sorted({str(m) for m in exploded_df["model"]} - set(MODELS))
    if not orphans:
        return exploded_df

    warnings.warn(
        f"dropping {len(orphans)} model(s) from the leaderboard: they have "
        f"stored results but are no longer registered in "
        f"leaderboard.models.MODELS, so the benchmark can no longer run "
        f"them ({', '.join(orphans)}). Their results remain under "
        "data/out/results/; re-register a model to bring it back.",
        stacklevel=3,
    )
    return exploded_df[~exploded_df["model"].isin(orphans)].reset_index(
        drop=True
    )


def _report_code_provenance(merged: dict[tuple[str, str], dict]) -> None:
    """Print the distinct (git_commit, code tree) the board's results ran
    on, and warn when they span more than one code tree.
    Counted before deregistered models are dropped.
    """
    if not merged:
        return
    lines, n_trees = code_provenance_summary({
        pair: entry.get("metrics") or {} for pair, entry in merged.items()
    })
    print("Code behind the board's results: " + "\n".join(lines))
    if n_trees > 1:
        warnings.warn(
            f"the board's results ran on {n_trees} different code trees, so "
            "they do not all come from the same code (listed above).",
            stacklevel=3,
        )


def merge_sources(
    live: dict[tuple[str, str], dict], committed: dict[tuple[str, str], dict]
) -> dict[tuple[str, str], dict]:
    """Where a pair exists in both sources (the run outputs, `live`, and
    the committed results), the later `run_timestamp` wins -- ties
    (identical timestamps) keep the run output.
    """
    merged = dict(live)
    for key, committed_entry in committed.items():
        live_entry = merged.get(key)
        if (
            live_entry is None
            or committed_entry["run_timestamp"] > live_entry["run_timestamp"]
        ):
            merged[key] = committed_entry
    return merged


def build_exploded_rows(
    merged: dict[tuple[str, str], dict], config_helper: MasterConfigHelper
) -> list[dict]:
    """One row per (model, dataset) as `explode_pair_metrics` writes it,
    an external test set getting its own row, tagged with its entry's
    `source` (`published` for a committed result, `live` for a run output).

    A pair whose dataset is not in `leaderboard.datasets.DATASETS` is
    skipped with a message, since `MasterConfigHelper` has no config for
    it (KeyError): a results directory left under a dataset's former
    name, for instance.
    """
    rows = []
    for (model, dataset), entry in merged.items():
        if dataset not in DATASETS:
            print(f"Skipping unregistered dataset {dataset!r} ({model})")
            continue
        exploded = explode_pair_metrics(
            model, dataset, entry["metrics"], config_helper
        )
        for row in exploded:
            row["source"] = entry["source"]
            row["run_timestamp"] = entry.get("run_timestamp")
            if entry.get("source_file"):
                row["source_file"] = entry["source_file"]
            rows.append(row)
    return rows


def compute_task_type_rankings(exploded_df: pd.DataFrame) -> list[dict]:
    """Each model's average rank within each task type, for
    `rankings.json`: one {"model", "task_type", "average_rank"} per ranked
    model and type, the rank to 2 decimals.

    The overall rule (`leaderboard_pivot`, then `rank_complete_models`)
    over one task type's columns at a time: the datasets
    in the frame whose `TASK_TYPE` is that type, the external test sets
    among them ranked with the same weight as the trained datasets, as in
    the overall rank, and, unlike the overall rank, not restricted to
    `registry.DATASETS`. Only models with a result on every one of those
    columns are ranked, against each other; an incomplete model is left
    out of that type's ranking, not scored over fewer datasets.
    """
    rankings = []
    datasets_present = exploded_df["dataset"].unique()
    task_types = sorted({
        TASK_TYPE[d] for d in datasets_present if d in TASK_TYPE
    })

    for task_type in task_types:
        datasets_in_type = [
            d for d in datasets_present if TASK_TYPE.get(d) == task_type
        ]
        subset = exploded_df[exploded_df["dataset"].isin(datasets_in_type)]
        pivot, mode_by_dataset = leaderboard_pivot(subset)
        ranking = rank_complete_models(pivot, mode_by_dataset)
        for model, rank_value in ranking.average_rank.items():
            rankings.append({
                "model": model,
                "task_type": task_type,
                "average_rank": round(float(rank_value), 2),
            })
    return rankings


def _champion_for_dataset(
    pivot: pd.DataFrame, mode_by_dataset: pd.Series, dataset: str
) -> str | None:
    """The model with the best primary-metric value for one dataset
    column, direction-aware via mode_by_dataset ("min" or "max"). None if
    every model is missing a value for this dataset.
    """
    series = pivot[dataset].dropna()
    if series.empty:
        return None
    ascending = mode_by_dataset.get(dataset) == "min"
    return series.idxmin() if ascending else series.idxmax()


def _dataset_grouping(
    datasets_covered: list[str], config_helper: MasterConfigHelper
) -> tuple[list[str], dict[str, str]]:
    """The board's column order, which the page sorts by (`groupOrder`),
    and each external test set's primary: (ordered dataset names,
    {external_dataset: source_primary}).

    Task types alphabetically; within a type, each primary (a dataset in
    `leaderboard.registry.DATASETS`), alphabetically, followed by its
    external test sets in `MasterConfigHelper.external_test_keys` order.
    An external already placed is skipped, so one declared by two
    primaries is claimed once, by the first. Anything left unclaimed in a
    type is appended alphabetically.
    """
    task_types = sorted({TASK_TYPE.get(d, "Unknown") for d in datasets_covered})
    covered_set = set(datasets_covered)
    placed: list[str] = []
    seen: set[str] = set()
    source_by_external: dict[str, str] = {}

    for task_type in task_types:
        datasets_in_type = [
            d
            for d in datasets_covered
            if TASK_TYPE.get(d, "Unknown") == task_type
        ]
        primaries_in_type = sorted(
            d for d in datasets_in_type if d in registry.DATASETS
        )
        for primary in primaries_in_type:
            if primary not in seen:
                placed.append(primary)
                seen.add(primary)
            for external in config_helper.external_test_keys(primary):
                if external in covered_set and external not in seen:
                    placed.append(external)
                    seen.add(external)
                    source_by_external[external] = primary
        leftover = sorted(d for d in datasets_in_type if d not in seen)
        placed.extend(leftover)

    return placed, source_by_external


def build_leaderboard_data(
    repo_root: Path,
    run_outputs: Path | None,
    allow_old_protocol: bool = False,
    *,
    allow_unattributed: bool = False,
    allow_unattributed_live: bool = False,
) -> dict:
    """The board's data from the committed results
    (`committed_results_dir(repo_root)`) and, when `run_outputs` is
    given, the run outputs under it (`main` passes None unless
    `--include-live-results`; see `scan_run_outputs`).
    `allow_unattributed_live` admits the run outputs' unattributed runs
    (a local run, which has no frozen copy) and leaves the committed
    results' filter as it is.

    Returns `generated_at`, `overview` (counts), the `models`, `datasets`,
    `results` and `task_type_rankings` rows that `to_frontend_json`
    reshapes.
    """
    config_helper = MasterConfigHelper(repo_root)
    live = (
        {}
        if run_outputs is None
        else scan_run_outputs(
            run_outputs,
            allow_old_protocol,
            allow_unattributed or allow_unattributed_live,
            repo_root=repo_root,
        )
    )
    committed = scan_committed_results(
        committed_results_dir(repo_root),
        allow_old_protocol,
        allow_unattributed,
        repo_root=repo_root,
    )
    merged = merge_sources(live, committed)
    _report_code_provenance(merged)
    rows = build_exploded_rows(merged, config_helper)
    exploded_df = pd.DataFrame(rows)

    if exploded_df.empty:
        return {
            "generated_at": pd.Timestamp.utcnow().isoformat(),
            "overview": {
                "models_evaluated": 0,
                "datasets_covered": 0,
                "task_types": 0,
                "result_pairs": 0,
            },
            "models": [],
            "datasets": [],
            "results": [],
            "task_type_rankings": [],
        }

    # Datasets and models are discovered from disk: a model the benchmark
    # can no longer run is dropped rather than ranked, its results kept.
    exploded_df = _drop_deregistered_models(exploded_df)
    # ...and from `rows`, which the `results` payload is built from: the
    # page builds its matrix from `results.json` and gates its robustness
    # table on the model ids in it. One filter, both consumers.
    _kept = set(exploded_df["model"])
    rows = [r for r in rows if r["model"] in _kept]

    pivot, mode_by_dataset = leaderboard_pivot(exploded_df)
    datasets_covered = sorted(exploded_df["dataset"].unique())
    ordered_dataset_names, source_by_external = _dataset_grouping(
        datasets_covered, config_helper
    )
    # The page's rule: the trained datasets and the external test sets are
    # ranked together, each column with the same weight. An external test
    # set is scored by the heads its primary trained and counts once, like
    # any other column; the datasets payload keeps its `is_external` flag
    # (the page's `ext` tag). The full pivot is kept for per-dataset
    # champions and the datasets payload.
    #
    # The ranked columns are the CURRENT declared matrix (`registry.DATASETS`
    # and the external test sets its datasets declare, `source_by_external`),
    # not every column with a stored result: that would un-rank a model for
    # not having run a dataset taken off the matrix, and make the gate
    # non-monotone, one model running one new dataset adding a column and
    # un-ranking everyone else.
    required_datasets = sorted(
        d
        for d in pivot.columns
        if d in registry.DATASETS or d in source_by_external
    )
    coverage = pivot[required_datasets].notna().sum(axis=1)
    datasets_total = len(required_datasets)
    # Strict completion: only models with a result on
    # every ranked column are ranked and scored, over the complete models
    # alone, ties sharing the average rank, as the page and the paper do.
    # A partial model enters no one's rank or composite; it stays listed,
    # with datasets_evaluated/datasets_total, until its results land.
    ranking = rank_complete_models(pivot[required_datasets], mode_by_dataset)

    ranked = set(ranking.complete)
    unranked = [m for m in pivot.index if m not in ranked]

    access = model_access()
    models = []
    for model in [*ranking.average_rank.index, *unranked]:
        rank_value = ranking.average_rank.get(model, float("nan"))
        composite_value = ranking.composite.get(model)
        models.append({
            "model": model,
            "average_rank": (
                None if pd.isna(rank_value) else round(float(rank_value), 2)
            ),
            "access": access.get(model),
            "known_issue": KNOWN_ISSUES_BY_MODEL.get(model),
            # Composite score to 4 decimals; ranks keep 2.
            "composite_score": (
                None
                if composite_value is None or pd.isna(composite_value)
                else round(float(composite_value), 4)
            ),
            "datasets_evaluated": int(coverage.get(model, 0)),
            "datasets_total": datasets_total,
        })
    models.sort(
        key=lambda m: (
            m["average_rank"] is None,
            m["average_rank"] if m["average_rank"] is not None else 0.0,
        )
    )

    group_order = {d: i for i, d in enumerate(ordered_dataset_names)}
    # A column that mixes primary metrics is not rankable; the site data
    # carries that fact rather than a build-time warning. `mixed_metrics`
    # is {metric: [models]} for an affected dataset and None otherwise, so
    # a consumer can mark the column and name the arm to re-run.
    mixed_by_dataset = detect_mixed_primary_metrics(exploded_df)

    datasets = [
        {
            "dataset": d,
            "task_type": TASK_TYPE.get(d),
            "known_issue": KNOWN_ISSUES_BY_DATASET.get(d),
            "champion_model": _champion_for_dataset(pivot, mode_by_dataset, d),
            "is_external": d in source_by_external,
            "source_dataset": source_by_external.get(d),
            "primary_metric_mode": mode_by_dataset.get(d),
            "mixed_metrics": mixed_by_dataset.get(d),
            "group_order": group_order[d],
        }
        for d in datasets_covered
    ]

    results = [
        {
            "model": row["model"],
            "dataset": row["dataset"],
            "source": row["source"],
            "run_timestamp": row["run_timestamp"],
            **(
                {"source_file": row["source_file"]}
                if row.get("source_file")
                else {}
            ),
            "primary_metric_name": row["primary_metric_name"],
            # A NaN value (null in final_results.json, see
            # `explode_pair_metrics`) goes out as null, the missing cell an
            # absent metric already is: a bare NaN is not JSON, and
            # `docs/leaderboard/build_page.py` cannot rank it.
            "primary_metric_value": (
                None
                if pd.isna(row["primary_metric_value"])
                else row["primary_metric_value"]
            ),
            # Scalars only: final_results.json also carries
            # `per_model_metrics` and `predictions` as lists, on which
            # `pd.notna` returns an array whose truth value raises, and
            # neither belongs in the payload.
            "metrics": {
                k: v
                for k, v in row.items()
                if k not in _ROW_META_KEYS
                and not isinstance(v, (list, tuple, dict))
                and pd.notna(v)
            },
        }
        for row in rows
    ]

    task_type_rankings = compute_task_type_rankings(exploded_df)

    return {
        "generated_at": pd.Timestamp.utcnow().isoformat(),
        "overview": {
            "models_evaluated": len(models),
            "datasets_covered": len(datasets),
            "task_types": len({
                d["task_type"] for d in datasets if d["task_type"]
            }),
            "result_pairs": len(results),
        },
        "models": models,
        "datasets": datasets,
        "results": results,
        "task_type_rankings": task_type_rankings,
    }


def to_frontend_json(data: dict) -> dict[str, list[dict]]:
    """`build_leaderboard_data`'s rows in camelCase, one list per
    `docs/leaderboard/data/` file: `models`, `datasets`, `results` and `rankings`
    (from `task_type_rankings`), each in input order. The page
    (`docs/leaderboard/build_page.py`) reads the first three.
    """
    models = [
        {
            "id": m["model"],
            "name": m["model"],
            "averageRank": m["average_rank"],
            "accessTier": m["access"],
            "knownIssue": m["known_issue"],
            "compositeScore": m["composite_score"],
            "datasetsEvaluated": m["datasets_evaluated"],
            "datasetsTotal": m["datasets_total"],
        }
        for m in data["models"]
    ]
    datasets = [
        {
            "id": d["dataset"],
            "name": d["dataset"],
            "taskType": d["task_type"],
            "knownIssue": d["known_issue"],
            "championModelId": d["champion_model"],
            "isExternal": d["is_external"],
            "sourceDataset": d["source_dataset"],
            "primaryMetricMode": d["primary_metric_mode"],
            # `.get`: informational metadata, absent on hand-built dicts.
            "mixedMetrics": d.get("mixed_metrics"),
            "groupOrder": d["group_order"],
        }
        for d in data["datasets"]
    ]
    results = [
        {
            "modelId": r["model"],
            "datasetId": r["dataset"],
            "source": r["source"],
            **(
                {"sourceFile": r["source_file"]} if r.get("source_file") else {}
            ),
            **(
                {"runTimestamp": r["run_timestamp"]}
                if r.get("run_timestamp")
                else {}
            ),
            "primaryMetricName": r["primary_metric_name"],
            "value": r["primary_metric_value"],
            "metrics": r["metrics"],
        }
        for r in data["results"]
    ]
    rankings = [
        {
            "modelId": r["model"],
            "taskType": r["task_type"],
            "averageRank": r["average_rank"],
        }
        for r in data["task_type_rankings"]
    ]
    return {
        "models": models,
        "datasets": datasets,
        "results": results,
        "rankings": rankings,
    }


def write_frontend_data(data: dict, frontend_data_dir: Path) -> None:
    """Write `to_frontend_json(data)`'s four collections to
    `<frontend_data_dir>/{models,datasets,results,rankings}.json`.
    """
    frontend_data_dir.mkdir(parents=True, exist_ok=True)
    for name, payload in to_frontend_json(data).items():
        (frontend_data_dir / f"{name}.json").write_text(
            json.dumps(payload, indent=2)
        )


def main(argv: list[str] | None = None) -> None:
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--allow-old-protocol",
        action="store_true",
        help=(
            "Also show results run under another protocol than "
            "sepia.logging.PROTOCOL_VERSION. Without it, such pairs are "
            "left out."
        ),
    )
    parser.add_argument(
        "--allow-unattributed",
        action="store_true",
        help=(
            "Also show current-protocol results that did not run from a "
            "frozen copy (frozen_code_dir) of a clean (git_dirty false), "
            "known commit (git_commit). Without it, such pairs are left out."
        ),
    )
    parser.add_argument(
        "--include-live-results",
        action="store_true",
        help=(
            "Also read the run outputs, $OUTPUT_DIR/results (an exported "
            "OUTPUT_DIR, else .env's, else <repo>/data/out), "
            "where a later run replaces the "
            "pushed one -- including runs never pushed, whose predictions "
            "were never copied. Default: the committed data/out/results/ "
            "only."
        ),
    )
    parser.add_argument(
        "--allow-unattributed-live",
        action="store_true",
        help=(
            "With --include-live-results: also show the live tree's "
            "current-protocol runs that did not run from a frozen copy "
            "(a local run). The committed results keep the attribution "
            "filter; --allow-unattributed relaxes both."
        ),
    )
    args = parser.parse_args(argv)
    if args.allow_unattributed_live and not args.include_live_results:
        parser.error(
            "--allow-unattributed-live reads the live tree: add "
            "--include-live-results"
        )
    # The run outputs are opt-in: their later runs would
    # replace the pushed results of their pairs.
    run_outputs = None
    if args.include_live_results:
        # The benchmark's own rule (`sepia.utils.resolve_output_dir`).
        run_outputs = run_outputs_dir(REPO_ROOT)
        print(f"Also reading the run outputs under {run_outputs}.")
    data = build_leaderboard_data(
        REPO_ROOT,
        run_outputs,
        allow_old_protocol=args.allow_old_protocol,
        allow_unattributed=args.allow_unattributed,
        allow_unattributed_live=args.allow_unattributed_live,
    )

    frontend_data_dir = REPO_ROOT / "docs" / "leaderboard" / "data"
    write_frontend_data(data, frontend_data_dir)
    print(
        f"Wrote {frontend_data_dir} "
        f"({len(data['results'])} result rows, {len(data['models'])} models)."
    )


if __name__ == "__main__":
    main()
