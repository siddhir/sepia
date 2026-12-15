"""Export leaderboard test-set intervals from per-column bootstrap reports."""

import argparse
import csv
import hashlib
import io
import json
import math
from pathlib import Path

FIELDS = (
    "dataset",
    "model",
    "metric",
    "score",
    "low",
    "high",
    "unit",
    "n_units",
    "unit_verified",
    "draws",
    "defined_draws",
    "run_timestamp",
)


def validate_report(report, *, column, settings, index_entry):
    """Check that the indexed report reproduces the score and accounts for each draw."""
    models = report["models"]
    if (
        index_entry["status"] != "reported"
        or index_entry["n_models"] != len(models)
        or index_entry["runs"]
        != {m: r["run_timestamp"] for m, r in models.items()}
        or report["column"] != column
        or report["reproduces_stored_values"] is not True
        or report["n_boot"] != settings["n_boot"]
        or report["seed"] != settings["seed"]
    ):
        raise ValueError(
            f"{column}: inconsistent bootstrap report or run identity"
        )
    options = report.get("input_options", index_entry.get("input_options", {}))
    if options:
        for key in (
            "allow_old_protocol",
            "allow_unattributed",
            "allow_incomplete",
            "skip_missing",
        ):
            if options.get(key) is not False:
                raise ValueError(
                    f"{column}: official export requires {key}=False"
                )
    elif index_entry.get("input_options_status") != "not_recorded_in_source":
        raise ValueError(f"{column}: input-option provenance must be explicit")

    for model, cell in models.items():
        defined, omitted = cell["n_replicates"], cell["n_undefined"]
        low, high = cell["ci_low_percentile"], cell["ci_high_percentile"]
        if (
            not cell["run_timestamp"]
            or not (
                0 < defined <= report["n_boot"]
                and defined + omitted == report["n_boot"]
            )
            or not (math.isfinite(low) and math.isfinite(high) and low <= high)
            or not math.isfinite(cell["value"])
        ):
            raise ValueError(
                f"{column}/{model}: invalid bounds or replicate count"
            )
        recomputed = cell.get("recomputed_value")
        if recomputed is not None:
            if not math.isclose(
                recomputed, cell["value"], abs_tol=1e-9, rel_tol=0
            ):
                raise ValueError(
                    f"{column}/{model}: recomputation disagrees with stored score"
                )
        elif (
            index_entry.get("point_replay_status")
            != "verified_against_source_predictions"
        ):
            raise ValueError(
                f"{column}/{model}: report lacks a recomputed point value"
            )


def read_reports(directory, datasets):
    """The reports of `directory` for the columns in `datasets`, each
    checked against the SHA-256 its `index.json` records.
    """
    index = json.loads((directory / "index.json").read_text())
    if index["complete"] is not True:
        raise ValueError(f"Incomplete report index in {directory}")
    reports = {}
    for column, entry in sorted(index["columns"].items()):
        if column not in datasets:
            continue
        if Path(column).name != column:
            raise ValueError(f"Invalid column identifier: {column}")
        content = (directory / f"{column}.json").read_bytes()
        if hashlib.sha256(content).hexdigest() != entry.get("report_sha256"):
            raise ValueError(f"{column}: missing or mismatched report checksum")
        report = json.loads(content)
        validate_report(
            report,
            column=column,
            settings=index["settings"],
            index_entry=entry,
        )
        reports[column] = report
    return reports


def read_interval_ledger(
    path: Path, scores: dict
) -> dict[tuple[str, str], tuple]:
    """Read a checksum-bound interval ledger: the published intervals of
    the columns that no report directory supplies.

    Each row is checked against the displayed point, metric and exact run
    timestamp. The sidecar `index.json` binds the rows to the ledger's
    SHA-256, its row count and the models and datasets it covers.
    """
    manifest_path = path.with_name("index.json")
    manifest = json.loads(manifest_path.read_text())
    content = path.read_bytes()
    if (
        manifest.get("schema_version") != 1
        or manifest.get("ledger_file") != path.name
        or hashlib.sha256(content).hexdigest() != manifest.get("ledger_sha256")
    ):
        raise ValueError(f"Interval ledger checksum mismatch: {path}")
    rows = list(csv.DictReader(content.decode().splitlines()))
    if len(rows) != manifest.get("row_count"):
        raise ValueError(f"Interval ledger row count mismatch: {path}")
    model_ids = set(manifest["models"])
    dataset_ids = set(manifest["datasets"])
    expected = {
        (dataset, model) for dataset in dataset_ids for model in model_ids
    }
    entries = {}
    for row in rows:
        key = (row["dataset"], row["model"])
        if key in entries or key not in expected or key not in scores:
            raise ValueError(
                f"Unexpected or duplicate interval ledger row: {key}"
            )
        metric, score, timestamp = scores[key]
        if (
            row["metric"] != metric
            or not math.isclose(
                float(row["score"]), score, abs_tol=0, rel_tol=0
            )
            or (timestamp and row["run_timestamp"] != timestamp)
        ):
            raise ValueError(f"Interval ledger row is stale for {key}")
        entries[key] = tuple(row[field] for field in FIELDS)
    if set(entries) != expected:
        raise ValueError(
            f"Interval ledger does not cover its declared selection: "
            f"missing {len(expected - set(entries))} rows"
        )
    return entries


def export(
    data_dir: Path,
    report_dirs: list[Path],
    *,
    interval_ledger: Path | None = None,
    allow_missing: bool = False,
    merge_existing: bool = False,
    check: bool = False,
) -> None:
    """Write `<data_dir>/test_intervals.csv`: the percentile bounds of each
    displayed score in `results.json`, from the bootstrap reports of
    `report_dirs` and, for the other columns, `interval_ledger`.

    A bound is taken only from the report of the displayed run, with the
    displayed metric and point score; a report of another run is an error
    (skipped under `allow_missing`), as is a displayed score without a bound.
    """
    results = json.loads((data_dir / "results.json").read_text())
    scores = {
        (r["datasetId"], r["modelId"]): (
            r["primaryMetricName"],
            r["value"],
            r.get("runTimestamp"),
        )
        for r in results
        if r["value"] is not None
    }
    entries: dict[tuple[str, str], tuple] = {}
    requested_datasets: set[str] = set()
    datasets = {d for d, _ in scores}
    if interval_ledger is not None:
        entries.update(read_interval_ledger(interval_ledger, scores))
    for directory in report_dirs:
        reports = read_reports(directory, datasets)
        requested_datasets.update(reports)
        for dataset, report in reports.items():
            for model, cell in report["models"].items():
                key = (dataset, model)
                if key not in scores:
                    continue
                metric, value, timestamp = scores[key]
                if timestamp and timestamp != cell["run_timestamp"]:
                    if allow_missing:
                        continue
                    raise ValueError(
                        f"Report belongs to a different run for {key}"
                    )
                if (metric, value) != (report["metric"], cell["value"]):
                    raise ValueError(
                        f"Report disagrees with leaderboard value for {key}"
                    )
                low, high = (
                    cell["ci_low_percentile"],
                    cell["ci_high_percentile"],
                )
                entry = (
                    dataset,
                    model,
                    report["metric"],
                    cell["value"],
                    low,
                    high,
                    report["unit"],
                    report["n_units"],
                    int(report["unit_verified"]),
                    report["n_boot"],
                    cell["n_replicates"],
                    cell["run_timestamp"],
                )
                if key in entries and entries[key] != entry:
                    raise ValueError(f"Conflicting reports for {key}")
                entries[key] = entry
    required_scores = scores
    if merge_existing:
        existing_path = data_dir / "test_intervals.csv"
        if not existing_path.is_file():
            raise ValueError(
                "--merge-existing requires an existing interval CSV"
            )
        for row in csv.DictReader(existing_path.read_text().splitlines()):
            key = (row["dataset"], row["model"])
            if row["dataset"] in requested_datasets:
                continue
            if key not in scores:
                raise ValueError(
                    f"Existing interval has no current score for {key}"
                )
            metric, value, timestamp = scores[key]
            if (
                row["metric"] != metric
                or not math.isclose(
                    float(row["score"]), value, abs_tol=0, rel_tol=0
                )
                or (timestamp and row["run_timestamp"] != timestamp)
            ):
                raise ValueError(f"Existing interval is stale for {key}")
            if key in entries:
                raise ValueError(f"Duplicate existing interval for {key}")
            entries[key] = tuple(row[field] for field in FIELDS)
    missing = required_scores.keys() - entries.keys()
    if missing and not allow_missing:
        raise ValueError(
            f"Missing intervals for {len(missing)} cells, including {min(missing)}"
        )
    output = io.StringIO(newline="")
    writer = csv.writer(output, lineterminator="\n")
    writer.writerow(FIELDS)
    writer.writerows(entries[k] for k in sorted(entries))
    content = output.getvalue().encode()
    if any(not ts for _, _, ts in scores.values()):
        raise ValueError(
            "Unidentified result runs: rebuild leaderboard data before exporting intervals"
        )
    output_path = data_dir / "test_intervals.csv"
    if check:
        if not output_path.is_file() or output_path.read_bytes() != content:
            raise ValueError(
                f"{output_path} does not match the requested interval inputs"
            )
        print(f"Intervals match: {output_path}")
        return
    output_path.write_bytes(content)
    if missing:
        print(f"{len(missing)} scores have no matching bootstrap interval.")


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reports", type=Path, nargs="+")
    parser.add_argument(
        "--data-dir", type=Path, default=Path(__file__).parent / "data"
    )
    parser.add_argument(
        "--allow-missing",
        action="store_true",
        help="Omit cells without a report for the displayed run.",
    )
    parser.add_argument(
        "--interval-ledger",
        type=Path,
        help=(
            "Checksum-bound intervals for the columns without a report "
            "directory; every row is matched to the current metric, score "
            "and run."
        ),
    )
    parser.add_argument(
        "--merge-existing",
        action="store_true",
        help=(
            "Replace intervals only for columns with reports supplied; "
            "preserve other existing intervals after validating their point "
            "scores and run timestamps against results.json."
        ),
    )
    parser.add_argument(
        "--check",
        action="store_true",
        help="Verify the generated intervals match the existing CSV without writing.",
    )
    args = parser.parse_args(argv)
    export(
        args.data_dir,
        args.reports,
        interval_ledger=args.interval_ledger,
        allow_missing=args.allow_missing,
        merge_existing=args.merge_existing,
        check=args.check,
    )


if __name__ == "__main__":
    main()
