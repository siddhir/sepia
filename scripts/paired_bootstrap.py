r"""Test-set bootstrap intervals and paired model comparisons for one column.

Usage (from the repo root, with the pairs' predictions copied under
`results_predictions/`; see `scripts/predictions_record.py`)::

    uv run --no-sync python scripts/paired_bootstrap.py hancock
    uv run --no-sync python scripts/paired_bootstrap.py her2match \\
        --models uni2h virchow2 --pair uni2h virchow2
    uv run --no-sync python scripts/paired_bootstrap.py cish --all-pairs \\
        --json cish_bootstrap.json
    # Every board column, all pairs, into results_bootstrap/ (`make bootstrap`):
    uv run --no-sync python scripts/paired_bootstrap.py --all-columns

For each model: the column's headline value and its test-set bootstrap
interval -- percentile (95%), or value +- t(units - 1) x bootstrap SD on a
column with fewer than 20 units, which then prints a reliability warning
beside the unit count. For each pair: the difference, a
95% interval and a two-sided p-value that count both the test sampling
(the paired bootstrap: the same resampled units for both models) and the
training randomness of each model's heads. No test-only
interval or p-value is reported: it held the trained heads fixed and its p
could not go below 2/(B+1). `--all-pairs` compares
every pair and adds Benjamini-Hochberg adjusted p-values (`p_bh`, false-
discovery rate, over this column's pairs only): the exploratory who-beats-
whom comparison family; the confirmatory comparisons with a column's best
are corrected by the site (`docs.leaderboard.significance`). 2,000
replicates with a fixed seed by default. The resampled unit is the
column's independent unit (`sepia.analysis.units`), printed beside every
number with the number of units.

Reads the results the board would (`leaderboard.ranking.
result_exclusion_reason`; `--allow-old-protocol`, `--allow-unattributed`)
and refuses a column whose results mix protocol versions.
A model with a result but no predictions copy, or an excluded result, is
refused by name; `--skip-missing` leaves it out and says so. Refuses, before
reporting anything, when a model's predictions copy is not the one its
pushed result names (`check_predictions_match_result`), or
when the stored predictions do not give back the stored value without
resampling (`sepia.analysis.bootstrap.check_reproduces`). See
`sepia/analysis/bootstrap.py` for what one replicate recomputes and what the
paired p-value covers.

`--all-columns` runs every board column with `--all-pairs` and writes
`<column>.json` and `<column>.txt` (the table) per column into `--out-dir`
(default `results_bootstrap/`, gitignored), plus `index.json`: when it ran,
the settings, the checkout's commit and code tree, and per column its
status, unit, the run each model's result comes from and the number of
pairs significant after Benjamini-Hochberg. A refused or failed column is
listed there with its reason, the other columns still run, and the exit
code is 2. The run is
written to `<out-dir>.partial` and replaces `--out-dir` only once every
column has been tried, so the directory never mixes two runs.
"""

from __future__ import annotations

import argparse
import inspect
import itertools
import json
import math
import sys

from sepia.analysis.bootstrap import (
    DEFAULT_LEVEL,
    DEFAULT_N_BOOT,
    DEFAULT_SEED,
    FEW_UNITS,
    ModelBlock,
    ReproductionError,
    Resampler,
    UnscorableError,
    check_reproduces,
    load_block,
    model_summary,
    paired_difference,
)
from sepia.analysis.multiplicity import benjamini_hochberg
from sepia.analysis.units import UnitRecipe, unit_map_recipe, unit_recipe
from sepia.logging import _json_safe
from sepia.utils import Path, committed_results_dir

REPO_ROOT = Path(__file__).resolve().parents[1]

#: The false-discovery rate for exploratory pairwise comparisons.
FDR_Q = 0.05

#: Where `--all-columns` writes its reports. Gitignored, like the
#: results_predictions/ it reads.
DEFAULT_OUT_DIR = REPO_ROOT / "results_bootstrap"

#: The committed results the board reads, data/out/results/: never the run
#: outputs under OUTPUT_DIR, whose predictions were not copied.
DEFAULT_RESULTS_ROOT = committed_results_dir(REPO_ROOT)


class BootstrapRefusedError(RuntimeError):
    """Nothing is reported: the inputs cannot support the bootstrap."""


def _helper(repo_root: Path):
    from leaderboard.ranking import MasterConfigHelper

    return MasterConfigHelper(repo_root)


def resolve_column(column: str, helper) -> tuple[str, str]:
    """`(results dataset, test block split)` of a board column.

    An external test set (her2match, deepliif_bc_256_20X) lives in
    its source dataset's result as the `test_<column>` block; a dataset
    with external test sets reports its own test set as `internal_test`;
    any other as `test`.
    """
    from leaderboard.registry import DATASETS

    for dataset in DATASETS:
        if column in helper.external_test_keys(dataset):
            return dataset, f"test_{column}"
    if column not in DATASETS:
        raise BootstrapRefusedError(f"{column!r} is not a column of the board.")
    return column, (
        "internal_test" if helper.external_test_keys(column) else "test"
    )


def board_columns(helper) -> list[str]:
    """Every column of the board: each dataset of `DATASETS`, followed by
    its external test sets.
    """
    from leaderboard.registry import DATASETS

    columns: list[str] = []
    for dataset in DATASETS:
        columns += [dataset, *helper.external_test_keys(dataset)]
    return columns


def headline_metric(
    column: str, dataset: str, model: str, metrics: dict, helper
) -> str:
    """The column's metric as the leaderboard resolves it for this result
    (`leaderboard.ranking.explode_pair_metrics`).
    """
    from leaderboard.ranking import explode_pair_metrics

    rows = explode_pair_metrics(model, dataset, metrics, helper)
    for row in rows:
        if row["dataset"] == column:
            return row["primary_metric_name"]
    raise BootstrapRefusedError(f"{dataset}/{model}: no {column!r} row.")


def _discover_models(dataset: str, results_root: Path) -> list[str]:
    """Models with pushed results, including those without predictions.

    Refuse or skip missing predictions by name; silently dropping a model
    would also change the comparison family.
    """
    root = results_root / dataset
    if not root.is_dir():
        return []
    return sorted(
        d.name
        for d in root.iterdir()
        if d.is_dir() and (d / "final_results.json").is_file()
    )


def exclusion_reason(
    metrics: dict, allow_old_protocol: bool, allow_unattributed: bool
) -> str | None:
    """Apply the board's result filter to the pushed run payload.

    Pass `allow_unattributed` only when the filter supports it, for
    compatibility with versions predating the attribution check.
    """
    from leaderboard.ranking import result_exclusion_reason

    kwargs = {"allow_old_protocol": allow_old_protocol}
    if (
        "allow_unattributed"
        in inspect.signature(result_exclusion_reason).parameters
    ):
        kwargs["allow_unattributed"] = allow_unattributed
    return result_exclusion_reason(metrics, **kwargs)


def _protocol_version(metrics: dict):
    return (metrics.get("provenance") or {}).get("protocol_version")


def load_models(
    column: str,
    models: list[str] | None,
    results_root: Path,
    predictions_root: Path,
    allow_incomplete: bool = False,
    repo_root: Path = REPO_ROOT,
    allow_old_protocol: bool = False,
    allow_unattributed: bool = False,
    skip_missing: bool = False,
) -> tuple[
    str, str, str, dict[str, ModelBlock], dict[str, dict], dict[str, str]
]:
    """Check, load and self-check every model's block of `column`.

    Also returns the models left out under `skip_missing`, with why.
    """
    from scripts.predictions_record import (
        PredictionsMismatchError,
        check_predictions_match_result,
    )

    helper = _helper(repo_root)
    dataset, split = resolve_column(column, helper)
    models = models or _discover_models(dataset, results_root)
    if not models:
        raise BootstrapRefusedError(
            f"no model has a result under {results_root / dataset}."
        )

    problems: list[str] = []
    unavailable: dict[str, str] = {}
    blocks: dict[str, ModelBlock] = {}
    records: dict[str, dict] = {}
    protocols: dict[str, object] = {}
    metric: str | None = None
    for model in models:
        result_path = results_root / dataset / model / "final_results.json"
        predictions_dir = predictions_root / dataset / model
        if not result_path.is_file():
            problems.append(f"{model}: no result at {result_path}.")
            continue
        payload = json.loads(result_path.read_text())
        metrics = payload["metrics"]
        reason = exclusion_reason(
            metrics, allow_old_protocol, allow_unattributed
        )
        if reason is not None:
            unavailable[model] = f"result excluded from the board: {reason}"
            continue
        if not predictions_dir.is_dir():
            unavailable[model] = (
                f"no predictions copy at {predictions_dir} "
                "(scripts/copy_run.py)"
            )
            continue
        try:
            check_predictions_match_result(
                result_path, predictions_dir, allow_incomplete=allow_incomplete
            )
        except PredictionsMismatchError as e:
            problems.append(str(e))
            continue
        model_metric = headline_metric(column, dataset, model, metrics, helper)
        if metric is not None and model_metric != metric:
            problems.append(
                f"{model}: headline metric {model_metric!r}, others {metric!r}"
            )
            continue
        metric = model_metric
        try:
            block = load_block(model, predictions_dir, metrics, split, metric)
            check_reproduces(block)
        except (UnscorableError, ReproductionError, ValueError) as e:
            problems.append(str(e))
            continue
        blocks[model] = block
        protocols[model] = _protocol_version(metrics)
        records[model] = {
            "run_timestamp": payload.get("run_timestamp"),
            "protocol_version": protocols[model],
            "n_heads": len(block.heads),
        }
    if unavailable and not skip_missing:
        problems += [f"{m}: {why}" for m, why in unavailable.items()]
        problems.append(
            "--skip-missing leaves the models above out of the comparison."
        )
    # Possible only under --allow-old-protocol: never compare across a
    # protocol change (`sepia.logging.PROTOCOL_VERSION`).
    if len({repr(v) for v in protocols.values()}) > 1:
        by_version: dict[str, list[str]] = {}
        for model, version in protocols.items():
            by_version.setdefault(repr(version), []).append(model)
        problems.append(
            "the results mix protocol versions: "
            + "; ".join(f"{v}: {', '.join(ms)}" for v, ms in by_version.items())
        )
    if problems:
        raise BootstrapRefusedError(
            f"refusing to report {column}: \n  - " + "\n  - ".join(problems)
        )
    if not blocks:
        raise BootstrapRefusedError(
            f"refusing to report {column}: every model was skipped."
        )
    assert metric is not None
    skipped = unavailable if skip_missing else {}
    return dataset, split, metric, blocks, records, skipped


def few_units_warning(n_units: int) -> str | None:
    """Reliability warning printed beside a small unit count."""
    if n_units >= FEW_UNITS:
        return None
    return (
        f"only {n_units} units: model intervals are t-type with "
        f"{n_units - 1} df and still cover a little under 95%; every number "
        f"rests on {n_units} independent draws"
    )


def run(
    column: str,
    models: list[str] | None = None,
    pairs: list[tuple[str, str]] | None = None,
    all_pairs: bool = False,
    results_root: Path = DEFAULT_RESULTS_ROOT,
    predictions_root: Path = REPO_ROOT / "results_predictions",
    n_boot: int = DEFAULT_N_BOOT,
    seed: int = DEFAULT_SEED,
    unit: UnitRecipe | None = None,
    allow_incomplete: bool = False,
    repo_root: Path = REPO_ROOT,
    jobs: int = 1,
    allow_old_protocol: bool = False,
    allow_unattributed: bool = False,
    skip_missing: bool = False,
) -> dict:
    """The full report for `column`, as a JSON-ready dict."""
    dataset, split, metric, blocks, records, skipped = load_models(
        column,
        models,
        Path(results_root),
        Path(predictions_root),
        allow_incomplete=allow_incomplete,
        repo_root=repo_root,
        allow_old_protocol=allow_old_protocol,
        allow_unattributed=allow_unattributed,
        skip_missing=skip_missing,
    )
    unit = unit or unit_recipe(column)
    names = list(blocks)
    try:
        resampler = Resampler(
            [blocks[m] for m in names], unit.unit_of, seed=seed
        )
    except (UnscorableError, ValueError) as e:
        raise BootstrapRefusedError(f"refusing to report {column}: {e}") from e
    if jobs > 1:
        # One model per worker: a model's replicates depend only on the
        # resampler's seed, so the result is the same at any `jobs`.
        from concurrent.futures import ProcessPoolExecutor

        with ProcessPoolExecutor(max_workers=jobs) as pool:
            futures = {
                m: pool.submit(resampler.replicates, blocks[m], n_boot)
                for m in names
            }
            replicates = {m: f.result() for m, f in futures.items()}
    else:
        replicates = {m: resampler.replicates(blocks[m], n_boot) for m in names}
    training = {m: blocks[m].training_variance() for m in names}
    n_units = resampler.n_units

    warnings_out: list[str] = []
    reliability = few_units_warning(n_units)
    # A nested block's pairs take the paired t over its outer folds, which
    # needs no training variance.
    undefined_training = [
        m
        for m in names
        if math.isnan(training[m].variance) and blocks[m].fold_means() is None
    ]
    if undefined_training:
        warnings_out.append(
            "no training variance (a single head per unit) for "
            + ", ".join(undefined_training)
            + ": their pairs have no p_value"
        )
    models_summary = {}
    for m in names:
        summary = model_summary(
            blocks[m].stored_value, replicates[m], n_units=n_units
        )
        models_summary[m] = {
            **summary,
            "se_train": training[m].variance ** 0.5,
            "train_unit": training[m].unit,
            "train_n": training[m].n,
            "train_df": training[m].df,
            **records[m],
        }
    report: dict = {
        "column": column,
        "results_dataset": dataset,
        "split": split,
        "metric": metric,
        "design": blocks[names[0]].design,
        "unit": unit.name,
        "unit_verified": unit.verified,
        "unit_source": unit.source,
        "n_units": n_units,
        "n_samples": resampler.n_samples,
        "few_units": n_units < FEW_UNITS,
        "reliability_warning": reliability,
        "n_boot": n_boot,
        "seed": seed,
        "interval": (
            f"{models_summary[names[0]]['interval_method']}, "
            f"{DEFAULT_LEVEL:.0%}"
        ),
        "pair_test": (
            "Welch t on the stored difference; SE_total^2 = SE_boot(diff)^2 "
            "* K / (K - 1) + V_train(a) + V_train(b), K units; "
            "Welch-Satterthwaite df. On nested columns, the paired t-test "
            "over the outer folds (F - 1 df)"
        ),
        "reproduces_stored_values": True,
        "skipped_models": skipped,
        "models": models_summary,
        "pairs": [],
        "warnings": warnings_out,
    }

    if all_pairs:
        pairs = list(itertools.combinations(names, 2))
    elif not pairs and len(names) == 2:
        pairs = [(names[0], names[1])]
    for a, b in pairs or []:
        missing = [m for m in (a, b) if m not in blocks]
        if missing:
            raise BootstrapRefusedError(
                f"pair {a} vs {b}: {missing} not loaded."
            )
        report["pairs"].append({
            "a": a,
            "b": b,
            **paired_difference(
                blocks[a].stored_value,
                blocks[b].stored_value,
                replicates[a],
                replicates[b],
                training_a=training[a],
                training_b=training[b],
                n_units=n_units,
                # Nested columns: the paired t-test over outer folds.
                fold_means_a=blocks[a].fold_means(),
                fold_means_b=blocks[b].fold_means(),
            ),
        })
    if all_pairs and report["pairs"]:
        # The exploratory comparison family: Benjamini-Hochberg over
        # every pair of the column, on the training-aware p-values;
        # exploratory, a false-discovery rate rather than a family-wise one.
        adjusted = benjamini_hochberg([p["p_value"] for p in report["pairs"]])
        for pair, p_bh in zip(report["pairs"], adjusted, strict=True):
            pair["p_bh"] = p_bh
        report["bh_scope"] = (
            f"the {len(report['pairs'])} pairs of this column only, "
            f"false-discovery rate q = {FDR_Q}; no correction across "
            "columns or across separate runs"
        )
    return report


def _write_json(path: Path, payload: dict) -> None:
    path.write_text(
        json.dumps(_json_safe(payload), indent=2, allow_nan=False) + "\n"
    )


def _column_entry(report: dict) -> dict:
    """What `index.json` says about one reported column."""
    pairs = report["pairs"]
    tested = [p for p in pairs if p.get("p_bh") is not None]
    tested = [p for p in tested if p["p_bh"] == p["p_bh"]]
    return {
        "status": "reported",
        "metric": report["metric"],
        "design": report["design"],
        "unit": report["unit"],
        "unit_verified": report["unit_verified"],
        "n_units": report["n_units"],
        "few_units": report["few_units"],
        "n_models": len(report["models"]),
        "skipped_models": report["skipped_models"],
        "runs": {
            m: row["run_timestamp"] for m, row in report["models"].items()
        },
        "n_pairs": len(pairs),
        # The BH family: pairs with a defined primary p.
        "n_pairs_tested": len(tested),
        "n_pairs_bh_below_q": sum(p["p_bh"] < FDR_Q for p in tested),
        "warnings": report["warnings"],
    }


def checkout_state(repo_root: Path = REPO_ROOT) -> dict:
    """Read this checkout's commit, tracked-file edits and code tree.

    Query git directly: `_capture_git_state` trusts `BENCH_GIT_COMMIT`, which
    may still name a sourced frozen-code checkout, and includes untracked
    files. Read at both ends of a run to detect changes.
    """
    import subprocess

    from sepia.code_identity import code_tree_sha256

    def git(*args: str) -> str | None:
        try:
            done = subprocess.run(
                ["git", "-C", str(repo_root), *args],
                capture_output=True,
                text=True,
                timeout=60,
                check=True,
            )
        except (OSError, subprocess.SubprocessError):
            return None
        return done.stdout.strip()

    status = git("status", "--porcelain", "--untracked-files=no")
    try:
        code_tree: str | None = code_tree_sha256(str(repo_root))
    except Exception:
        code_tree = None
    return {
        "git_commit": git("rev-parse", "HEAD"),
        "git_dirty": None if status is None else bool(status),
        "git_code_tree": code_tree,
    }


def _refusal_line(column: str, error: BaseException) -> str:
    """One stderr line for a refused column; the full reason (one line per
    model) is in index.json.
    """
    first, *more = [line.strip() for line in str(error).splitlines()] or [""]
    more = [line for line in more if line]
    return (
        f"{column}: REFUSED: {first or type(error).__name__}"
        + (f" {more[0]}" if more else "")
        + (f" (+{len(more) - 1} more in index.json)" if more[1:] else "")
    )


def run_all_columns(
    out_dir: Path = DEFAULT_OUT_DIR, repo_root: Path = REPO_ROOT, **kwargs
) -> dict:
    """`run(column, all_pairs=True, **kwargs)` for every `board_columns`
    column; returns what `index.json` holds.

    Build `<out_dir>.partial`, updating `index.json` after each column with
    `complete` false until the end. Replace `out_dir` after trying every
    column: interruptions preserve the last complete run, and refused or
    removed columns cannot retain old reports. Record each
    refusal or error and continue with the remaining columns.
    """
    import datetime
    import shutil

    out_dir = Path(out_dir)
    if out_dir.exists() and any(out_dir.iterdir()):
        if not (out_dir / "index.json").is_file():
            raise BootstrapRefusedError(
                f"{out_dir} is not empty and holds no index.json, so it is "
                "not a bootstrap report directory; it would be replaced. "
                "Pass another --out-dir."
            )
    partial = out_dir.with_name(out_dir.name + ".partial")
    shutil.rmtree(partial, ignore_errors=True)
    partial.mkdir(parents=True)
    columns: dict[str, dict] = {}
    index: dict = {
        "generator": "scripts/paired_bootstrap.py --all-columns",
        "generated_at": datetime.datetime.now(datetime.timezone.utc).isoformat(
            timespec="seconds"
        ),
        "complete": False,
        "settings": {
            key: str(value) if isinstance(value, Path) else value
            for key, value in kwargs.items()
        },
        "code": checkout_state(repo_root),
        "columns": columns,
    }
    for column in board_columns(_helper(repo_root)):
        try:
            report = run(column, all_pairs=True, repo_root=repo_root, **kwargs)
        except (BootstrapRefusedError, UnscorableError) as e:
            columns[column] = {"status": "refused", "reason": str(e)}
            print(_refusal_line(column, e), file=sys.stderr)
        except Exception as e:  # noqa: BLE001 -- one column, not the batch
            columns[column] = {
                "status": "error",
                "reason": f"{type(e).__name__}: {e}",
            }
            print(f"{column}: ERROR: {type(e).__name__}: {e}", file=sys.stderr)
        else:
            _write_json(partial / f"{column}.json", report)
            (partial / f"{column}.txt").write_text(format_table(report) + "\n")
            columns[column] = entry = _column_entry(report)
            skipped = len(entry["skipped_models"])
            print(
                f"{column}: {entry['n_models']} models"
                + (f" ({skipped} skipped)" if skipped else "")
                + f", {entry['n_units']} {entry['unit']} units, "
                f"{entry['n_pairs_bh_below_q']} of "
                f"{entry['n_pairs_tested']} pairs below q = {FDR_Q} after "
                "Benjamini-Hochberg"
            )
        _write_json(partial / "index.json", index)
    index["complete"] = True
    end_state = checkout_state(repo_root)
    if end_state != index["code"]:
        index["code_at_end"] = end_state
        print(
            "WARNING: the checkout changed during the run: "
            f"{index['code']} at the start, {end_state} at the end.",
            file=sys.stderr,
        )
    _write_json(partial / "index.json", index)
    shutil.rmtree(out_dir, ignore_errors=True)
    partial.rename(out_dir)
    return index


def _cell(value, width: int = 8, digits: int = 4) -> str:
    if value is None or value != value:
        return f"{'nan':>{width}s}"
    return f"{value:{width}.{digits}f}"


def format_table(report: dict) -> str:
    unit = report["unit"] + (
        ""
        if report["unit_verified"]
        else f"  [UNVERIFIED: {report['unit_source']}]"
    )
    count = f"{report['n_units']} units"
    if report.get("reliability_warning"):
        count += f" [FEW UNITS: {report['reliability_warning']}]"
    lines = [
        f"{report['column']} ({report['results_dataset']}/{report['split']}, "
        f"{report['design']} test set): {report['metric']}",
        f"unit: {unit}, {count} / {report['n_samples']} "
        f"samples; {report['n_boot']} replicates, seed {report['seed']}, "
        f"{report['interval']} intervals",
    ]
    for model, why in (report.get("skipped_models") or {}).items():
        lines.append(f"skipped {model}: {why}")
    lines += [
        "",
        f"{'model':40s} {'value':>8s} {'ci_low':>8s} {'ci_high':>8s} "
        f"{'se_train':>8s} {'heads':>5s} {'undef':>5s}",
    ]
    for model, row in sorted(
        report["models"].items(), key=lambda kv: -kv[1]["value"]
    ):
        lines.append(
            f"{model:40s} {_cell(row['value'])} {_cell(row['ci_low'])} "
            f"{_cell(row['ci_high'])} {_cell(row['se_train'])} "
            f"{row['n_heads']:5d} {row['n_undefined']:5d}"
        )
    if report["pairs"]:
        lines += [
            "",
            f"{'a - b':50s} {'diff':>8s} {'ci_low':>8s} {'ci_high':>8s} "
            f"{'p':>7s} {'p_bh':>7s}",
        ]
        for pair in report["pairs"]:
            p_bh = pair.get("p_bh")
            lines.append(
                f"{pair['a'] + ' - ' + pair['b']:50s} "
                f"{_cell(pair['difference'])} {_cell(pair['ci_low'])} "
                f"{_cell(pair['ci_high'])} {_cell(pair['p_value'], 7)} "
                + (_cell(p_bh, 7) if p_bh is not None else f"{'':>7s}")
            )
        # Nested columns use the paired t over outer folds.
        methods = {pair["primary_method"] for pair in report["pairs"]}
        lines.append("")
        if "welch" in methods:
            lines.append(
                "diff interval and p: test sampling (paired bootstrap) plus "
                "each model's head-training variance, Welch t."
            )
        if "paired_outer_folds" in methods:
            lines.append(
                "diff interval and p: paired t over the outer folds' mean "
                "differences, F - 1 df; se_train is not part of it."
            )
        if report.get("bh_scope"):
            lines.append(f"p_bh: Benjamini-Hochberg over {report['bh_scope']}.")
    for warning in report.get("warnings") or []:
        lines.append(f"WARNING: {warning}")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawTextHelpFormatter
    )
    parser.add_argument(
        "column", nargs="?", help="board column, e.g. her2match"
    )
    parser.add_argument(
        "--all-columns",
        action="store_true",
        help="every board column, all pairs, written to --out-dir",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        help="where --all-columns writes (default: results_bootstrap/)",
    )
    parser.add_argument("--models", nargs="+", help="default: every model")
    parser.add_argument(
        "--pair", nargs=2, action="append", metavar=("A", "B"), default=[]
    )
    parser.add_argument("--all-pairs", action="store_true")
    parser.add_argument("--n-boot", type=int, default=DEFAULT_N_BOOT)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument(
        "--results-root",
        type=Path,
        default=DEFAULT_RESULTS_ROOT,
        help="the committed results (default: data/out/results/)",
    )
    parser.add_argument(
        "--predictions-root",
        type=Path,
        default=REPO_ROOT / "results_predictions",
    )
    parser.add_argument(
        "--unit-map",
        type=Path,
        help="sample_id,unit CSV overriding the column's unit recipe "
        "(endonuke's cases, say); --unit-name names its unit",
    )
    parser.add_argument("--unit-name", help="default: 'unit (from --unit-map)'")
    parser.add_argument(
        "--allow-incomplete",
        action="store_true",
        help="accept a copy that records problems",
    )
    parser.add_argument(
        "--allow-old-protocol",
        action="store_true",
        help="admit results from another protocol version (a column that "
        "mixes versions is still refused)",
    )
    parser.add_argument(
        "--allow-unattributed",
        action="store_true",
        help="admit results result_exclusion_reason holds unattributed "
        "(no frozen code dir or clean, pushed git commit, or a changed "
        "Python environment); use_fake results are never admitted",
    )
    parser.add_argument(
        "--skip-missing",
        action="store_true",
        help="leave out, and list, models with no predictions copy or an "
        "excluded result instead of refusing",
    )
    parser.add_argument(
        "--jobs", type=int, default=1, help="models scored in parallel"
    )
    parser.add_argument("--json", type=Path, help="write the report here")
    args = parser.parse_args(argv)
    # Reject ignored options so a report cannot appear refreshed without using them.
    if args.unit_name and not args.unit_map:
        parser.error("--unit-name names the --unit-map's unit.")
    if args.out_dir and not args.all_columns:
        parser.error("--out-dir is where --all-columns writes.")
    if args.all_columns:
        given = [
            flag
            for flag, value in (
                ("a column", args.column),
                ("--models", args.models),
                ("--pair", args.pair),
                ("--unit-map", args.unit_map),
                ("--json", args.json),
            )
            if value
        ]
        if given:
            parser.error(f"--all-columns does not take {', '.join(given)}.")
        out_dir = args.out_dir or DEFAULT_OUT_DIR
        try:
            index = run_all_columns(
                out_dir,
                results_root=args.results_root,
                predictions_root=args.predictions_root,
                n_boot=args.n_boot,
                seed=args.seed,
                allow_incomplete=args.allow_incomplete,
                jobs=args.jobs,
                allow_old_protocol=args.allow_old_protocol,
                allow_unattributed=args.allow_unattributed,
                skip_missing=args.skip_missing,
            )
        except BootstrapRefusedError as e:
            print(f"REFUSED: {e}", file=sys.stderr)
            return 2
        entries = index["columns"]
        failed = {
            status: [c for c, e in entries.items() if e["status"] == status]
            for status in ("refused", "error")
        }
        skipped = sorted({
            m for e in entries.values() for m in e.get("skipped_models") or {}
        })
        reported = len(entries) - len(failed["refused"]) - len(failed["error"])
        print(
            f"\nwrote {out_dir}: {reported} of {len(entries)} columns reported"
            + "".join(
                f"; {status}: {', '.join(columns)}"
                for status, columns in failed.items()
                if columns
            )
            + (
                f"; left out of some columns (--skip-missing): "
                f"{', '.join(skipped)}"
                if skipped
                else ""
            )
        )
        return 2 if failed["refused"] or failed["error"] else 0
    if not args.column:
        parser.error("name a column, or pass --all-columns.")

    # Every model named, by --models or a --pair; all of them when neither.
    models = list(
        dict.fromkeys([
            *(args.models or []),
            *(m for p in args.pair for m in p),
        ])
    )
    try:
        report = run(
            args.column,
            models=models or None,
            pairs=[tuple(p) for p in args.pair],
            all_pairs=args.all_pairs,
            results_root=args.results_root,
            predictions_root=args.predictions_root,
            n_boot=args.n_boot,
            seed=args.seed,
            unit=(
                unit_map_recipe(
                    args.unit_map, args.unit_name or "unit (from --unit-map)"
                )
                if args.unit_map
                else None
            ),
            allow_incomplete=args.allow_incomplete,
            jobs=args.jobs,
            allow_old_protocol=args.allow_old_protocol,
            allow_unattributed=args.allow_unattributed,
            skip_missing=args.skip_missing,
        )
    except (BootstrapRefusedError, UnscorableError) as e:
        print(f"REFUSED: {e}", file=sys.stderr)
        return 2
    print(format_table(report))
    if args.json:
        _write_json(args.json, report)
        print(f"\nwrote {args.json}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
