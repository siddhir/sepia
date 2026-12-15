#!/usr/bin/env python3
"""Render the official results page from the committed leaderboard data.

Writes ``docs/leaderboard/index.html``, which the documentation site shows
on its Leaderboard page (``docs/hooks.py`` embeds it there), or, with
``--embed-assets``, one self-contained
file at ``--out`` that opens on its own, with the fonts and logo the page
shares with the documentation (``docs/assets/``) inlined.

Every number on the page is computed here, in Python, so it can be
unit-tested and the template holds no arithmetic. Inputs:
``<data-dir>/{results,datasets,models}.json`` (written by
``docs/leaderboard/build_data.py``), the four-rank HER2 cross-scanner
robustness export
in ``docs/leaderboard/data/her2_robustness.csv`` and the curated YAML under
``docs/leaderboard/content/``. The ranking rule and
the test across tasks are ``leaderboard.ranking``'s, shared with the site
and the paper. The page applies them over the trained datasets
(``registry.DATASETS``) and the external test sets
together, each with the same weight; the external columns carry the ``ext``
tag. The site's data layer (``docs/leaderboard/build_data.py``) ranks the same
columns. ``docs/leaderboard.md`` describes the inputs, the rule and the release.
"""

from __future__ import annotations

import argparse
import base64
import csv
import json
import math
import re
import statistics
import subprocess
from datetime import date
from operator import itemgetter
from pathlib import Path

import pandas as pd
import yaml

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parents[1]
CONTENT = HERE / "content"
TEMPLATE = HERE / "template.html"
#: The committed page, a static page of the documentation (mkdocs.yml).
SITE_DIR = REPO_ROOT / "docs" / "leaderboard"
#: The documentation's fonts and logo (docs/assets/), which the template
#: points at relative to the page: ``../assets/<file>``.
DOCS_ASSETS = REPO_ROOT / "docs" / "assets"
_DOCS_ASSET_REF = re.compile(
    r'(?<=["(])\.\./assets/([\w./-]+\.(?:woff2|svg|png))(?=[")])'
)
_ASSET_MIME = {
    ".woff2": "font/woff2",
    ".svg": "image/svg+xml",
    ".png": "image/png",
}

TASK_GROUPS = [
    ("Instance segmentation", ["Instance segmentation"]),
    ("Point detection", ["Point detection"]),
    ("Semantic segmentation", ["Segmentation"]),
    ("Tile-level tasks", ["Tile classification", "Tile regression"]),
    ("Slide-level tasks", ["WSI classification", "WSI regression"]),
]


def _load_yaml(name: str) -> dict:
    p = CONTENT / name
    return yaml.safe_load(p.read_text()) or {} if p.exists() else {}


def load_inputs(data_dir: Path) -> dict:
    """The page's inputs, from `data_dir` and `content/`."""
    results = json.loads((data_dir / "results.json").read_text())
    datasets = {
        d["id"]: d for d in json.loads((data_dir / "datasets.json").read_text())
    }
    models = {
        m["id"]: m for m in json.loads((data_dir / "models.json").read_text())
    }
    # A score can land before its bootstrap report, or be superseded by a later run.
    # Only attach bounds that accompany the displayed metric and point estimate.
    scores = {
        (r["datasetId"], r["modelId"]): (
            r["primaryMetricName"],
            r["value"],
            r.get("runTimestamp"),
        )
        for r in results
    }
    intervals: dict[str, dict[str, tuple[float, float, int]]] = {}
    units: dict[str, dict] = {}
    intervals_path = data_dir / "test_intervals.csv"
    if intervals_path.exists():
        with intervals_path.open(newline="", encoding="utf-8") as f:
            for row in csv.DictReader(f):
                dataset, model = row["dataset"], row["model"]
                if scores.get((dataset, model)) != (
                    row["metric"],
                    float(row["score"]),
                    row.get("run_timestamp") or "",
                ):
                    continue
                intervals.setdefault(model, {})[dataset] = (
                    float(row["low"]),
                    float(row["high"]),
                    int(row["defined_draws"]),
                )
                column_unit = units.setdefault(
                    dataset,
                    {
                        "name": row["unit"],
                        "count": int(row["n_units"]),
                        "verified": bool(int(row["unit_verified"])),
                        "draws": int(row["draws"]),
                        "undefined": False,
                    },
                )
                if int(row["defined_draws"]) < column_unit["draws"]:
                    column_unit["undefined"] = True
    facts = _load_yaml("dataset_facts.yaml")
    stains = _load_yaml("model_facts.yaml").get("models", {})
    return {
        "results": results,
        "intervals": intervals,
        "units": units,
        "datasets": datasets,
        "models": models,
        "facts": facts,
        "stains": stains,
    }


def load_robustness() -> dict[str, dict]:
    """Read HER2 cross-scanner metrics, confidence bounds and ranks."""
    out = {}
    with (SITE_DIR / "data" / "her2_robustness.csv").open(newline="") as f:
        for row in csv.DictReader(f):
            model = row.pop("model_id")
            for key in row:
                if key != "agreement_qwk_unit":
                    row[key] = float(row[key])
            out[model] = row
    return out


def build_payload(inp: dict, rob: dict) -> dict:
    """The page's data. The ranked columns are the trained datasets and the
    external test sets, each with the same weight in the mean rank, the rank
    sum, the mean and the test across tasks.
    """
    # The site's and the paper's helpers, shared rather than restated here.
    from leaderboard.ranking import (  # noqa: PLC0415
        across_task_tests,
        board_order,
        rank_complete_models,
    )

    datasets, models, facts = inp["datasets"], inp["models"], inp["facts"]
    ds_facts = facts.get("datasets", {}) if "datasets" in facts else facts
    pivot: dict[tuple[str, str], float] = {}
    metric_name: dict[str, str] = {}
    for row in inp["results"]:
        if row["value"] is None:
            continue
        pivot[(row["modelId"], row["datasetId"])] = float(row["value"])
        metric_name.setdefault(row["datasetId"], row["primaryMetricName"])
    trained = sorted(
        (d for d in datasets if not datasets[d]["isExternal"]),
        key=lambda d: (datasets[d]["groupOrder"], d),
    )
    external = sorted(
        (d for d in datasets if datasets[d]["isExternal"]),
        key=lambda d: (datasets[d]["groupOrder"], d),
    )
    # Every ranked column: the trained datasets, then the external test sets.
    ranked_cols = trained + external
    # The matrix groups columns by task type; each external test set sits in
    # the group of the dataset it re-scores, after that group's trained ones.
    col_groups = []
    for title, types in TASK_GROUPS:
        g_trained = [d for d in trained if datasets[d]["taskType"] in types]
        g_ext = [
            d
            for d in external
            if datasets[d]["taskType"] in types
            or datasets[d].get("sourceDataset") in g_trained
        ]
        if g_trained or g_ext:
            col_groups.append({"title": title, "cols": g_trained + g_ext})
    grouped = [c for g in col_groups for c in g["cols"]]
    leftover = [d for d in ranked_cols if d not in grouped]
    if leftover:
        col_groups.append({"title": "Other", "cols": leftover})
    cols = [c for g in col_groups for c in g["cols"]]
    # Only a model with at least one result gets a row: a registered model
    # is left out until a result lands. The header counts, the matrix and
    # the robustness gate below all key off this list.
    model_ids = sorted({m for m, _ in pivot})

    def value_frame(ids: list[str], ds: list[str]) -> pd.DataFrame:
        """These models x these datasets, NaN where a pair has no value."""
        return pd.DataFrame(
            [[pivot.get((m, d), float("nan")) for d in ds] for m in ids],
            index=pd.Index(ids, dtype=object),
            columns=pd.Index(ds, dtype=object),
            dtype=float,
        )

    def modes_of(ds: list[str]) -> pd.Series:
        return pd.Series(
            {d: datasets[d]["primaryMetricMode"] for d in ds}, dtype=object
        )

    def rank_models(ids: list[str], ds: list[str]):
        """`rank_complete_models` over these models and datasets."""
        return rank_complete_models(value_frame(ids, ds), modes_of(ds))

    # One rule for the page: only the models with a value
    # on every ranked column are ranked, each column among them alone, ties
    # sharing the average rank. The small per-cell ranks are these same
    # ranks, so a rank sum is the sum of its row's; a model with a gap shows
    # its values with no rank.
    frame = value_frame(model_ids, ranked_cols)
    board = rank_complete_models(frame, modes_of(ranked_cols))
    # The board's order and the test across tasks (docs/leaderboard.md).
    order = board_order(frame, board)
    across = across_task_tests(frame.loc[order], modes_of(ranked_cols), order)
    vs_leader = {c.model: c for c in across.comparisons} if across else {}

    def row_for(m: str) -> dict:
        st = inp["stains"].get(m, {})
        vals = {d: pivot.get((m, d)) for d in cols}
        covered = [d for d in ranked_cols if vals[d] is not None]
        complete = m in board.average_rank.index
        row_ranks = (
            {d: float(board.ranks.at[m, d]) for d in ranked_cols}
            if complete
            else {}
        )
        rs = sum(row_ranks[d] for d in ranked_cols) if complete else None
        mean = (
            statistics.mean(
                v for d in ranked_cols if (v := vals[d]) is not None
            )
            if complete
            else None
        )
        return {
            "id": m,
            "display": st.get("display_name") or m,
            "arch": st.get("architecture"),
            "stain": st.get("stain") or "unknown",
            "vals": vals,
            "intervals": inp["intervals"].get(m, {}),
            "ranks": {d: row_ranks.get(d) for d in cols},
            "coverage": len(covered),
            "complete": complete,
            "rank_sum": rs,
            # The mean rank that orders the board: rank sum / number of
            # ranked datasets.
            "avg_rank": (
                round(float(board.average_rank[m]), 2) if complete else None
            ),
            # The leader and every model its test across tasks cannot
            # separate from it; None when unranked or with no test.
            "top_group": (
                m in across.top_group if complete and across else None
            ),
            # This model against the leader across tasks (None for the
            # leader itself and for unranked models).
            "vs_leader": _vs_leader(vs_leader.get(m)),
            # Carried for parity with the site and the paper; not displayed.
            "composite": (
                round(float(board.composite[m]), 4) if complete else None
            ),
            "mean": round(mean, 4) if mean is not None else None,
        }

    by_id = {m: row_for(m) for m in model_ids}
    rows = list(by_id.values())
    # Ordering rule (`board_order`): mean rank first, then the mean of the
    # raw values (higher first), then the id.
    ranked = [by_id[m] for m in order]
    for i, r in enumerate(ranked, 1):
        r["rank"] = i
    unranked = sorted(
        (r for r in rows if not r["complete"]),
        key=lambda r: (-r["coverage"], r["id"]),
    )
    for r in unranked:
        r["rank"] = None
    ordered = ranked + unranked

    # --- by task -------------------------------------------------------
    by_task = []
    for title, types in TASK_GROUPS:
        t_trained = [d for d in trained if datasets[d]["taskType"] in types]
        if not t_trained:
            continue  # a group with no dataset on the board has no table
        t_ext = [
            d
            for d in external
            if datasets[d]["taskType"] in types
            or (datasets[d].get("sourceDataset") in t_trained)
        ]
        t_ranked = t_trained + t_ext
        task_board = rank_models(model_ids, t_ranked)
        full = [r for r in rows if r["id"] in task_board.average_rank.index]
        entries = []
        for r in full:
            loc = {d: float(task_board.ranks.at[r["id"], d]) for d in t_ranked}
            entries.append({
                "id": r["id"],
                "rank_sum": sum(loc.values()),
                "avg_rank": round(float(task_board.average_rank[r["id"]]), 2),
                "composite": round(float(task_board.composite[r["id"]]), 4),
                "mean": round(
                    statistics.mean(r["vals"][d] for d in t_ranked), 4
                ),
                "ranks": loc,
            })
        entries.sort(key=lambda e: (e["rank_sum"], -e["mean"], e["id"]))
        for i, e in enumerate(entries, 1):
            e["rank"] = i
        partial = sorted(
            [r["id"] for r in rows if r not in full],
            key=lambda m: (
                -sum(1 for d in t_ranked if pivot.get((m, d)) is not None)
            ),
        )
        by_task.append({
            "title": title,
            "task_types": types,
            "trained": t_trained,
            "external": t_ext,
            "ranked": entries,
            "partial": partial,
        })

    # --- HER2 cross-scanner robustness ----------------------------------
    rob_rows = []
    for m, v in rob.items():
        if m not in models and m not in model_ids:
            continue  # deregistered models keep their file but leave the page
        rob_rows.append({
            "id": m,
            **{k: x for k, x in v.items()},
        })
    by_robustness = sorted(rob_rows, key=itemgetter("display_rank"))
    bench_rank = {r["id"]: r["rank"] for r in ordered}
    slope = [
        {
            "id": r["id"],
            "bench_rank": bench_rank.get(r["id"]),
            "rob_rank": r["display_rank"],
            "mean_rank": r["mean_rank"],
        }
        for r in by_robustness
        if bench_rank.get(r["id"]) is not None
    ]

    # --- dataset links: the per-task tables link a dataset to its Hugging
    #     Face repository; the matrix links it to its section of the
    #     documentation's datasets page (docs/datasets.md), which the
    #     template builds from the id.
    ds_links = []
    for d in cols:
        f = ds_facts.get(d, {}) or {}
        ds_links.append({
            "id": d,
            "hf_url": (
                f"https://huggingface.co/datasets/{f['hf_repo']}"
                if f.get("hf_repo")
                else None
            ),
        })

    n_models = len(ordered)
    return {
        "meta": {
            "built": date.today().isoformat(),
            "commit": _head(),
            "n_models": n_models,
            "n_ranked": len(ranked),
            "ordered_by": "mean_rank",
            "n_trained": len(trained),
            "n_external": len(external),
            "n_ranked_datasets": len(ranked_cols),
            "n_pairs_done": sum(r["coverage"] for r in rows),
            "n_pairs_total": n_models * len(ranked_cols),
            "n_robustness": len(by_robustness),
            "stains": {
                k: sum(1 for r in rows if r["stain"] == k)
                for k in ("H&E", "IHC", "H&E+IHC", "unknown")
            },
        },
        "cols": cols,
        "trained": trained,
        "external": external,
        "col_groups": col_groups,
        "col_meta": {
            d: {
                "metric": metric_name.get(d),
                "display_name": (ds_facts.get(d) or {}).get("display_name"),
                "bootstrap": inp["units"].get(d),
                "mode": datasets[d]["primaryMetricMode"],
                "task_type": datasets[d]["taskType"],
                "external": datasets[d]["isExternal"],
                "source_dataset": datasets[d].get("sourceDataset"),
                # Printed in the column header tooltip: a reader must see
                # how many test cases stand behind a column before reading
                # its ranks.
                "test_set_size": (ds_facts.get(d) or {}).get("test_set_size"),
            }
            for d in cols
        },
        "models": ordered,
        "by_task": by_task,
        "robustness": by_robustness,
        "slope": slope,
        "datasets": ds_links,
        "across_tasks": _across_payload(across),
    }


def _finite(x: float) -> float | None:
    """A float for the JSON payload: NaN and infinities become null, which
    the page's JSON.parse accepts and a bare NaN breaks.
    """
    return float(x) if math.isfinite(x) else None


def _vs_leader(comparison) -> dict | None:
    """One `leaderboard.ranking.LeaderComparison`, for the page."""
    if comparison is None:
        return None
    return {
        "better": comparison.leader_better,
        "worse": comparison.leader_worse,
        "ties": comparison.ties,
        "statistic": _finite(comparison.statistic),
        "p": _finite(comparison.p_value),
        "p_holm": _finite(comparison.p_holm),
        "p_method": comparison.p_method,
    }


def _across_payload(across) -> dict | None:
    """`leaderboard.ranking.across_task_tests`' result for the page (the
    per-model comparisons ride on the model rows, `vs_leader`).
    """
    if across is None:
        return None
    return {
        "leader": across.leader,
        "test": across.test,
        "alpha": across.alpha,
        "n_models": across.n_models,
        "n_columns": across.n_columns,
        "friedman_statistic": _finite(across.friedman_statistic),
        "friedman_df": across.n_models - 1,
        "friedman_p": _finite(across.friedman_p),
        # False: Friedman does not reject, so no model is separated and the
        # top group is the whole field; None: Friedman undefined.
        "friedman_rejects": across.friedman_rejects,
        "top_group": across.top_group,
    }


def _head() -> str:
    try:
        return subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"],
            cwd=REPO_ROOT,
            capture_output=True,
            text=True,
            check=True,
        ).stdout.strip()
    except Exception:  # noqa: BLE001
        return "unknown"


def render(payload: dict) -> str:
    """The template with `{{BUILT}}` and `{{COMMIT}}` filled and the payload
    inlined as JSON at `__PAYLOAD__`; exits on a token left unfilled.
    """
    html = TEMPLATE.read_text()
    tokens = {
        "BUILT": payload["meta"]["built"],
        "COMMIT": payload["meta"]["commit"],
    }
    for k, v in tokens.items():
        html = html.replace("{{" + k + "}}", str(v))
    leftover = set(re.findall(r"\{\{(\w+)\}\}", html))
    if leftover:
        raise SystemExit(f"template has unfilled tokens: {sorted(leftover)}")
    blob = json.dumps(payload).replace("</", r"<\/")
    return html.replace("__PAYLOAD__", blob)


def embed_docs_assets(html: str, assets_dir: Path = DOCS_ASSETS) -> str:
    """The page's ``../assets/`` references (the documentation's fonts and
    logo) as data URIs, for the single-file build; exits on a file missing.
    Only the template's markup is read, never the inlined payload.
    """

    def inline(m: re.Match) -> str:
        path = assets_dir / m.group(1)
        if not path.is_file():
            raise SystemExit(f"template points at a missing asset: {path}")
        data = base64.b64encode(path.read_bytes()).decode()
        return f"data:{_ASSET_MIME[path.suffix]};base64,{data}"

    head, marker, rest = html.partition('<script id="payload"')
    return _DOCS_ASSET_REF.sub(inline, head) + marker + rest


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data-dir", type=Path, default=SITE_DIR / "data")
    ap.add_argument("--out", type=Path, default=SITE_DIR / "index.html")
    ap.add_argument(
        "--embed-assets",
        action="store_true",
        help="inline the fonts and logo as data URIs (single-file build for "
        "the Artifact)",
    )
    a = ap.parse_args()
    inp = load_inputs(a.data_dir)
    payload = build_payload(inp, load_robustness())
    html = render(payload)
    if a.embed_assets:
        html = embed_docs_assets(html)
    else:
        # The site serves the file as a page of its own; the Artifact that
        # hosts the single-file build adds its own document skeleton.
        html = "<!doctype html>\n" + html
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(html)
    m = payload["meta"]
    print(
        f"{a.out}: {len(html) / 1e6:.1f} MB | {m['n_models']} models ({m['n_ranked']} ranked), "
        f"{m['n_trained']}+{m['n_external']} datasets, {m['n_pairs_done']}/{m['n_pairs_total']} pairs, "
        f"{m['n_robustness']} robustness evals{', assets embedded' if a.embed_assets else ''}"
    )


if __name__ == "__main__":
    main()
