"""Build the four-rank HER2 cross-scanner robustness leaderboard export."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import pandas as pd

from leaderboard.ranking import board_order, rank_complete_models
from leaderboard.registry import MODELS

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "docs/leaderboard/data"
BOOTSTRAP = DATA / "bootstrap-her2-scanner-2026-12-08"
METRICS = ROOT / "data/out/results/her2_scanner_tiles"
OUTPUT = DATA / "her2_robustness.csv"
MODEL_IDS = list(MODELS)
COMPONENTS = ("gt450_qwk", "at2_qwk", "agreement_qwk", "global_r1")


def build_rows() -> list[dict]:
    gt = json.loads((BOOTSTRAP / "her2_scanner_gt450.json").read_text())
    at = json.loads((BOOTSTRAP / "her2_scanner_at2.json").read_text())
    values: dict[str, dict] = {}
    for model in MODEL_IDS:
        if model not in gt["models"] or model not in at["models"]:
            print(f"Skipped {model}: no paired bootstrap result")
            continue
        agreement = json.loads(
            (METRICS / f"score_agreement_{model}.json").read_text()
        )
        retrieval = json.loads(
            (METRICS / f"retrieval_metrics_{model}.json").read_text()
        )
        gt_row, at_row = gt["models"][model], at["models"][model]
        qwk_agreement = agreement["metrics"]["agreement_qwk"]
        values[model] = {
            "gt450_qwk": float(gt_row["value"]),
            "at2_qwk": float(at_row["value"]),
            "agreement_qwk": float(qwk_agreement["mean"]),
            "global_r1": float(retrieval["global"]["recall@1"]),
            "gt450_qwk_low": float(gt_row["ci_low_percentile"]),
            "gt450_qwk_high": float(gt_row["ci_high_percentile"]),
            "at2_qwk_low": float(at_row["ci_low_percentile"]),
            "at2_qwk_high": float(at_row["ci_high_percentile"]),
            "agreement_qwk_low": float(qwk_agreement["ci95"][0]),
            "agreement_qwk_high": float(qwk_agreement["ci95"][1]),
            # TUM-HER2-TwoScans has one slide per case. The sampled unit
            # is the case, matching the reference-grade bootstrap reports.
            "agreement_qwk_unit": "case",
            "agreement_qwk_n_units": int(agreement["n_slides"]),
            "agreement_qwk_draws": int(agreement["n_boot"]),
        }

    pivot = pd.DataFrame.from_dict(
        {model: {c: values[model][c] for c in COMPONENTS} for model in values},
        orient="index",
        columns=COMPONENTS,
    )
    modes = pd.Series({component: "max" for component in COMPONENTS})
    ranking = rank_complete_models(pivot, modes)
    order = board_order(pivot, ranking)
    rows = []
    for display_rank, model in enumerate(order, 1):
        row = {"model_id": model, **values[model]}
        row.update({
            f"{c}_rank": float(ranking.ranks.loc[model, c]) for c in COMPONENTS
        })
        row["mean_rank"] = float(ranking.average_rank.loc[model])
        row["display_rank"] = display_rank
        row["mean_raw_score"] = round(float(pivot.loc[model].mean()), 4)
        rows.append(row)
    return rows


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, default=OUTPUT)
    args = parser.parse_args()
    rows = build_rows()
    fields = list(rows[0])
    with args.output.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    print(
        f"Wrote {len(rows)} models and four equally weighted ranks to {args.output}"
    )


if __name__ == "__main__":
    main()
