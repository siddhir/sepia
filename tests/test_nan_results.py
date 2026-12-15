"""A NaN metric is stored as null, named when it happens, and read as missing.

A NaN in one model's metric propagates into the mean, std and interval
over it, and `json.dump` would write it as a bare `NaN`: not JSON, so a
strict parser would reject the whole file (the results page's
`JSON.parse` does), and ranking it would hit `int(NaN)` in
`docs/leaderboard/build_page.py`. These tests pin the path from writing a
NaN to reading the null back.
"""

import json
import math

import numpy as np
import pandas as pd
import pytest
from loguru import logger

from docs.leaderboard import build_page as bp
from docs.leaderboard.build_data import build_leaderboard_data, to_frontend_json
from leaderboard.ranking import (
    MasterConfigHelper,
    explode_pair_metrics,
    leaderboard_pivot,
)
from sepia.logging import BenchmarkLogger, _json_safe
from sepia.utils import Path
from tests.test_runner import _block_runner

REPO_ROOT = Path(__file__).resolve().parents[1]


def strict_loads(text: str):
    """`json.loads` as a strict parser reads it: no NaN / Infinity."""

    def reject(constant):
        raise ValueError(f"not JSON: {constant}")

    return json.loads(text, parse_constant=reject)


@pytest.fixture
def warnings_logged():
    """WARNING-level loguru messages (pytest's caplog does not see them)."""
    messages: list[str] = []
    sink_id = logger.add(
        lambda message: messages.append(str(message)), level="WARNING"
    )
    try:
        yield messages
    finally:
        logger.remove(sink_id)


class TestWriting:
    def test_every_non_finite_float_becomes_none(self):
        blob = {
            "a": float("nan"),
            "b": [1.0, float("inf"), {"c": -float("inf")}],
            "d": (np.float64("nan"), 2),
            "e": "outer_folds",
            "f": 60,
        }

        assert _json_safe(blob) == {
            "a": None,
            "b": [1.0, None, {"c": None}],
            "d": [None, 2],
            "e": "outer_folds",
            "f": 60,
        }

    def test_numpy_scalars_become_numbers_not_strings(self):
        # np.float32 is not a float subclass: left alone it reaches
        # `default=str` and is written as the string "nan" or "0.5".
        blob = {"a": np.float32("nan"), "b": np.float32(0.5), "n": np.int64(3)}

        safe = _json_safe(blob)

        assert safe == {"a": None, "b": 0.5, "n": 3}
        assert strict_loads(json.dumps(safe, allow_nan=False)) == safe

    def test_final_results_parse_strictly_with_nan_as_null(
        self, tmp_path, warnings_logged
    ):
        blogger = BenchmarkLogger(experiment_name="nan", output_dir=tmp_path)
        blogger.log_metric_samples(
            scope="test_seed",
            entries=[
                {"fold": 0, "seed": s, "index": s, "metrics": {"auroc": v}}
                for s, v in enumerate([0.8, float("nan"), 0.7])
            ],
        )

        blogger.log_final_results({
            "auroc": float("nan"),
            "auroc_seed_n": 3,
            "auroc_seed_ci95_unit": "seeds",
            "dice": 0.5,
        })

        text = (blogger.run_dir / "final_results.json").read_text()
        assert "NaN" not in text
        payload = strict_loads(text)
        assert payload["auroc"] is None
        assert payload["dice"] == 0.5
        assert payload["auroc_seed_n"] == 3
        assert payload["auroc_seed_ci95_unit"] == "seeds"
        entries = payload["per_model_metrics"][0]["entries"]
        assert entries[1]["metrics"]["auroc"] is None
        # The sidecar carrying the same per-model values, too.
        sidecar = blogger.run_dir / "predictions" / "per_model_metrics.json"
        assert strict_loads(sidecar.read_text())[0]["entries"][1][
            "metrics"
        ] == {"auroc": None}
        # ...and the run says which key went null.
        assert any(
            "auroc" in m and "null" in m and "dice" not in m
            for m in warnings_logged
        )

    def test_the_epoch_history_parses_strictly(self, tmp_path):
        # A single-class validation fold gives a NaN AUROC at some epoch.
        blogger = BenchmarkLogger(experiment_name="nan", output_dir=tmp_path)
        blogger.log_epoch("val", epoch=0, metrics={"auroc": float("nan")})

        blogger.save_results()

        text = (blogger.run_dir / "results.json").read_text()
        assert strict_loads(text)["val"][0]["auroc"] is None

    def test_the_model_behind_a_nan_is_named(self, warnings_logged):
        runner = _block_runner(
            per_model=[0.8, 0.82, float("nan"), 0.7], folds=[0, 0, 1, 1]
        )
        runner._model_labels[2]["outer_fold"] = 1

        result = runner._evaluate_multi_seed_block(
            model_states=[{}] * 4, loader=None, split="test", prefix="test_"
        )

        # The NaN still propagates: the aggregate over it is not a number.
        assert math.isnan(result["test_auroc"])
        assert math.isnan(result["test_auroc_seed_ci95"])
        named = [m for m in warnings_logged if "auroc" in m]
        assert len(named) == 1
        assert "test_seed" in named[0]
        assert "model 2" in named[0]
        assert "outer_fold=1, fold=1, seed=2" in named[0]


class TestReading:
    """A null must be the missing cell a NaN already was, never a reason
    to pick a different metric or to crash.
    """

    @pytest.fixture(scope="class")
    def config_helper(self):
        return MasterConfigHelper(REPO_ROOT)

    @pytest.mark.parametrize("missing", [None, float("nan")])
    def test_ranking_reads_null_as_nan(self, config_helper, missing):
        # her2_ihc_40x reports kappa (an override). `_resolve_primary_metric` keeps
        # an override only when the row's value `is not None`, so a raw
        # None would have swapped the column to balanced_accuracy.
        rows = explode_pair_metrics(
            "uni2h",
            "her2_ihc_40x",
            {"kappa": missing, "balanced_accuracy": 0.6},
            config_helper,
        )
        rows += explode_pair_metrics(
            "virchow",
            "her2_ihc_40x",
            {"kappa": 0.7, "balanced_accuracy": 0.65},
            config_helper,
        )

        assert rows[0]["primary_metric_name"] == "kappa"
        assert math.isnan(rows[0]["primary_metric_value"])
        pivot, _ = leaderboard_pivot(pd.DataFrame(rows))
        # Absent from the ranked column, whichever way pandas drops it.
        assert pd.isna(pivot["her2_ihc_40x"].get("uni2h"))
        assert pivot.loc["virchow", "her2_ihc_40x"] == 0.7

    def test_site_data_carries_a_null_metric_as_null(self, tmp_path):
        run_outputs = tmp_path / "run_outputs"
        result = (
            run_outputs / "her2_ihc_40x" / "uni2h" / "run" / "20991231_000000"
        )
        result.mkdir(parents=True)
        (result / "final_results.json").write_text(
            json.dumps({"kappa": None, "balanced_accuracy": 0.6})
        )

        # Old-protocol fixture and committed results.
        data = build_leaderboard_data(
            REPO_ROOT, run_outputs, allow_old_protocol=True
        )

        row = next(
            r
            for r in data["results"]
            if (r["model"], r["dataset"]) == ("uni2h", "her2_ihc_40x")
        )
        assert row["primary_metric_name"] == "kappa"
        assert row["primary_metric_value"] is None
        assert "kappa" not in row["metrics"]
        # What the page and its `JSON.parse` read: strict JSON throughout.
        json.dumps(to_frontend_json(data), allow_nan=False)

    def test_the_page_skips_a_null_value(self, tmp_path, monkeypatch):
        data = tmp_path / "data"
        data.mkdir()
        datasets = [
            {
                "id": d,
                "taskType": "Tile classification",
                "groupOrder": i,
                "isExternal": False,
                "sourceDataset": None,
                "primaryMetricMode": "max",
            }
            for i, d in enumerate(("d1", "d2"))
        ]
        results = [
            {"modelId": m, "datasetId": d, "value": v, "primaryMetricName": "k"}
            for m, d, v in (
                ("a", "d1", 0.9),
                ("a", "d2", None),
                ("b", "d1", 0.8),
                ("b", "d2", 0.6),
            )
        ]
        models = [{"id": m} for m in ("a", "b")]
        for name, blob in (
            ("results", results),
            ("datasets", datasets),
            ("models", models),
        ):
            (data / f"{name}.json").write_text(json.dumps(blob))
        monkeypatch.setattr(bp, "CONTENT", tmp_path / "no-content")

        payload = bp.build_payload(bp.load_inputs(data), {})

        by = {m["id"]: m for m in payload["models"]}
        assert by["a"]["ranks"]["d2"] is None
        assert by["a"]["coverage"] == 1 and not by["a"]["complete"]
        assert by["b"]["complete"]
