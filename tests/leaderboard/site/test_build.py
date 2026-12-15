import json
from pathlib import Path

import pandas as pd
import pytest

from docs.leaderboard.build_data import (
    _champion_for_dataset,
    _dataset_grouping,
    build_exploded_rows,
    build_leaderboard_data,
    compute_task_type_rankings,
    merge_sources,
    scan_committed_results,
    scan_run_outputs,
    to_frontend_json,
    write_frontend_data,
)
from leaderboard.ranking import MasterConfigHelper
from leaderboard.registry import DATASETS

REPO_ROOT = Path(__file__).resolve().parents[3]


#: What a current-protocol result must record to stand.
_ATTRIBUTION = {
    "frozen_code_dir": "/scratch/sepia/src/20260101_000000-abc",
    "git_commit": "abc",
    "git_dirty": False,
}


def _write_final_results(path, metrics):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(metrics))


class TestScanRunOutputs:
    def test_finds_latest_run_per_pair(self, tmp_path):
        base = tmp_path / "mihic" / "uni2h" / "benchmark"
        _write_final_results(
            base / "20260101_000000" / "final_results.json",
            {"test_accuracy": 0.8},
        )
        _write_final_results(
            base / "20260201_000000" / "final_results.json",
            {"test_accuracy": 0.9},
        )

        collected = scan_run_outputs(tmp_path, allow_old_protocol=True)

        assert set(collected) == {("uni2h", "mihic")}
        entry = collected[("uni2h", "mihic")]
        assert entry["metrics"] == {"test_accuracy": 0.9}
        assert entry["run_timestamp"] == "20260201_000000"
        assert entry["source"] == "live"

    def test_empty_results_dir_returns_empty(self, tmp_path):
        assert scan_run_outputs(tmp_path / "does_not_exist") == {}

    def test_covers_multiple_datasets_and_models(self, tmp_path):
        _write_final_results(
            tmp_path
            / "mihic"
            / "uni2h"
            / "run"
            / "20260101_000000"
            / "final_results.json",
            {"test_accuracy": 0.8},
        )
        _write_final_results(
            tmp_path
            / "her2_ihc_40x"
            / "virchow"
            / "run"
            / "20260101_000000"
            / "final_results.json",
            {"test_accuracy": 0.7},
        )

        collected = scan_run_outputs(tmp_path, allow_old_protocol=True)

        assert set(collected) == {
            ("uni2h", "mihic"),
            ("virchow", "her2_ihc_40x"),
        }


class TestScanCommittedResults:
    def test_reads_committed_pairs(self, tmp_path):
        payload = {
            "metrics": {"test_accuracy": 0.85},
            "run_timestamp": "20260717_193000",
            "source": "published",
            "gpu_class": "a100",
        }
        dest = tmp_path / "mihic" / "uni2h" / "final_results.json"
        _write_final_results(dest, payload)

        collected = scan_committed_results(tmp_path, allow_old_protocol=True)

        assert collected == {
            ("uni2h", "mihic"): {
                **payload,
            }
        }

    def test_missing_dir_returns_empty(self, tmp_path):
        assert scan_committed_results(tmp_path / "does_not_exist") == {}

    def test_old_protocol_commits_are_left_out_by_default(self, tmp_path):
        # A committed file from another protocol (a pair whose rerun
        # crashed keeps it) must read as missing by default, not as a
        # current number.
        from sepia.logging import PROTOCOL_VERSION

        old = {"metrics": {"test_accuracy": 0.8}, "run_timestamp": "a"}
        new = {
            "metrics": {
                "test_accuracy": 0.9,
                "provenance": {
                    "protocol_version": PROTOCOL_VERSION,
                    **_ATTRIBUTION,
                },
            },
            "run_timestamp": "b",
        }
        _write_final_results(
            tmp_path / "mihic" / "old" / "final_results.json", old
        )
        _write_final_results(
            tmp_path / "mihic" / "new" / "final_results.json", new
        )

        with pytest.warns(UserWarning, match="mihic/old"):
            collected = scan_committed_results(tmp_path)

        assert collected == {
            ("new", "mihic"): {
                **new,
            }
        }


class TestSharedResultsTree:
    """With the default OUTPUT_DIR, `data/out/results/` holds both the
    committed results and the run outputs; each reader takes its own.
    """

    COMMITTED = {
        "metrics": {"test_accuracy": 0.7},
        "run_timestamp": "20991231_000000",
        "source": "cluster",
    }

    def _tree(self, tmp_path):
        pair = tmp_path / "mihic" / "uni2h"
        _write_final_results(pair / "final_results.json", self.COMMITTED)
        _write_final_results(
            pair / "cls" / "run" / "20260101_000000" / "final_results.json",
            {"test_accuracy": 0.8},
        )
        return tmp_path

    def test_the_committed_reader_takes_only_the_committed_result(
        self, tmp_path
    ):
        collected = scan_committed_results(
            self._tree(tmp_path), allow_old_protocol=True
        )
        assert collected == {
            ("uni2h", "mihic"): {
                **self.COMMITTED,
            }
        }

    def test_the_run_reader_takes_only_the_run(self, tmp_path):
        collected = scan_run_outputs(
            self._tree(tmp_path), allow_old_protocol=True
        )
        assert collected[("uni2h", "mihic")]["metrics"] == {
            "test_accuracy": 0.8
        }
        assert collected[("uni2h", "mihic")]["run_timestamp"] == (
            "20260101_000000"
        )

    def test_committed_source_path_is_relative_and_not_written_to_json(
        self, tmp_path
    ):
        root = tmp_path / "repo"
        result = root / "data/out/results/mihic/uni2h/final_results.json"
        _write_final_results(result, self.COMMITTED)
        original = result.read_bytes()

        collected = scan_committed_results(
            root / "data/out/results",
            allow_old_protocol=True,
            repo_root=root,
        )

        assert collected[("uni2h", "mihic")]["source_file"] == (
            "data/out/results/mihic/uni2h/final_results.json"
        )
        assert result.read_bytes() == original

    def test_external_output_path_is_omitted_from_public_data(self, tmp_path):
        root = tmp_path / "repo"
        outside = tmp_path / "private-home" / "results"
        payload = {
            **self.COMMITTED,
            "source_file": "/Users/private/result.json",
        }
        _write_final_results(
            outside / "mihic/uni2h/final_results.json", payload
        )

        collected = scan_committed_results(
            outside, allow_old_protocol=True, repo_root=root
        )

        assert "source_file" not in collected[("uni2h", "mihic")]
        assert str(tmp_path) not in repr(collected)


class TestScanRunOutputsProtocol:
    def test_old_protocol_runs_are_left_out_by_default(self, tmp_path):
        from sepia.logging import PROTOCOL_VERSION

        base = tmp_path / "mihic" / "uni2h" / "benchmark"
        _write_final_results(
            base / "20260101_000000" / "final_results.json",
            {
                "test_accuracy": 0.8,
                "provenance": {
                    "protocol_version": PROTOCOL_VERSION,
                    **_ATTRIBUTION,
                },
            },
        )
        _write_final_results(
            base / "20260201_000000" / "final_results.json",
            {"test_accuracy": 0.7},
        )

        strict = scan_run_outputs(tmp_path)
        lax = scan_run_outputs(tmp_path, allow_old_protocol=True)

        assert strict[("uni2h", "mihic")]["run_timestamp"] == "20260101_000000"
        assert lax[("uni2h", "mihic")]["run_timestamp"] == "20260201_000000"


class TestMergeSources:
    def test_live_only_pair_is_kept(self):
        live = {("uni2h", "mihic"): {"run_timestamp": "20260101_000000"}}
        assert merge_sources(live, {}) == live

    def test_committed_only_pair_is_kept(self):
        committed = {("uni2h", "mihic"): {"run_timestamp": "20260101_000000"}}
        assert merge_sources({}, committed) == committed

    def test_newer_committed_run_wins_over_older_live_run(self):
        live = {
            ("uni2h", "mihic"): {
                "run_timestamp": "20260101_000000",
                "source": "live",
            }
        }
        committed = {
            ("uni2h", "mihic"): {
                "run_timestamp": "20260201_000000",
                "source": "published",
            }
        }

        merged = merge_sources(live, committed)

        assert merged[("uni2h", "mihic")]["source"] == "published"

    def test_older_committed_run_does_not_override_newer_live_run(self):
        live = {
            ("uni2h", "mihic"): {
                "run_timestamp": "20260201_000000",
                "source": "live",
            }
        }
        committed = {
            ("uni2h", "mihic"): {
                "run_timestamp": "20260101_000000",
                "source": "published",
            }
        }

        merged = merge_sources(live, committed)

        assert merged[("uni2h", "mihic")]["source"] == "live"


class TestBuildExplodedRows:
    def test_tags_each_row_with_its_source(self):
        config_helper = MasterConfigHelper(REPO_ROOT)
        merged = {
            ("uni2h", "mihic"): {
                "metrics": {"test_accuracy": 0.9},
                "source": "live",
            }
        }

        rows = build_exploded_rows(merged, config_helper)

        assert len(rows) == 1
        assert rows[0]["source"] == "live"
        assert rows[0]["dataset"] == "mihic"
        assert rows[0]["primary_metric_value"] == 0.9

    def test_skips_stale_dataset_with_no_entry(self):
        # A results directory under a name that is no dataset entry
        # (ftu_512): leaderboard.datasets.DATASETS and master.yaml
        # have no such key, so MasterConfigHelper would raise KeyError if
        # this pair weren't filtered out first.
        config_helper = MasterConfigHelper(REPO_ROOT)
        merged = {
            ("uni2h", "ftu_512"): {
                "metrics": {"test_dice": 0.5},
                "source": "live",
            },
            ("uni2h", "mihic"): {
                "metrics": {"test_accuracy": 0.9},
                "source": "live",
            },
        }

        rows = build_exploded_rows(merged, config_helper)

        assert len(rows) == 1
        assert rows[0]["dataset"] == "mihic"


class TestBuildLeaderboardData:
    def test_end_to_end_with_run_outputs_and_committed_results(self, tmp_path):
        repo_root = tmp_path / "repo"
        (repo_root / "data" / "out" / "results").mkdir(parents=True)
        run_outputs = tmp_path / "run_outputs"

        _write_final_results(
            run_outputs
            / "mihic"
            / "uni2h"
            / "run"
            / "20260101_000000"
            / "final_results.json",
            {"test_accuracy": 0.8},
        )
        _write_final_results(
            repo_root
            / "elsewhere"
            / "results"
            / "her2_ihc_40x"
            / "virchow"
            / "final_results.json",
            {
                "metrics": {"test_accuracy": 0.7},
                "run_timestamp": "20260101_000000",
                "source": "published",
                "gpu_class": "a100",
            },
        )

        # MasterConfigHelper needs the real repo's master.yaml to resolve
        # "mihic"/"her2_ihc_40x" -- exercise results scanning end-to-end against the real
        # repo root (its data/out/results/ is whatever the real repo has,
        # which may be non-empty once results have actually
        # been pushed there -- keep assertions loose rather than exact counts).
        data = build_leaderboard_data(
            REPO_ROOT, run_outputs, allow_old_protocol=True
        )

        assert data["overview"]["models_evaluated"] >= 1
        assert data["overview"]["result_pairs"] >= 1
        model_names = {m["model"] for m in data["models"]}
        assert "uni2h" in model_names


class TestChampionForDataset:
    def test_picks_highest_value_in_max_mode(self):
        pivot = pd.DataFrame(
            {"mihic": [0.9, 0.5, 0.7]},
            index=["uni2h", "virchow2", "hibou_b"],
        )
        mode_by_dataset = pd.Series({"mihic": "max"})

        assert _champion_for_dataset(pivot, mode_by_dataset, "mihic") == "uni2h"

    def test_picks_lowest_value_in_min_mode(self):
        pivot = pd.DataFrame(
            {"lysto_256": [2.0, 1.0, 3.0]},
            index=["uni2h", "virchow2", "hibou_b"],
        )
        mode_by_dataset = pd.Series({"lysto_256": "min"})

        assert (
            _champion_for_dataset(pivot, mode_by_dataset, "lysto_256")
            == "virchow2"
        )

    def test_returns_none_when_every_value_is_missing(self):
        pivot = pd.DataFrame(
            {"mihic": [float("nan"), float("nan")]},
            index=["uni2h", "virchow2"],
        )
        mode_by_dataset = pd.Series({"mihic": "max"})

        assert _champion_for_dataset(pivot, mode_by_dataset, "mihic") is None

    def test_ignores_missing_values_when_picking_the_champion(self):
        pivot = pd.DataFrame(
            {"mihic": [0.9, float("nan"), 0.95]},
            index=["uni2h", "virchow2", "hibou_b"],
        )
        mode_by_dataset = pd.Series({"mihic": "max"})

        assert (
            _champion_for_dataset(pivot, mode_by_dataset, "mihic") == "hibou_b"
        )


class TestDatasetGrouping:
    def test_orders_primary_before_its_own_externals(self):
        config_helper = MasterConfigHelper(REPO_ROOT)
        datasets_covered = ["adel", "her2match"]

        ordered, source_by_external = _dataset_grouping(
            datasets_covered, config_helper
        )

        assert ordered == ["adel", "her2match"]
        assert source_by_external == {
            "her2match": "adel",
        }

    def test_shared_external_claimed_once_by_first_alphabetical_primary(
        self,
    ):
        # An external test set declared by two primaries must appear
        # exactly once, claimed by whichever primary sorts first
        # ("deepliif_256_20X" < "lynsec_256_20X"). No dataset is shared
        # that way in the live master.yaml since deepliif_256's removal,
        # so this uses its own stub helper rather than the
        # real config -- the ordering rule still has to hold the next time
        # two primaries declare the same external.
        class _SharedExternalHelper:
            def external_test_keys(self, dataset_key):
                return {
                    "deepliif_256_20X": ["deepliif_bc_256_20X"],
                    "lynsec_256_20X": ["deepliif_bc_256_20X"],
                }.get(dataset_key, [])

        datasets_covered = [
            "lynsec_256_20X",
            "deepliif_256_20X",
            "deepliif_bc_256_20X",
        ]

        ordered, source_by_external = _dataset_grouping(
            datasets_covered, _SharedExternalHelper()
        )

        assert ordered == [
            "deepliif_256_20X",
            "deepliif_bc_256_20X",
            "lynsec_256_20X",
        ]
        assert source_by_external["deepliif_bc_256_20X"] == "deepliif_256_20X"

    def test_groups_by_task_type_before_primary_external_ordering(self):
        # "Tile classification" (mihic) sorts before "WSI classification"
        # (adel and its externals) alphabetically -- the whole
        # Tile-classification group comes first regardless of dataset
        # name order.
        config_helper = MasterConfigHelper(REPO_ROOT)
        datasets_covered = ["adel", "her2match", "mihic"]

        ordered, _ = _dataset_grouping(datasets_covered, config_helper)

        assert ordered == ["mihic", "adel", "her2match"]

    def test_orphan_dataset_appended_alphabetically(self):
        # endonuke is no primary's external_test_dataset -- it must still
        # end up somewhere, not silently dropped.
        config_helper = MasterConfigHelper(REPO_ROOT)
        datasets_covered = ["deepliif_256_20X", "endonuke"]

        ordered, source_by_external = _dataset_grouping(
            datasets_covered, config_helper
        )

        assert ordered == ["deepliif_256_20X", "endonuke"]
        assert "endonuke" not in source_by_external


class TestBuildLeaderboardDataCoverageAndComposite:
    def test_coverage_and_composite_fields_are_internally_consistent(
        self, tmp_path
    ):
        # Uses the REAL REPO_ROOT (needed for MasterConfigHelper to resolve
        # primary metrics), so the real data/out/results/ gets merged in too
        # -- assertions here are structural/invariant checks, not exact
        # values, matching TestBuildLeaderboardData's existing convention.
        run_outputs = tmp_path / "run_outputs"
        _write_final_results(
            run_outputs
            / "mihic"
            / "uni2h"
            / "run"
            / "20260101_000000"
            / "final_results.json",
            {"test_accuracy": 0.9},
        )

        data = build_leaderboard_data(
            REPO_ROOT, run_outputs, allow_old_protocol=True
        )

        assert len(data["models"]) > 0
        datasets_total_values = {m["datasets_total"] for m in data["models"]}
        assert (
            len(datasets_total_values) == 1
        )  # same denominator for every model
        datasets_total = datasets_total_values.pop()
        # The completion denominator counts only the CURRENT declared
        # matrix: the registered datasets and the external test sets
        # they declare (flagged `is_external`), ranked alike. That is a
        # subset of the datasets that have stored results --
        # `data["datasets"]` can also carry cohorts that have stored
        # results but are no longer registered, which a model must NOT be
        # penalised for skipping. Asserting equality here would let such a
        # dataset into the denominator and un-rank models for not having
        # run it.
        ranked_datasets = {
            d["dataset"]
            for d in data["datasets"]
            if d["dataset"] in DATASETS or d["is_external"]
        }
        assert any(d["is_external"] for d in data["datasets"])
        assert datasets_total == len(ranked_datasets)
        assert datasets_total <= len(data["datasets"])

        for m in data["models"]:
            assert 0 <= m["datasets_evaluated"] <= datasets_total
            if m["composite_score"] is not None:
                assert 0.0 <= m["composite_score"] <= 1.0

        model_ids = {m["model"] for m in data["models"]}
        for d in data["datasets"]:
            assert (
                d["champion_model"] is None or d["champion_model"] in model_ids
            )

        uni2h = next(m for m in data["models"] if m["model"] == "uni2h")
        assert uni2h["datasets_evaluated"] >= 1


class TestBuildLeaderboardDataStrictCompletion:
    """The strict rule: a model is only scored/ranked once it
    has a result on every dataset in the current benchmark matrix -- no
    majority carve-out. Below full coverage it must still show up (with
    datasets_evaluated/datasets_total intact) but with a null
    average_rank/composite_score, sorted to the bottom rather than
    disappearing or being scored against a smaller denominator than
    everyone else.

    `scan_committed_results` is monkeypatched to return nothing so the real
    repo's committed `data/out/results/` (hundreds of pairs across many
    datasets) can't leak extra datasets/models into `datasets_total` --
    otherwise these two synthetic datasets couldn't be the whole matrix and
    "full coverage" couldn't be constructed deterministically.
    """

    @pytest.fixture(autouse=True)
    def _isolate_from_committed_results(self, monkeypatch):
        import docs.leaderboard.build_data as build_module

        monkeypatch.setattr(
            build_module, "scan_committed_results", lambda *_, **__: {}
        )

    def _write_run_outputs(self, run_outputs):
        # Two real, registered datasets (both resolve "test_accuracy" as
        # their primary metric via MasterConfigHelper against the real
        # master.yaml -- see TestMasterConfigHelperAndExplode). "uni2h"
        # has both, "virchow2" only "mihic".
        #
        # The MODEL names have to be real and registered too:
        # `_drop_deregistered_models` filters out any model with
        # results on disk that is absent from `leaderboard.models.MODELS`,
        # so synthetic model names would be silently dropped before the
        # assertions ran. Using real names keeps that filter honest rather
        # than giving it a test-only escape hatch.
        for dataset, value in (("mihic", 0.9), ("her2_ihc_40x", 0.8)):
            _write_final_results(
                run_outputs
                / dataset
                / "uni2h"
                / "run"
                / "20260101_000000"
                / "final_results.json",
                {"test_accuracy": value},
            )
        _write_final_results(
            run_outputs
            / "mihic"
            / "virchow2"
            / "run"
            / "20260101_000000"
            / "final_results.json",
            {"test_accuracy": 0.99},
        )

    def test_full_coverage_model_is_scored_and_ranked(self, tmp_path):
        run_outputs = tmp_path / "run_outputs"
        self._write_run_outputs(run_outputs)

        data = build_leaderboard_data(
            REPO_ROOT, run_outputs, allow_old_protocol=True
        )

        by_model = {m["model"]: m for m in data["models"]}
        assert by_model["uni2h"]["datasets_total"] == 2
        assert by_model["uni2h"]["datasets_evaluated"] == 2
        assert by_model["uni2h"]["average_rank"] is not None
        assert by_model["uni2h"]["composite_score"] is not None

    def test_model_missing_even_one_dataset_is_excluded_but_stays_visible(
        self, tmp_path
    ):
        run_outputs = tmp_path / "run_outputs"
        self._write_run_outputs(run_outputs)

        data = build_leaderboard_data(
            REPO_ROOT, run_outputs, allow_old_protocol=True
        )

        by_model = {m["model"]: m for m in data["models"]}
        partial = by_model["virchow2"]
        # Still present, with its real coverage numbers...
        assert partial["datasets_total"] == 2
        assert partial["datasets_evaluated"] == 1
        # ...but not scored/ranked.
        assert partial["average_rank"] is None
        assert partial["composite_score"] is None

    def test_an_incomplete_model_moves_no_complete_models_rank(self, tmp_path):
        """Ranks and composite are computed over the complete models alone,
        as on the page and in the paper: virchow2's best mihic value (0.99)
        neither pushes uni2h to 2nd there nor stretches mihic's min-max.
        """
        run_outputs = tmp_path / "run_outputs"
        self._write_run_outputs(run_outputs)
        for dataset, value in (("mihic", 0.5), ("her2_ihc_40x", 0.9)):
            _write_final_results(
                run_outputs
                / dataset
                / "hibou_l"
                / "run"
                / "20260101_000000"
                / "final_results.json",
                {"test_accuracy": value},
            )

        data = build_leaderboard_data(
            REPO_ROOT, run_outputs, allow_old_protocol=True
        )

        by_model = {m["model"]: m for m in data["models"]}
        # mihic: uni2h 1, hibou_l 2 ; her2_ihc_40x: hibou_l 1, uni2h 2.
        assert by_model["uni2h"]["average_rank"] == 1.5
        assert by_model["hibou_l"]["average_rank"] == 1.5
        # Min-max over uni2h and hibou_l only: each is 1.0 on one column.
        assert by_model["uni2h"]["composite_score"] == 0.5
        assert by_model["virchow2"]["average_rank"] is None
        tile = {
            r["model"]: r["average_rank"]
            for r in data["task_type_rankings"]
            if r["task_type"] == "Tile classification"
        }
        assert tile == {"uni2h": 1.5, "hibou_l": 1.5}

    def test_incomplete_model_sorts_after_fully_covered_ones(self, tmp_path):
        run_outputs = tmp_path / "run_outputs"
        self._write_run_outputs(run_outputs)

        data = build_leaderboard_data(
            REPO_ROOT, run_outputs, allow_old_protocol=True
        )

        order = [m["model"] for m in data["models"]]
        assert order.index("uni2h") < order.index("virchow2")


class TestToFrontendJson:
    def test_reshapes_models_datasets_results_to_camel_case(self):
        data = {
            "models": [
                {
                    "model": "uni2h",
                    "average_rank": 1.5,
                    "access": "gated",
                    "known_issue": None,
                    "composite_score": 0.75,
                    "datasets_evaluated": 1,
                    "datasets_total": 1,
                }
            ],
            "datasets": [
                {
                    "dataset": "mihic",
                    "task_type": "Tile classification",
                    "known_issue": None,
                    "champion_model": "uni2h",
                    "is_external": False,
                    "source_dataset": None,
                    "primary_metric_mode": "max",
                    "group_order": 0,
                }
            ],
            "results": [
                {
                    "model": "uni2h",
                    "dataset": "mihic",
                    "source": "live",
                    "primary_metric_name": "test_accuracy",
                    "primary_metric_value": 0.9,
                    "metrics": {"test_accuracy": 0.9},
                }
            ],
            "task_type_rankings": [
                {
                    "model": "uni2h",
                    "task_type": "Tile classification",
                    "average_rank": 1.0,
                }
            ],
        }

        frontend_json = to_frontend_json(data)

        assert frontend_json["models"] == [
            {
                "id": "uni2h",
                "name": "uni2h",
                "averageRank": 1.5,
                "accessTier": "gated",
                "knownIssue": None,
                "compositeScore": 0.75,
                "datasetsEvaluated": 1,
                "datasetsTotal": 1,
            }
        ]
        assert frontend_json["datasets"] == [
            {
                "id": "mihic",
                "name": "mihic",
                "taskType": "Tile classification",
                "knownIssue": None,
                "championModelId": "uni2h",
                "isExternal": False,
                "sourceDataset": None,
                "primaryMetricMode": "max",
                # None is the healthy case: this column reports one metric.
                # Populated as {metric: [models]} when a dataset's metric
                # changed mid-campaign and the column would otherwise rank
                # two incomparable metrics against each other -- see
                # `detect_mixed_primary_metrics`.
                "mixedMetrics": None,
                "groupOrder": 0,
            }
        ]
        assert frontend_json["results"] == [
            {
                "modelId": "uni2h",
                "datasetId": "mihic",
                "source": "live",
                "primaryMetricName": "test_accuracy",
                "value": 0.9,
                "metrics": {"test_accuracy": 0.9},
            }
        ]
        assert frontend_json["rankings"] == [
            {
                "modelId": "uni2h",
                "taskType": "Tile classification",
                "averageRank": 1.0,
            }
        ]

    def test_preserves_input_model_order(self):
        data = {
            "models": [
                {
                    "model": "second",
                    "average_rank": 2.0,
                    "access": None,
                    "known_issue": None,
                    "composite_score": None,
                    "datasets_evaluated": 0,
                    "datasets_total": 1,
                },
                {
                    "model": "first",
                    "average_rank": 1.0,
                    "access": None,
                    "known_issue": None,
                    "composite_score": None,
                    "datasets_evaluated": 0,
                    "datasets_total": 1,
                },
            ],
            "datasets": [],
            "results": [],
            "task_type_rankings": [],
        }

        frontend_json = to_frontend_json(data)

        assert [m["id"] for m in frontend_json["models"]] == ["second", "first"]


class TestWriteFrontendData:
    def test_writes_four_json_files(self, tmp_path):
        data = {
            "models": [
                {
                    "model": "uni2h",
                    "average_rank": 1.0,
                    "access": "gated",
                    "known_issue": None,
                    "composite_score": 0.9,
                    "datasets_evaluated": 1,
                    "datasets_total": 1,
                }
            ],
            "datasets": [
                {
                    "dataset": "mihic",
                    "task_type": "Tile classification",
                    "known_issue": None,
                    "champion_model": "uni2h",
                    "is_external": False,
                    "source_dataset": None,
                    "primary_metric_mode": "max",
                    "group_order": 0,
                }
            ],
            "results": [
                {
                    "model": "uni2h",
                    "dataset": "mihic",
                    "source": "live",
                    "primary_metric_name": "test_accuracy",
                    "primary_metric_value": 0.9,
                    "metrics": {},
                }
            ],
            "task_type_rankings": [
                {
                    "model": "uni2h",
                    "task_type": "Tile classification",
                    "average_rank": 1.0,
                }
            ],
        }

        write_frontend_data(data, tmp_path)

        assert (
            json.loads((tmp_path / "models.json").read_text())[0]["id"]
            == "uni2h"
        )
        assert (
            json.loads((tmp_path / "datasets.json").read_text())[0]["id"]
            == "mihic"
        )
        assert (
            json.loads((tmp_path / "results.json").read_text())[0]["modelId"]
            == "uni2h"
        )
        assert (
            json.loads((tmp_path / "rankings.json").read_text())[0]["modelId"]
            == "uni2h"
        )


class TestComputeTaskTypeRankings:
    def test_scopes_rank_to_one_task_type_at_a_time(self):
        df = pd.DataFrame([
            {
                "model": "a",
                "dataset": "mihic",
                "primary_metric_value": 0.9,
                "primary_metric_mode": "max",
            },
            {
                "model": "b",
                "dataset": "mihic",
                "primary_metric_value": 0.7,
                "primary_metric_mode": "max",
            },
            {
                "model": "a",
                "dataset": "cish",
                "primary_metric_value": 0.5,
                "primary_metric_mode": "max",
            },
            {
                "model": "b",
                "dataset": "cish",
                "primary_metric_value": 0.6,
                "primary_metric_mode": "max",
            },
        ])

        rankings = compute_task_type_rankings(df)

        tile_classification = {
            (r["model"], r["average_rank"])
            for r in rankings
            if r["task_type"] == "Tile classification"
        }
        assert tile_classification == {("a", 1.0), ("b", 2.0)}

        segmentation = {
            (r["model"], r["average_rank"])
            for r in rankings
            if r["task_type"] == "Segmentation"
        }
        assert segmentation == {("a", 2.0), ("b", 1.0)}

    def test_skips_datasets_with_no_registered_task_type(self):
        df = pd.DataFrame([
            {
                "model": "a",
                "dataset": "not_a_real_dataset",
                "primary_metric_value": 0.9,
                "primary_metric_mode": "max",
            },
        ])

        rankings = compute_task_type_rankings(df)

        assert rankings == []

    def test_excludes_model_missing_even_one_of_the_task_types_datasets(
        self,
    ):
        # Same 3-dataset task type -- model "b" has 2 of 3, a strict
        # majority, but completion is strict: missing even one dataset
        # excludes "b" from this task type's ranking entirely.
        df = pd.DataFrame([
            {
                "model": "a",
                "dataset": "lynsec_256_20X",
                "primary_metric_value": 0.9,
                "primary_metric_mode": "max",
            },
            {
                "model": "a",
                "dataset": "deepliif_256_20X",
                "primary_metric_value": 0.8,
                "primary_metric_mode": "max",
            },
            {
                "model": "a",
                "dataset": "deepliif_bc_256_20X",
                "primary_metric_value": 0.7,
                "primary_metric_mode": "max",
            },
            {
                "model": "b",
                "dataset": "lynsec_256_20X",
                "primary_metric_value": 0.99,
                "primary_metric_mode": "max",
            },
            {
                "model": "b",
                "dataset": "deepliif_256_20X",
                "primary_metric_value": 0.5,
                "primary_metric_mode": "max",
            },
        ])

        rankings = compute_task_type_rankings(df)

        models_ranked = {
            r["model"]
            for r in rankings
            if r["task_type"] == "Instance segmentation"
        }
        assert models_ranked == {"a"}

    def test_includes_model_with_full_coverage_of_the_task_types_datasets(
        self,
    ):
        # Same 3-dataset task type -- model "b" now has all 3, so it is
        # ranked alongside "a".
        df = pd.DataFrame([
            {
                "model": "a",
                "dataset": "lynsec_256_20X",
                "primary_metric_value": 0.9,
                "primary_metric_mode": "max",
            },
            {
                "model": "a",
                "dataset": "deepliif_256_20X",
                "primary_metric_value": 0.8,
                "primary_metric_mode": "max",
            },
            {
                "model": "a",
                "dataset": "deepliif_bc_256_20X",
                "primary_metric_value": 0.7,
                "primary_metric_mode": "max",
            },
            {
                "model": "b",
                "dataset": "lynsec_256_20X",
                "primary_metric_value": 0.99,
                "primary_metric_mode": "max",
            },
            {
                "model": "b",
                "dataset": "deepliif_256_20X",
                "primary_metric_value": 0.5,
                "primary_metric_mode": "max",
            },
            {
                "model": "b",
                "dataset": "deepliif_bc_256_20X",
                "primary_metric_value": 0.4,
                "primary_metric_mode": "max",
            },
        ])

        rankings = compute_task_type_rankings(df)

        models_ranked = {
            r["model"]
            for r in rankings
            if r["task_type"] == "Instance segmentation"
        }
        assert models_ranked == {"a", "b"}

    def test_single_dataset_task_type_requires_that_one_dataset(self):
        # "lysto_256" is the only Tile regression dataset -- strict
        # completion of 1 dataset means having that one result.
        df = pd.DataFrame([
            {
                "model": "a",
                "dataset": "lysto_256",
                "primary_metric_value": 0.9,
                "primary_metric_mode": "max",
            },
        ])

        rankings = compute_task_type_rankings(df)

        assert {(r["model"], r["task_type"]) for r in rankings} == {
            ("a", "Tile regression")
        }


class TestExternalTestSetsRankWithTheTrainedDatasets:
    """The page's rule: an external test set is a ranked column like any
    other, with the same weight as a trained dataset in the overall rank,
    the composite and its task type's rank. It counts once, and keeps its
    `is_external` flag and its primary in the datasets payload, from which
    the page draws the `ext` tag.
    """

    @pytest.fixture(autouse=True)
    def _isolate_from_committed_results(self, monkeypatch):
        import docs.leaderboard.build_data as build_module

        monkeypatch.setattr(
            build_module, "scan_committed_results", lambda *_, **__: {}
        )

    @staticmethod
    def _build(tmp_path, values):
        """`build_leaderboard_data` over adel runs, {model: (adel's own
        test kappa, its external her2match's)}.
        """
        run_outputs = tmp_path / "run_outputs"
        for model, (internal, external) in values.items():
            _write_final_results(
                run_outputs
                / "adel"
                / model
                / "run"
                / "20260101_000000"
                / "final_results.json",
                {
                    "internal_test_kappa": internal,
                    "test_her2match_kappa": external,
                },
            )
        return build_leaderboard_data(
            REPO_ROOT, run_outputs, allow_old_protocol=True
        )

    def test_external_column_has_a_trained_columns_weight_everywhere(
        self, tmp_path
    ):
        # adel ranks uni2h 1, virchow2 2, hibou_l 3; her2match virchow2 1,
        # hibou_l 2, uni2h 3. Rank sums 4, 3, 5 over the two columns.
        data = self._build(
            tmp_path,
            {
                "uni2h": (0.9, 0.1),
                "virchow2": (0.8, 0.9),
                "hibou_l": (0.7, 0.5),
            },
        )
        expected = {"uni2h": 2.0, "virchow2": 1.5, "hibou_l": 2.5}

        # Overall: the mean of the two ranks, each with the same weight,
        # which puts virchow2 first; over adel alone it would be second,
        # behind uni2h.
        assert [m["model"] for m in data["models"]] == [
            "virchow2",
            "uni2h",
            "hibou_l",
        ]
        by_model = {m["model"]: m for m in data["models"]}
        assert {m: by_model[m]["average_rank"] for m in expected} == expected
        # Min-max per column, then the mean: adel 1, 0.5, 0 and her2match
        # 0, 1, 0.5.
        assert {m: by_model[m]["composite_score"] for m in expected} == {
            "uni2h": 0.5,
            "virchow2": 0.75,
            "hibou_l": 0.25,
        }
        # Per task type: her2match is WSI classification, as adel is, and
        # weighs the same there; it gets no ranking of its own.
        assert {
            (r["task_type"], r["model"]): r["average_rank"]
            for r in data["task_type_rankings"]
        } == {("WSI classification", m): v for m, v in expected.items()}

        # The written files keep the flag the page tags `ext` from.
        out = tmp_path / "site_data"
        write_frontend_data(data, out)
        datasets = {
            d["id"]: d for d in json.loads((out / "datasets.json").read_text())
        }
        assert datasets["her2match"]["isExternal"] is True
        assert datasets["her2match"]["sourceDataset"] == "adel"
        assert datasets["adel"]["isExternal"] is False
        models = {
            m["id"]: m for m in json.loads((out / "models.json").read_text())
        }
        assert models["virchow2"]["averageRank"] == 1.5
        assert models["virchow2"]["datasetsTotal"] == 2
        rankings = json.loads((out / "rankings.json").read_text())
        assert {r["modelId"]: r["averageRank"] for r in rankings} == expected
        values = {
            (r["modelId"], r["datasetId"]): r["value"]
            for r in json.loads((out / "results.json").read_text())
        }
        assert values[("uni2h", "her2match")] == 0.1
        assert values[("hibou_l", "adel")] == 0.7


class TestLiveResultsAreOptIn:
    """`make page` reads $OUTPUT_DIR/results only with
    `--include-live-results`: an exported OUTPUT_DIR alone does not let an
    unpushed run there replace a committed result.
    """

    @pytest.fixture
    def captured(self, monkeypatch, tmp_path):
        import docs.leaderboard.build_data as build_module

        seen = {}

        def fake_build(repo_root, run_outputs, **kwargs):
            seen.update(run_outputs=run_outputs, **kwargs)
            return {"results": [], "models": []}

        monkeypatch.setattr(build_module, "build_leaderboard_data", fake_build)
        monkeypatch.setattr(
            build_module, "write_frontend_data", lambda *a: None
        )
        # A checkout of its own, apart from tmp_path itself so the
        # relative-OUTPUT_DIR test below still tells it from the cwd.
        repo = tmp_path / "repo"
        (repo / "docs" / "leaderboard" / "data").mkdir(parents=True)
        monkeypatch.setattr(build_module, "REPO_ROOT", repo)
        monkeypatch.setenv("OUTPUT_DIR", "/live/out")
        return build_module, seen

    def test_the_live_tree_is_not_read_by_default(self, captured):
        build_module, seen = captured
        build_module.main([])
        assert seen["run_outputs"] is None
        assert seen["allow_unattributed"] is False

    def test_include_live_results_reads_output_dir(self, captured):
        build_module, seen = captured
        build_module.main(["--include-live-results", "--allow-unattributed"])
        assert str(seen["run_outputs"]) == "/live/out/results"
        assert seen["allow_unattributed"] is True

    def test_a_relative_output_dir_is_the_checkouts(
        self, captured, tmp_path, monkeypatch
    ):
        """As `!output` and the benchmark read it, not against the working
        directory.
        """
        build_module, seen = captured
        monkeypatch.setenv("OUTPUT_DIR", "data/rel")
        monkeypatch.chdir(tmp_path)

        build_module.main(["--include-live-results"])

        assert seen["run_outputs"] == (
            build_module.REPO_ROOT / "data" / "rel" / "results"
        )


class TestAttributionOnTheBoard:
    def test_an_unattributed_commit_is_left_out_with_its_reason(self, tmp_path):
        from sepia.logging import PROTOCOL_VERSION

        payload = {
            "metrics": {
                "test_accuracy": 0.9,
                "provenance": {
                    "protocol_version": PROTOCOL_VERSION,
                    **_ATTRIBUTION,
                    "git_dirty": True,
                },
            },
            "run_timestamp": "b",
        }
        _write_final_results(
            tmp_path / "mihic" / "uni2h" / "final_results.json", payload
        )

        with pytest.warns(UserWarning, match=r"mihic/uni2h \(unattributed"):
            assert scan_committed_results(tmp_path) == {}
        assert scan_committed_results(tmp_path, False, True) == {
            ("uni2h", "mihic"): {
                **payload,
            }
        }

    def test_the_code_behind_the_board_is_printed_and_two_trees_warned(
        self, monkeypatch, capsys
    ):
        import docs.leaderboard.build_data as build_module

        def entry(tree):
            return {
                "metrics": {
                    "test_accuracy": 0.9,
                    "provenance": {"git_commit": "c1", "git_code_tree": tree},
                },
                "run_timestamp": "a",
                "source": "published",
            }

        monkeypatch.setattr(
            build_module,
            "scan_committed_results",
            lambda *_, **__: {
                ("uni2h", "mihic"): entry("t1"),
                ("uni2h", "her2_ihc_40x"): entry("t2"),
            },
        )

        with pytest.warns(UserWarning, match="2 different code trees"):
            build_leaderboard_data(REPO_ROOT, None)

        out = capsys.readouterr().out
        assert "commit c1  git_code_tree t1: 1 pair(s)" in out
        assert "commit c1  git_code_tree t2: 1 pair(s)" in out
