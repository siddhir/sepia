import json
import math
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from leaderboard.ranking import (
    MasterConfigHelper,
    _resolve_primary_metric,
    across_task_tests,
    average_rank,
    board_order,
    code_provenance_summary,
    detect_mixed_primary_metrics,
    explode_pair_metrics,
    find_latest_final_results,
    is_smoke_result,
    leaderboard_pivot,
    load_manifest_pairs,
    normalized_ranking,
    rank_complete_models,
    result_exclusion_reason,
    select_final_results,
)
from sepia.analysis.multiplicity import holm
from sepia.logging import PROTOCOL_VERSION

#: What a current-protocol run must record to stand for its pair: a frozen
#: copy of a clean, known commit.
_ATTRIBUTION = {
    "frozen_code_dir": "/scratch/sepia/src/20260101_000000-abc",
    "git_commit": "abc",
    "git_dirty": False,
}


class TestLoadManifestPairs:
    def test_is_the_registry_matrix(self, tmp_path):
        pairs = load_manifest_pairs(tmp_path)

        from leaderboard.registry import DATASETS, MODELS

        assert pairs == [(m, d) for m in MODELS for d in DATASETS]


class TestFindLatestFinalResults:
    def test_returns_none_when_dataset_model_dir_missing(self, tmp_path):
        assert find_latest_final_results(tmp_path, "mihic", "uni2h") is None

    @staticmethod
    def _write_run(run_dir, protocol=PROTOCOL_VERSION, run_kind=None, **m):
        provenance = {"protocol_version": protocol, **_ATTRIBUTION}
        if run_kind is not None:
            provenance["run_kind"] = run_kind
        run_dir.mkdir(parents=True)
        (run_dir / "final_results.json").write_text(
            json.dumps({**m, "provenance": provenance})
        )

    def test_finds_nested_final_results(self, tmp_path):
        nested = tmp_path / "mihic" / "uni2h" / "exp" / "20260101_000000"
        self._write_run(nested)

        result = find_latest_final_results(tmp_path, "mihic", "uni2h")

        assert result == nested / "final_results.json"

    def test_skips_the_committed_result_of_a_shared_tree(self, tmp_path):
        """With the default OUTPUT_DIR the run outputs and the committed
        results share `data/out/results/`: the pair's own
        `final_results.json` is the committed one, never a run, even when
        old protocols are let in.
        """
        pair = tmp_path / "mihic" / "uni2h"
        pair.mkdir(parents=True)
        (pair / "final_results.json").write_text(
            json.dumps({
                "metrics": {"acc": 0.9},
                "run_timestamp": "20991231_000000",
                "source": "cluster",
            })
        )

        selection = select_final_results(
            tmp_path, "mihic", "uni2h", allow_old_protocol=True
        )
        assert selection.path is None
        assert selection.excluded == []

        self._write_run(pair / "cls" / "exp" / "20260101_000000")
        result = find_latest_final_results(tmp_path, "mihic", "uni2h")
        assert result == pair / "cls" / "exp" / "20260101_000000" / (
            "final_results.json"
        )

    def test_picks_the_latest_timestamp_when_multiple_runs(self, tmp_path):
        base = tmp_path / "mihic" / "uni2h" / "exp"
        for ts in ("20260101_000000", "20260215_120000", "20260103_000000"):
            self._write_run(base / ts)

        result = find_latest_final_results(tmp_path, "mihic", "uni2h")

        assert "20260215_120000" in str(result)

    def test_orders_by_timestamp_not_by_experiment_name(self, tmp_path):
        # A whole-path sort compared `concat` < `cls`... and
        # took the run under the name sorting last, not the newest run.
        base = tmp_path / "mihic" / "uni2h"
        self._write_run(base / "zzz_old_name" / "20260101_000000")
        self._write_run(base / "aaa_new_name" / "20260301_000000")

        result = find_latest_final_results(tmp_path, "mihic", "uni2h")

        assert "aaa_new_name" in str(result)

    def test_same_second_suffixes_order_numerically(self, tmp_path):
        base = tmp_path / "mihic" / "uni2h" / "exp"
        for ts in ("20260101_000000-9", "20260101_000000-10"):
            self._write_run(base / ts)

        result = find_latest_final_results(tmp_path, "mihic", "uni2h")

        assert result.parent.name == "20260101_000000-10"

    def test_an_old_protocol_run_never_stands_for_a_pair(self, tmp_path):
        # A rerun that crashed must not surface the pair's
        # older-protocol number. Every committed result has protocol null.
        base = tmp_path / "mihic" / "uni2h" / "exp"
        self._write_run(base / "20260101_000000", protocol=None, acc=0.1)

        assert find_latest_final_results(tmp_path, "mihic", "uni2h") is None
        selection = select_final_results(tmp_path, "mihic", "uni2h")
        assert selection.path is None
        assert [r for _, r in selection.excluded] == [
            f"protocol None, not {PROTOCOL_VERSION!r}"
        ]

    def test_a_newer_old_protocol_run_is_passed_over(self, tmp_path):
        base = tmp_path / "mihic" / "uni2h" / "exp"
        self._write_run(base / "20260101_000000")
        self._write_run(base / "20260301_000000", protocol="2026-09-25")

        result = find_latest_final_results(tmp_path, "mihic", "uni2h")

        assert result.parent.name == "20260101_000000"

    def test_allow_old_protocol_takes_the_latest_run_whatever_its_protocol(
        self, tmp_path
    ):
        base = tmp_path / "mihic" / "uni2h" / "exp"
        self._write_run(base / "20260101_000000")
        self._write_run(base / "20260301_000000", protocol=None)
        (base / "20260401_000000").mkdir()
        (base / "20260401_000000" / "final_results.json").write_text("{}")

        result = find_latest_final_results(
            tmp_path, "mihic", "uni2h", allow_old_protocol=True
        )

        assert result.parent.name == "20260401_000000"

    def test_an_ablation_run_never_stands_for_a_pair(self, tmp_path):
        base = tmp_path / "mihic" / "uni2h" / "exp"
        self._write_run(base / "20260101_000000")
        self._write_run(base / "20260301_000000", run_kind="ablation")

        for allow in (False, True):
            result = find_latest_final_results(
                tmp_path, "mihic", "uni2h", allow_old_protocol=allow
            )
            assert result.parent.name == "20260101_000000"

    @staticmethod
    def _write(run_dir, smoke: bool) -> None:
        """A minimal final_results.json with the provenance a real run
        records; `smoke=True` layers `_smoke_override.yaml` in, exactly as
        a smoke master does for every dataset.
        """
        layers = ["/x/mihic_1_reference.yaml", "/x/mihic_2_client.yaml"]
        if smoke:
            layers.append("/x/datasets/_smoke_override.yaml")
        run_dir.mkdir(parents=True)
        (run_dir / "final_results.json").write_text(
            json.dumps({
                "mpq": 0.1,
                "provenance": {
                    **_ATTRIBUTION,
                    "git_commit": None if smoke else "abc",
                    "protocol_version": PROTOCOL_VERSION,
                    "config": {"mihic": {"configs": layers}},
                },
            })
        )

    def test_smoke_run_is_recognised_from_its_config_layers(self, tmp_path):
        # A smoke run written into the real tree would otherwise reach the
        # leaderboard whenever it is the lexically-last run. The recogniser
        # must not rely on git_commit being null (a real run without
        # BENCH_GIT_COMMIT records null too) but on the `_smoke_override`
        # layer only a smoke config carries.
        self._write(tmp_path / "a", smoke=True)
        self._write(tmp_path / "b", smoke=False)
        assert is_smoke_result(tmp_path / "a" / "final_results.json")
        assert not is_smoke_result(tmp_path / "b" / "final_results.json")

    def test_an_unreadable_file_is_not_treated_as_smoke(self, tmp_path):
        bad = tmp_path / "final_results.json"
        bad.write_text("{not json")
        assert not is_smoke_result(bad)

    def test_latest_skips_a_newer_smoke_run(self, tmp_path):
        base = tmp_path / "lynsec_256_20X" / "pathryoshka_b" / "benchmark"
        self._write(base / "20260909_150024", smoke=True)  # smoke, newer
        self._write(base / "20260909_140000", smoke=False)  # real, older

        result = find_latest_final_results(
            tmp_path, "lynsec_256_20X", "pathryoshka_b"
        )

        assert result is not None and "20260909_140000" in str(result)

    def test_only_smoke_runs_means_no_result(self, tmp_path):
        base = tmp_path / "lynsec_256_20X" / "pathryoshka_b" / "benchmark"
        self._write(base / "20260909_150024", smoke=True)

        assert (
            find_latest_final_results(
                tmp_path, "lynsec_256_20X", "pathryoshka_b"
            )
            is None
        )


def _current(**provenance) -> dict:
    """A current-protocol result, attributed unless `provenance` says
    otherwise.
    """
    return {
        "acc": 0.5,
        "provenance": {
            "protocol_version": PROTOCOL_VERSION,
            "run_kind": "benchmark",
            **_ATTRIBUTION,
            **provenance,
        },
    }


class TestAttributionDecidesSelection:
    """A current-protocol result stands for its pair only
    when it ran from a frozen copy of a clean, known commit.
    """

    @staticmethod
    def _run(base, stamp, payload):
        run_dir = base / stamp
        run_dir.mkdir(parents=True)
        (run_dir / "final_results.json").write_text(json.dumps(payload))

    def test_an_attributed_run_stands(self):
        assert result_exclusion_reason(_current()) is None

    def test_partial_external_evaluation_cannot_replace_complete_result(
        self, tmp_path
    ):
        base = tmp_path / "adel" / "squall" / "cls"
        full = _current()
        full["provenance"]["config"] = {
            "declared_external_test_datasets": [
                "her2match",
                "her2_scanner_gt450",
                "her2_scanner_at2",
            ],
            "evaluated_external_test_datasets": [
                "her2match",
                "her2_scanner_gt450",
                "her2_scanner_at2",
            ],
        }
        partial = _current()
        partial["provenance"]["config"] = {
            "declared_external_test_datasets": [
                "her2match",
                "her2_scanner_gt450",
                "her2_scanner_at2",
            ],
            "evaluated_external_test_datasets": ["her2match"],
            "external_test_selection": ["her2match"],
        }
        self._run(base, "20261101_000000", full)
        self._run(base, "20261102_000000", partial)

        selection = select_final_results(tmp_path, "adel", "squall")

        assert selection.path.parent.name == "20261101_000000"
        assert {
            path.parent.name: reason for path, reason in selection.excluded
        }["20261102_000000"] == "partial external-test selection"

    def test_old_partial_selection_without_declaration_is_excluded(self):
        payload = _current()
        payload["provenance"]["config"] = {
            "external_test_selection": ["her2match"]
        }
        assert result_exclusion_reason(payload) == (
            "external-test selection lacks a complete declaration"
        )

    @pytest.mark.parametrize(
        ("provenance", "reason"),
        [
            ({"frozen_code_dir": None}, "no frozen_code_dir"),
            ({"frozen_code_dir": ""}, "no frozen_code_dir"),
            ({"git_dirty": True}, "git_dirty is True"),
            ({"git_dirty": None}, "git_dirty is None, not False"),
            ({"git_dirty": "false"}, "git_dirty is 'false', not False"),
            ({"git_commit": None}, "no git_commit"),
            ({"git_commit": ""}, "no git_commit"),
            # The submit-time overrides.
            ({"git_unpushed": True}, "unpushed commit"),
            (
                {
                    "python_env_sha256": "b" * 64,
                    "python_env_sha256_at_submit": "a" * 64,
                    "allow_env_drift": True,
                },
                "Python environment changed since submit",
            ),
        ],
    )
    def test_each_attribution_gap_is_a_readable_reason(
        self, provenance, reason
    ):
        got = result_exclusion_reason(_current(**provenance))
        assert got is not None and got.startswith("unattributed: ")
        assert reason in got

    @pytest.mark.parametrize(
        "provenance",
        [
            {"git_unpushed": False},
            {"git_unpushed": None},
            {
                "python_env_sha256": "a" * 64,
                "python_env_sha256_at_submit": "a" * 64,
            },
            # A local run records no submit-time digest to compare with.
            {
                "python_env_sha256": "a" * 64,
                "python_env_sha256_at_submit": None,
            },
        ],
    )
    def test_a_pushed_commit_in_its_own_environment_stands(self, provenance):
        assert result_exclusion_reason(_current(**provenance)) is None

    def test_allow_unattributed_admits_them(self):
        payload = _current(frozen_code_dir=None, git_dirty=True)
        assert result_exclusion_reason(payload, allow_unattributed=True) is None

    def test_allow_old_protocol_does_not_admit_an_unattributed_current_run(
        self,
    ):
        payload = _current(git_dirty=True)
        assert result_exclusion_reason(payload, allow_old_protocol=True)

    def test_allow_old_protocol_admits_a_run_without_an_attribution_record(
        self,
    ):
        # An old-protocol run records no frozen_code_dir or git_dirty.
        old = {"acc": 0.5, "provenance": {"git_commit": "abc"}}
        assert result_exclusion_reason(old, allow_old_protocol=True) is None
        assert result_exclusion_reason(old).startswith("protocol None")

    def test_an_unattributed_newer_run_does_not_replace_the_frozen_one(
        self, tmp_path
    ):
        # An ad-hoc run from the live checkout on a node without git (0.91)
        # and a BENCH_ALLOW_DIRTY run (0.95) must not win over the frozen,
        # clean run (0.80) by being newer.
        base = tmp_path / "mihic" / "uni2h" / "cls"
        self._run(base, "20261010_120000", {**_current(), "acc": 0.80})
        self._run(
            base,
            "20261012_090000",
            {
                **_current(
                    git_commit=None, git_dirty=None, frozen_code_dir=None
                ),
                "acc": 0.91,
            },
        )
        self._run(
            base,
            "20261011_090000",
            {
                **_current(git_commit="bbbb-dirty", git_dirty=True),
                "acc": 0.95,
            },
        )

        selection = select_final_results(tmp_path, "mihic", "uni2h")

        assert selection.path.parent.name == "20261010_120000"
        reasons = {p.parent.name: r for p, r in selection.excluded}
        assert reasons["20261012_090000"].startswith("unattributed: no frozen")
        assert reasons["20261011_090000"] == (
            "unattributed: git_dirty is True (edited tree)"
        )
        lax = find_latest_final_results(
            tmp_path, "mihic", "uni2h", allow_unattributed=True
        )
        assert lax.parent.name == "20261012_090000"

    def test_only_unattributed_runs_means_no_result(self, tmp_path):
        base = tmp_path / "mihic" / "uni2h" / "cls"
        self._run(base, "20261010_120000", _current(frozen_code_dir=None))

        assert find_latest_final_results(tmp_path, "mihic", "uni2h") is None


class TestUseFakeNeverStands:
    """A run on synthetic data never stands for a pair,
    whatever the flags.
    """

    @pytest.mark.parametrize("old", [False, True])
    @pytest.mark.parametrize("unattributed", [False, True])
    def test_a_use_fake_result_is_excluded(self, old, unattributed):
        current = _current(config={"use_fake": True, "dataset": {}})
        legacy = {"provenance": {"config": {"use_fake": True}}}
        for payload in (current, legacy):
            reason = result_exclusion_reason(
                payload,
                allow_old_protocol=old,
                allow_unattributed=unattributed,
            )
            assert reason == "use_fake: true (synthetic data)"

    def test_use_fake_false_is_no_reason(self):
        assert (
            result_exclusion_reason(_current(config={"use_fake": False}))
            is None
        )

    def test_a_newer_fake_run_is_passed_over(self, tmp_path):
        base = tmp_path / "mihic" / "uni2h" / "cls"
        for stamp, fake in (
            ("20261010_120000", False),
            ("20261011_120000", True),
        ):
            run_dir = base / stamp
            run_dir.mkdir(parents=True)
            (run_dir / "final_results.json").write_text(
                json.dumps(_current(config={"use_fake": fake}))
            )

        result = find_latest_final_results(
            tmp_path,
            "mihic",
            "uni2h",
            allow_old_protocol=True,
            allow_unattributed=True,
        )

        assert result.parent.name == "20261010_120000"


class TestCodeProvenanceSummary:
    def test_counts_commits_and_code_trees(self):
        def payload(commit, **trees):
            return {"provenance": {"git_commit": commit, **trees}}

        payloads = {
            ("a", "mihic"): payload("c1", git_code_tree="t1", git_tree="x1"),
            # Another push commit, same code: one code tree.
            ("b", "mihic"): payload("c2", git_code_tree="t1", git_tree="x2"),
            ("c", "mihic"): payload("c2", git_code_tree="t1", git_tree="x2"),
        }

        lines, n_trees = code_provenance_summary(payloads)

        assert n_trees == 1
        assert lines[0] == (
            "3 pair(s) from 2 distinct (git_commit, code tree) and 1 code "
            "tree(s):"
        )
        assert lines[1] == "  commit c2  git_code_tree t1: 2 pair(s)"
        assert lines[2] == "  commit c1  git_code_tree t1: 1 pair(s)"

    def test_falls_back_to_git_tree_and_counts_a_missing_tree(self):
        payloads = {
            ("a", "mihic"): {
                "provenance": {"git_commit": "c1", "git_code_tree": "t1"}
            },
            ("b", "mihic"): {
                "provenance": {"git_commit": "c1", "git_tree": "t1"}
            },
            ("c", "mihic"): {"acc": 0.5},
        }

        lines, n_trees = code_provenance_summary(payloads)

        # The same sha under the two keys hashes different trees.
        assert n_trees == 3
        assert "  commit c1  git_tree t1: 1 pair(s)" in lines
        assert "  commit none  no code tree: 1 pair(s)" in lines
        assert lines[-1] == (
            "  1 pair(s) recorded no code tree, so whether they ran the same "
            "code is unknown."
        )

    def test_results_without_a_code_tree_count_one_tree_per_commit(self):
        # Eleven dirty commits with no recorded tree
        # read as "1 code tree(s)", and the one-tree check passed.
        payloads = {
            (f"m{i}", "mihic"): {"provenance": {"git_commit": f"c{i % 2}"}}
            for i in range(4)
        }

        lines, n_trees = code_provenance_summary(payloads)

        assert n_trees == 2
        assert lines[-1].startswith("  4 pair(s) recorded no code tree")

    def test_shortens_shas_and_keeps_a_dirty_suffix(self):
        sha = "0123456789abcdef0123"
        payloads = {
            ("a", "mihic"): {
                "provenance": {"git_commit": f"{sha}-dirty", "git_tree": sha}
            }
        }

        lines, _ = code_provenance_summary(payloads)

        assert lines[1] == (
            "  commit 0123456789ab-dirty  git_tree 0123456789ab: 1 pair(s)"
        )


class TestMasterConfigHelperAndExplode:
    """Uses the real repo's leaderboard/configs/master.yaml -- these datasets
    and their external_test_dataset/monitor_metric declarations are the
    actual source of truth, not something to fake.
    """

    @pytest.fixture
    def config_helper(self):
        repo_root = Path(__file__).resolve().parents[2]
        return MasterConfigHelper(repo_root)

    def test_deepliif_256_20x_declares_one_external_test_set(
        self, config_helper
    ):
        # pan_tumor_tlymph is not an external test: its ground truth is
        # click points, so it is a standalone PointDetectionTask entry
        # with its own train/val/test rather than an eval-only external
        # test of a Ki-67 mask-trained head.
        keys = config_helper.external_test_keys("deepliif_256_20X")
        assert set(keys) == {"deepliif_bc_256_20X"}

    def test_mihic_has_no_external_test_sets(self, config_helper):
        assert config_helper.external_test_keys("mihic") == []

    def test_primary_metric_matches_reference_config(self, config_helper):
        assert config_helper.primary_metric("deepliif_256_20X") == (
            "mpq",
            "max",
        )

    def test_primary_metric_falls_back_to_loss_min_when_unset(
        self, config_helper
    ):
        # cish's reference config declares neither monitor_metric nor mode.
        assert config_helper.primary_metric("cish") == ("loss", "min")

    def test_primary_metric_reflects_the_declared_training_monitor_metric(
        self, config_helper
    ):
        # lysto_256's reference config declares "mae"/"min" for early
        # stopping -- this reads that declaration as-is. The leaderboard's
        # own override to qwk/max (see test_explode_lysto_prefers_qwk_over_
        # mae below) lives only in explode_pair_metrics, not here.
        assert config_helper.primary_metric("lysto_256") == ("mae", "min")

    def test_explode_simple_dataset_no_external_sets(self, config_helper):
        # mihic's monitor_metric defaults to "loss" -- since "accuracy" is
        # also present, that should be preferred as the primary metric
        # instead (see test_prefers_real_metric_over_loss below).
        metrics = {
            "val_loss": 0.5,
            "val_accuracy": 0.8,
            "test_loss": 0.4,
            "test_accuracy": 0.85,
        }

        rows = explode_pair_metrics("uni2h", "mihic", metrics, config_helper)

        assert len(rows) == 1
        assert rows[0]["dataset"] == "mihic"
        assert rows[0]["is_external"] is False
        assert rows[0]["accuracy"] == 0.85
        assert rows[0]["primary_metric_name"] == "accuracy"
        assert rows[0]["primary_metric_mode"] == "max"
        assert rows[0]["primary_metric_value"] == 0.85

    def test_bare_unprefixed_keys_are_picked_up_for_no_external_test_sets(
        self, config_helper
    ):
        """Runner._run_single_split's plain-test branch (no external test
        keys) writes its test-time metrics as bare, unprefixed keys (e.g.
        "accuracy", "accuracy_seed_mean") rather than "test_"-prefixed
        ones -- this must resolve those instead of leaving
        primary_metric_value as NaN.
        """
        metrics = {
            "val_loss": 0.5,
            "val_accuracy": 0.8,
            "accuracy": 0.85,
            "accuracy_seed_mean": 0.849,
            "accuracy_seed_std": 0.001,
        }

        rows = explode_pair_metrics("uni2h", "mihic", metrics, config_helper)

        assert len(rows) == 1
        assert rows[0]["accuracy"] == 0.85
        assert rows[0]["accuracy_seed_mean"] == 0.849
        assert rows[0]["accuracy_seed_std"] == 0.001
        assert rows[0]["primary_metric_name"] == "accuracy"
        assert rows[0]["primary_metric_value"] == 0.85

    def test_seed_variance_keys_do_not_affect_primary_metric(
        self, config_helper
    ):
        # New per-seed variance keys (Runner._aggregate_metrics with
        # suffix="seed_") sit alongside the real test metric in
        # final_results.json. primary_metric_name is always a plain
        # declared metric name (or one of _LOSS_FALLBACK_METRICS), never a
        # "_seed_mean"/"_seed_std" variant, so these are inert extra
        # columns -- this pins that down instead of leaving it assumed.
        metrics = {
            "val_loss": 0.5,
            "val_accuracy": 0.8,
            "test_loss": 0.4,
            "test_accuracy": 0.85,
            "test_accuracy_seed_mean": 0.83,
            "test_accuracy_seed_std": 0.02,
        }

        rows = explode_pair_metrics("uni2h", "mihic", metrics, config_helper)

        assert rows[0]["accuracy"] == 0.85
        assert rows[0]["primary_metric_name"] == "accuracy"
        assert rows[0]["primary_metric_value"] == 0.85
        assert rows[0]["accuracy_seed_mean"] == 0.83
        assert rows[0]["accuracy_seed_std"] == 0.02

    def test_explode_cross_dataset_produces_one_row_per_external_set(
        self, config_helper
    ):
        metrics = {
            "val_loss": 0.3,
            "internal_test_mpq": 0.7,
            "internal_test_dice": 0.6,
            "test_deepliif_bc_256_20X_mpq": 0.5,
        }

        rows = explode_pair_metrics(
            "uni2h", "deepliif_256_20X", metrics, config_helper
        )

        by_ds = {r["dataset"]: r for r in rows}
        assert set(by_ds) == {
            "deepliif_256_20X",
            "deepliif_bc_256_20X",
        }
        assert by_ds["deepliif_256_20X"]["is_external"] is False
        assert by_ds["deepliif_256_20X"]["primary_metric_value"] == 0.7
        assert by_ds["deepliif_bc_256_20X"]["is_external"] is True
        assert by_ds["deepliif_bc_256_20X"]["primary_metric_value"] == 0.5

    def test_external_set_skipped_when_its_metrics_are_absent(
        self, config_helper
    ):
        # deepliif_bc_256_20X's block missing entirely -- e.g. that external
        # eval failed/was skipped for this particular run.
        metrics = {
            "internal_test_mpq": 0.7,
        }

        rows = explode_pair_metrics(
            "uni2h", "deepliif_256_20X", metrics, config_helper
        )

        assert "deepliif_bc_256_20X" not in {r["dataset"] for r in rows}

    def test_prefers_real_metric_over_loss_for_wsi_classification(
        self, config_helper
    ):
        # her2match's monitor_metric also defaults to "loss".
        metrics = {"test_loss": 0.6, "test_accuracy": 0.7, "test_f1": 0.65}

        rows = explode_pair_metrics(
            "uni2h", "her2match", metrics, config_helper
        )

        assert rows[0]["primary_metric_name"] == "accuracy"
        assert rows[0]["primary_metric_mode"] == "max"
        assert rows[0]["primary_metric_value"] == 0.7

    def test_keeps_loss_when_no_better_metric_is_present(self, config_helper):
        metrics = {"test_loss": 0.6}  # nothing else to fall back to

        rows = explode_pair_metrics("uni2h", "mihic", metrics, config_helper)

        assert rows[0]["primary_metric_name"] == "loss"
        assert rows[0]["primary_metric_mode"] == "min"
        assert rows[0]["primary_metric_value"] == 0.6

    def test_does_not_override_an_explicitly_declared_non_loss_metric(
        self, config_helper
    ):
        # endonuke declares monitor_metric=mf1 explicitly -- even though
        # "accuracy" (earlier in the fallback priority list) is present, it
        # must not hijack an explicitly-declared real metric.
        metrics = {"test_mf1": 0.8, "test_accuracy": 0.5}

        rows = explode_pair_metrics("uni2h", "endonuke", metrics, config_helper)

        assert rows[0]["primary_metric_name"] == "mf1"
        assert rows[0]["primary_metric_value"] == 0.8

    def test_explode_lysto_prefers_qwk_over_mae(self, config_helper):
        # lysto_256 declares monitor_metric="mae" (min) for training, but
        # the leaderboard reports qwk (max) -- see
        # _PRIMARY_METRIC_OVERRIDES. Its counts are binned into an ordered
        # scale, so it falls under the same ordinal rule as the HER2
        # cohorts. `spearman` is present in the row too, which is what
        # makes this test meaningful rather than tautological.
        metrics = {
            "test_mae": 2.1,
            "test_rmse": 3.0,
            "test_r2": 0.7,
            "test_spearman": 0.68,
            "test_qwk": 0.74,
        }

        rows = explode_pair_metrics(
            "uni2h", "lysto_256", metrics, config_helper
        )

        assert rows[0]["primary_metric_name"] == "qwk"
        assert rows[0]["primary_metric_mode"] == "max"
        assert rows[0]["primary_metric_value"] == 0.74
        # spearman is still reported, just not as the primary.
        assert rows[0]["spearman"] == 0.68

    def test_explode_lysto_falls_back_to_mae_when_qwk_absent(
        self, config_helper
    ):
        # An older/incomplete result missing qwk shouldn't crash or silently
        # report a None primary metric -- fall back to the declared mae.
        metrics = {"test_mae": 2.1}

        rows = explode_pair_metrics(
            "uni2h", "lysto_256", metrics, config_helper
        )

        assert rows[0]["primary_metric_name"] == "mae"
        assert rows[0]["primary_metric_mode"] == "min"
        assert rows[0]["primary_metric_value"] == 2.1


class TestResolvePrimaryMetric:
    def test_dataset_override_does_not_affect_other_datasets(self):
        row = {"dataset": "endonuke", "mae": 2.1}

        name, mode = _resolve_primary_metric(row, "mae", "min")

        assert (name, mode) == ("mae", "min")


class TestDetectMixedPrimaryMetrics:
    """A dataset column must report ONE metric.

    `_resolve_primary_metric` applies an override only when the row
    carries that metric, which makes the resolved metric a property of the
    row rather than of the column. So a dataset whose metric changes
    part-way through a campaign silently ends up ranking the models re-run
    afterwards against everyone else on a different metric: a column where
    some models carry `kappa` and the rest only `balanced_accuracy` would
    rank them all together.
    """

    @staticmethod
    def _rows(*specs):
        return pd.DataFrame([
            {
                "model": model,
                "dataset": dataset,
                "primary_metric_name": metric,
                "primary_metric_mode": "max",
                "primary_metric_value": value,
            }
            for model, dataset, metric, value in specs
        ])

    def test_homogeneous_column_is_not_flagged(self):
        df = self._rows(
            ("m1", "mihic", "balanced_accuracy", 0.83),
            ("m2", "mihic", "balanced_accuracy", 0.79),
        )

        assert detect_mixed_primary_metrics(df) == {}

    def test_reports_the_split_and_who_is_on_each_metric(self):
        df = self._rows(
            ("uni2h", "her2_ihc_40x", "kappa", 0.83),
            ("hibou_b", "her2_ihc_40x", "kappa", 0.86),
            ("genbio_pathfm", "her2_ihc_40x", "balanced_accuracy", 0.94),
        )

        assert detect_mixed_primary_metrics(df) == {
            "her2_ihc_40x": {
                "balanced_accuracy": ["genbio_pathfm"],
                "kappa": ["hibou_b", "uni2h"],
            }
        }

    def test_a_missing_value_is_absence_not_disagreement(self):
        """An unrun pair has no metric, so it cannot conflict with one.
        Counting it would flag every column that has a gap in it.
        """
        df = self._rows(
            ("m1", "mihic", "balanced_accuracy", 0.83),
            ("m2", "mihic", "kappa", None),
        )

        assert detect_mixed_primary_metrics(df) == {}

    def test_datasets_are_judged_independently(self):
        df = self._rows(
            ("m1", "her2_ihc_40x", "kappa", 0.83),
            ("m2", "her2_ihc_40x", "balanced_accuracy", 0.94),
            ("m1", "mihic", "balanced_accuracy", 0.80),
            ("m2", "mihic", "balanced_accuracy", 0.81),
        )

        assert set(detect_mixed_primary_metrics(df)) == {"her2_ihc_40x"}

    def test_empty_frame_is_handled(self):
        assert detect_mixed_primary_metrics(pd.DataFrame()) == {}

    def test_pivot_warns_rather_than_failing_the_build(self):
        """Every consumer -- the site build, the page, the status
        printers -- has to keep working on a mid-campaign tree, so this
        warns and still returns a pivot.
        """
        df = self._rows(
            ("m1", "her2_ihc_40x", "kappa", 0.83),
            ("m2", "her2_ihc_40x", "balanced_accuracy", 0.94),
        )

        with pytest.warns(UserWarning, match="mixes primary metrics"):
            pivot, _ = leaderboard_pivot(df)

        assert pivot.loc["m1", "her2_ihc_40x"] == pytest.approx(0.83)

    def test_a_clean_pivot_warns_about_nothing(self):
        df = self._rows(
            ("m1", "mihic", "balanced_accuracy", 0.83),
            ("m2", "mihic", "balanced_accuracy", 0.79),
        )

        with warnings.catch_warnings():
            warnings.simplefilter("error")
            leaderboard_pivot(df)


class TestNormalizedRanking:
    def test_ranks_model_better_on_both_metrics_highest(self):
        pivot = pd.DataFrame(
            {"mihic": [0.3, 0.9], "deepliif_256_20X": [0.7, 0.3]},
            index=["uni2h", "tiny_backbone"],
        )
        mode_by_dataset = pd.Series({"mihic": "min", "deepliif_256_20X": "max"})

        ranking = normalized_ranking(pivot, mode_by_dataset)

        assert ranking.idxmax() == "uni2h"
        assert ranking.idxmin() == "tiny_backbone"

    def test_single_model_column_does_not_raise(self):
        pivot = pd.DataFrame({"mihic": [0.5]}, index=["uni2h"])
        mode_by_dataset = pd.Series({"mihic": "min"})

        ranking = normalized_ranking(pivot, mode_by_dataset)

        assert ranking["uni2h"] == 1.0

    def test_missing_value_column_does_not_raise(self):
        pivot = pd.DataFrame(
            {"mihic": [0.5, float("nan")]}, index=["uni2h", "tiny_backbone"]
        )
        mode_by_dataset = pd.Series({"mihic": "min"})

        ranking = normalized_ranking(pivot, mode_by_dataset)

        assert not ranking.empty


class TestAverageRank:
    def test_averages_per_dataset_ranks_direction_aware(self):
        pivot = pd.DataFrame(
            {
                "mihic": [0.9, 0.5, 0.7],  # max mode: uni2h 1st, virchow 3rd
                "deepliif_256_20X": [
                    0.2,
                    0.1,
                    0.3,
                ],  # min mode: virchow 1st, uni2h 2nd
            },
            index=["uni2h", "virchow", "tiny_backbone"],
        )
        mode_by_dataset = pd.Series({"mihic": "max", "deepliif_256_20X": "min"})

        ranking = average_rank(pivot, mode_by_dataset)

        assert ranking["uni2h"] == pytest.approx((1 + 2) / 2)
        assert ranking["virchow"] == pytest.approx((3 + 1) / 2)
        assert ranking["tiny_backbone"] == pytest.approx((2 + 3) / 2)
        # Sorted ascending: lower average rank (better) comes first.
        assert list(ranking.index)[0] in {"uni2h", "virchow"}

    def test_missing_value_excluded_from_that_column_and_average(self):
        pivot = pd.DataFrame(
            {"mihic": [0.5, float("nan")]}, index=["uni2h", "tiny_backbone"]
        )
        mode_by_dataset = pd.Series({"mihic": "min"})

        ranking = average_rank(pivot, mode_by_dataset)

        assert ranking["uni2h"] == 1.0
        assert pd.isna(ranking["tiny_backbone"])

    def test_single_model_column_does_not_raise(self):
        pivot = pd.DataFrame({"mihic": [0.5]}, index=["uni2h"])
        mode_by_dataset = pd.Series({"mihic": "min"})

        ranking = average_rank(pivot, mode_by_dataset)

        assert ranking["uni2h"] == 1.0


class TestStrictCompletionAtTheLeaderboardDisplayLayer:
    """The leaderboard only scores/ranks a model once
    it has a result on *every* dataset in the current benchmark matrix.

    That rule is deliberately NOT baked into average_rank/normalized_ranking
    themselves -- both stay general-purpose (other callers use them
    directly, without wanting this filter). It is applied one layer up
    (`rank_complete_models`, and docs.leaderboard.build_data, whose strict
    completion is tested in tests/leaderboard/site/test_build.py).
    """

    def test_average_rank_itself_stays_coverage_agnostic(self):
        # Design-boundary check: average_rank has no concept of "full
        # coverage" -- a model missing a column still gets a real number
        # here (from its other columns). The strict all-or-nothing gate is
        # the display layer's job, not this function's.
        pivot = pd.DataFrame(
            {
                "mihic": [0.9, 0.5],
                "her2_ihc_40x": [
                    0.8,
                    float("nan"),
                ],  # tiny_backbone has no her2_ihc_40x row
            },
            index=["uni2h", "tiny_backbone"],
        )
        mode_by_dataset = pd.Series({"mihic": "max", "her2_ihc_40x": "max"})

        ranking = average_rank(pivot, mode_by_dataset)

        assert not pd.isna(ranking["tiny_backbone"])


class TestRankCompleteModels:
    """The one ranking rule of the page, the site and the paper: average
    ranks and the composite, both over the models
    complete on every column.
    """

    @staticmethod
    def _pivot():
        # c leads d1 and trails d2, and has no d3.
        pivot = pd.DataFrame(
            {
                "d1": [0.9, 0.8, 0.95],
                "d2": [0.5, 0.6, 0.4],
                "d3": [0.7, 0.7, float("nan")],
            },
            index=["a", "b", "c"],
        )
        return pivot, pd.Series({"d1": "max", "d2": "max", "d3": "max"})

    def test_only_complete_models_are_ranked(self):
        board = rank_complete_models(*self._pivot())
        assert board.complete == ["a", "b"]
        assert set(board.average_rank.index) == {"a", "b"}
        assert set(board.composite.index) == {"a", "b"}
        assert list(board.ranks.index) == ["a", "b"]

    def test_ties_share_the_average_rank(self):
        board = rank_complete_models(*self._pivot())
        assert board.ranks["d3"].tolist() == [1.5, 1.5]

    def test_an_incomplete_model_moves_no_one_else(self):
        pivot, mode = self._pivot()
        board = rank_complete_models(pivot, mode)
        alone = rank_complete_models(pivot.loc[["a", "b"]], mode)
        pd.testing.assert_series_equal(board.average_rank, alone.average_rank)
        pd.testing.assert_series_equal(board.composite, alone.composite)
        # Ranked over the full pivot, c would push a to 2nd on d1.
        assert board.ranks.at["a", "d1"] == 1.0
        assert average_rank(pivot, mode)["a"] != board.average_rank["a"]
        # d1's min-max runs over a and b only: a is 1.0 there, not 0.67.
        assert board.composite["a"] == pytest.approx((1.0 + 0.0 + 1.0) / 3)

    def test_min_mode_columns_rank_lowest_first(self):
        pivot = pd.DataFrame({"loss": [0.2, 0.1]}, index=["a", "b"])
        board = rank_complete_models(pivot, pd.Series({"loss": "min"}))
        assert board.average_rank.index.tolist() == ["b", "a"]
        assert board.composite.index.tolist() == ["b", "a"]

    def test_no_column_ranks_no_one(self):
        pivot = pd.DataFrame(index=["a", "b"])
        board = rank_complete_models(pivot, pd.Series(dtype=object))
        assert board.complete == [] and board.average_rank.empty


class TestBoardOrder:
    """The board's order: mean rank,
    then the mean of the raw values (higher first), then the id.
    """

    def test_mean_rank_then_mean_then_id(self):
        # a and b tie on both columns' ranks (1 + 2 each); b's raw mean is
        # higher. c and d are identical, so the id decides.
        pivot = pd.DataFrame(
            {"d1": [0.9, 0.8, 0.1, 0.1], "d2": [0.5, 0.7, 0.1, 0.1]},
            index=["a", "b", "d", "c"],
        )
        modes = pd.Series({"d1": "max", "d2": "max"})
        board = rank_complete_models(pivot, modes)
        assert board_order(pivot, board) == ["b", "a", "c", "d"]

    def test_incomplete_models_are_not_ordered(self):
        pivot, modes = TestRankCompleteModels._pivot()
        assert board_order(pivot, rank_complete_models(pivot, modes)) == [
            "a",
            "b",
        ]


#: Six models on ten columns: m1 just below the leader m0 on every column,
#: the other four noise. Friedman does not reject (p 0.24).
GATED = {
    "m0": [0.302, 0.823, 0.446, 0.691, 0.59, 0.773, 0.828, 0.84, 0.613, 0.878],
    "m1": [
        0.292,
        0.821,
        0.432,
        0.684,
        0.578,
        0.767,
        0.825,
        0.835,
        0.602,
        0.859,
    ],
    "m2": [0.355, 0.487, 0.703, 0.676, 0.472, 0.733, 0.305, 0.813, 0.65, 0.311],
    "m3": [
        0.693,
        0.538,
        0.659,
        0.584,
        0.474,
        0.535,
        0.622,
        0.398,
        0.594,
        0.866,
    ],
    "m4": [0.31, 0.661, 0.866, 0.537, 0.497, 0.634, 0.4, 0.324, 0.78, 0.62],
    "m5": [0.852, 0.504, 0.689, 0.403, 0.63, 0.422, 0.497, 0.52, 0.475, 0.894],
}


def _board(values: dict[str, list[float]], modes=None):
    """A pivot of these models' values (rows) on columns c0, c1, ..., in
    the board's order, and the column modes (all "max" by default).
    """
    pivot = pd.DataFrame(values).T
    pivot.columns = [f"c{i}" for i in range(pivot.shape[1])]
    modes = pd.Series(modes or dict.fromkeys(pivot.columns, "max"))
    order = board_order(pivot, rank_complete_models(pivot, modes))
    return pivot.loc[order], modes, order


class TestAcrossTaskTests:
    """The board's test across tasks: Friedman, each model against the
    leader by Wilcoxon's signed-rank test (or the sign test), Holm over
    those comparisons, and the top group.
    """

    def test_friedman_by_hand(self):
        # Three models ranked alike on two columns: rank sums 2, 4, 6, so
        # chi-square = 12 / (2 x 3 x 4) x 56 - 3 x 2 x 4 = 4 on 2 df.
        pivot, modes, order = _board({
            "a": [0.9, 0.8],
            "b": [0.8, 0.7],
            "c": [0.7, 0.6],
        })
        result = across_task_tests(pivot, modes, order)
        assert result.friedman_statistic == pytest.approx(4.0)
        assert result.friedman_p == pytest.approx(math.exp(-2))

    def test_friedman_is_scipys_whatever_a_columns_direction(self):
        from scipy import stats

        rng = np.random.default_rng(0)
        values = {m: rng.uniform(0, 1, 9).tolist() for m in "abcde"}
        pivot, modes, order = _board(values)
        expected = stats.friedmanchisquare(*values.values())
        result = across_task_tests(pivot, modes, order)
        assert result.friedman_statistic == pytest.approx(expected.statistic)
        assert result.friedman_p == pytest.approx(expected.pvalue)
        # A loss column (lower is better) with the values negated is the
        # same column: nothing moves.
        flipped, modes_min = pivot.copy(), modes.copy()
        flipped["c3"] = -flipped["c3"]
        modes_min["c3"] = "min"
        result_min = across_task_tests(flipped, modes_min, order)
        assert result_min.friedman_statistic == pytest.approx(
            result.friedman_statistic
        )
        assert [c.p_value for c in result_min.comparisons] == pytest.approx([
            c.p_value for c in result.comparisons
        ])

    def test_wilcoxon_against_the_leader_is_scipys_exact_test(self):
        from scipy import stats

        rng = np.random.default_rng(1)
        values = {m: rng.uniform(0, 1, 12).tolist() for m in "abcd"}
        pivot, modes, order = _board(values)
        result = across_task_tests(pivot, modes, order)
        leader = pivot.loc[order[0]].to_numpy()
        for c in result.comparisons:
            other = pivot.loc[c.model].to_numpy()
            ref = stats.wilcoxon(leader, other, method="exact")
            assert c.p_value == pytest.approx(ref.pvalue)
            assert c.statistic == pytest.approx(ref.statistic)
            assert c.p_method == "exact"
            assert (c.leader_better, c.leader_worse, c.ties) == (
                int((leader > other).sum()),
                int((leader < other).sum()),
                0,
            )

    def test_holm_over_the_comparisons_and_the_top_group(self):
        # d trails the leader on all eight columns: exact p 2 / 2^8, 3 x
        # that after Holm, below 0.05. b and c trade places with a.
        pivot, modes, order = _board({
            "a": [0.90, 0.80, 0.85, 0.70, 0.75, 0.90, 0.60, 0.80],
            "b": [0.88, 0.82, 0.84, 0.72, 0.74, 0.91, 0.58, 0.79],
            "c": [0.85, 0.79, 0.86, 0.69, 0.70, 0.89, 0.61, 0.78],
            "d": [0.50, 0.51, 0.52, 0.53, 0.54, 0.55, 0.56, 0.57],
        })
        result = across_task_tests(pivot, modes, order)
        assert result.leader == "a" and order == ["a", "b", "c", "d"]
        by = {c.model: c for c in result.comparisons}
        assert by["d"].p_value == pytest.approx(2 / 256)
        assert [c.p_holm for c in result.comparisons] == pytest.approx(
            holm([c.p_value for c in result.comparisons])
        )
        assert by["d"].p_holm == pytest.approx(3 * 2 / 256)
        # Friedman rejects (rank sums 13, 15, 20, 32: chi-square 16.35 on 3
        # df), so the comparisons decide the top group.
        assert result.friedman_rejects is True
        assert result.top_group == ["a", "b", "c"]
        assert (result.n_models, result.n_columns) == (4, 8)

    def test_the_top_group_is_gated_on_friedman(self):
        # m1 sits just below the leader on all ten columns: exact p 2 / 2^10,
        # 0.0098 after Holm over five. The other four are noise, and Friedman
        # does not reject (p 0.24), so no model is separated: the top group
        # is everyone, and the comparisons are kept as they are.
        pivot, modes, order = _board(GATED)
        result = across_task_tests(pivot, modes, order)
        assert result.leader == "m0"
        assert result.friedman_p == pytest.approx(0.2405, abs=1e-4)
        assert result.friedman_rejects is False
        assert result.top_group == order
        by = {c.model: c for c in result.comparisons}
        assert by["m1"].p_value == pytest.approx(2 / 1024)
        assert by["m1"].p_holm == pytest.approx(5 * 2 / 1024)
        assert by["m1"].p_holm < 0.05  # Holm alone would separate m1
        assert by["m1"].p_method == "exact"

    def test_without_friedman_the_comparisons_decide(self):
        # Two models: no Friedman test, so Holm alone decides; six columns
        # all won give p = 2 / 2^6 < 0.05.
        pivot, modes, order = _board({
            "a": [0.9, 0.8, 0.7, 0.6, 0.5, 0.4],
            "b": [0.85, 0.72, 0.58, 0.45, 0.28, 0.1],
        })
        result = across_task_tests(pivot, modes, order)
        assert math.isnan(result.friedman_p) and result.friedman_rejects is None
        assert result.comparisons[0].p_holm == pytest.approx(2 / 64)
        assert result.top_group == ["a"]

    def test_five_columns_all_won_cannot_separate_at_the_two_sided_level(
        self,
    ):
        # The smallest two-sided p over five columns is 2 / 2^5 = 0.0625.
        pivot, modes, order = _board({
            "a": [0.9, 0.8, 0.7, 0.6, 0.5],
            "b": [0.8, 0.6, 0.5, 0.3, 0.1],
        })
        result = across_task_tests(pivot, modes, order)
        (c,) = result.comparisons
        assert (c.statistic, c.p_value) == (0.0, pytest.approx(0.0625))
        assert result.top_group == ["a", "b"]
        assert math.isnan(result.friedman_statistic)  # two models

    def test_an_equal_column_is_dropped(self):
        from scipy import stats

        pivot, modes, order = _board({
            "a": [0.9, 0.8, 0.7, 0.6, 0.5, 0.4],
            "b": [0.9, 0.7, 0.5, 0.3, 0.6, 0.1],
        })
        result = across_task_tests(pivot, modes, order)
        (c,) = result.comparisons
        assert (c.leader_better, c.leader_worse, c.ties) == (4, 1, 1)
        d = pivot.loc["a"].to_numpy() - pivot.loc["b"].to_numpy()
        assert c.p_value == pytest.approx(
            stats.wilcoxon(d, zero_method="wilcox").pvalue
        )
        # A zero difference: scipy permutes all 2^6 sign patterns.
        assert c.p_method == "permutation"

    def test_identical_models_are_not_separated(self):
        pivot, modes, order = _board({"a": [0.5, 0.6], "b": [0.5, 0.6]})
        result = across_task_tests(pivot, modes, order)
        (c,) = result.comparisons
        assert (c.p_value, c.p_method, c.ties) == (1.0, "identical", 2)
        assert result.top_group == ["a", "b"]

    def test_the_sign_test(self):
        from scipy import stats

        pivot, modes, order = _board({
            "a": [0.9, 0.8, 0.7, 0.6, 0.5, 0.4, 0.3, 0.2, 0.1],
            "b": [0.8, 0.7, 0.6, 0.5, 0.4, 0.3, 0.2, 0.1, 0.0],
            "c": [0.95, 0.7, 0.6, 0.5, 0.4, 0.3, 0.2, 0.1, 0.0],
        })
        result = across_task_tests(pivot, modes, order, test="sign")
        by = {c.model: c for c in result.comparisons}
        assert result.test == "sign"
        assert by["b"].statistic == 9 and by["b"].p_method == "binomial"
        assert by["b"].p_value == pytest.approx(
            stats.binomtest(9, 9, 0.5).pvalue
        )
        assert by["c"].p_value == pytest.approx(
            stats.binomtest(8, 9, 0.5).pvalue
        )

    def test_a_large_board_with_a_zero_is_asymptotic(self):
        rng = np.random.default_rng(2)
        a = rng.uniform(0.5, 1, 20)
        b = a - rng.uniform(0.01, 0.2, 20)
        b[0] = a[0]
        pivot, modes, order = _board({"a": a.tolist(), "b": b.tolist()})
        (c,) = across_task_tests(pivot, modes, order).comparisons
        assert c.p_method == "asymptotic" and c.ties == 1

    def test_what_it_refuses(self):
        pivot, modes, order = _board({"a": [0.5, 0.6], "b": [0.4, 0.5]})
        assert across_task_tests(pivot.loc[["a"]], modes, ["a"]) is None
        with pytest.raises(ValueError, match="test must be one of"):
            across_task_tests(pivot, modes, order, test="t")
        gappy = pivot.copy()
        gappy.loc["b", "c0"] = float("nan")
        with pytest.raises(ValueError, match="a value for every model"):
            across_task_tests(gappy, modes, order)
