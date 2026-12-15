"""Tests for the per-task smoke checks.

Every test here runs on `tiny_backbone`, so nothing downloads a checkpoint.
The property worth pinning is that the checks actually run the task --
build, forward, `loss.backward()`, `postprocess`, `compute_metrics`. A row
that says `ok` because the check quietly did nothing is worse than no row.
"""

import pytest

from scripts.smoke import models as smoke_models
from scripts.smoke import tasks as smoke_tasks
from scripts.smoke.result import FAILED, OK, sweep


@pytest.fixture(scope="module")
def master_config() -> dict:
    """The real leaderboard config, loaded once for the module."""
    return smoke_models.load_master_config()


class TestSyntheticBatch:
    def test_an_unknown_task_raises_rather_than_returning_an_empty_batch(self):
        """A silently-empty batch would make the new task's row pass while
        exercising nothing. Raising turns it into a failed row that names
        the task.
        """
        with pytest.raises(KeyError, match="no synthetic batch"):
            smoke_tasks.synthetic_batch("BrandNewTask", {"in_features": 8})

    def test_a_classification_batch_covers_every_class(self):
        """`roc_auc_score(multi_class="ovo")` raises when a class is absent
        from y_true, so an unlucky batch would fail `compute_metrics` for a
        reason that has nothing to do with wiring.
        """
        batch = smoke_tasks.synthetic_batch(
            "TileClassificationTask", {"in_features": 8, "nb_classes": 7}
        )
        present = set(batch["label"].tolist())
        assert present == set(range(7)), (
            f"the synthetic batch covers classes {sorted(present)}, not all "
            "7 -- compute_metrics would raise for the wrong reason"
        )

    def test_the_instance_segmentation_batch_carries_a_mask(self):
        """`InstanceSegmentationTask` inherits `SegmentationTask`'s loss, so
        it trains on `mask` (the 4-class semantic map) while scoring
        against `instance_map`/`class_map`. Omitting `mask` raises
        `KeyError: 'mask'` -- which is exactly what a dataset that forgot
        to emit it would do.
        """
        batch = smoke_tasks.synthetic_batch(
            "InstanceSegmentationTask", {"in_features": 8, "nb_classes": 4}
        )
        assert "mask" in batch, (
            f"no 'mask' in the batch; keys are {sorted(batch)}"
        )
        assert set(batch["mask"].unique().tolist()) == {0, 1, 2, 3}, (
            "the semantic mask must exercise all four classes (background, "
            "boundary, core-negative, core-positive), got "
            f"{sorted(batch['mask'].unique().tolist())}"
        )


class TestEveryTaskRuns:
    @pytest.mark.parametrize(
        "spec",
        [s for s in smoke_tasks.TASK_SPECS if s.class_name != "SurvivalTask"],
        ids=lambda s: s.class_name,
    )
    def test_task_builds_trains_one_step_and_scores(self, spec, master_config):
        """The whole point of the harness, one task at a time.

        `tiny_backbone` + synthetic data, so a failure here is a wiring
        break in the task, never a missing checkpoint.
        """
        row = smoke_tasks.check_task(
            spec, master_config, dense_dataset="lynsec_256_20X"
        )
        assert row.status == OK, (
            f"{spec.class_name} failed its smoke check: {row.detail}"
        )
        assert "loss=" in row.detail, (
            f"{spec.class_name}'s row does not report a loss, so the "
            f"forward/backward may not have run: {row.detail!r}"
        )
        assert "metrics" in row.detail, (
            f"{spec.class_name}'s row does not report any metric, so "
            f"compute_metrics may not have run: {row.detail!r}"
        )

    def test_a_broken_task_becomes_a_failed_row_and_the_rest_still_run(
        self, master_config, monkeypatch
    ):
        """A task that raises must not end the sweep.

        Driven through `sweep` because that is the real path: `check_task`
        is free to raise (a wiring break usually does), and it is the sweep
        that owes the guarantee that every later task is still checked --
        the `download_all` lesson, applied to tasks. Here the break is a
        batch whose `features` are None, i.e. exactly what a dataset that
        stopped emitting a key would produce.
        """
        real_batch = smoke_tasks.synthetic_batch

        def broken(class_name: str, head: dict) -> dict:
            if class_name == "TileClassificationTask":
                return {"features": None, "label": None}
            return real_batch(class_name, head)

        monkeypatch.setattr(smoke_tasks, "synthetic_batch", broken)

        specs = {spec.class_name: spec for spec in smoke_tasks.TASK_SPECS}
        rows = sweep(
            ["TileClassificationTask", "TileRegressionTask"],
            lambda name: smoke_tasks.check_task(
                specs[name], master_config, dense_dataset="lynsec_256_20X"
            ),
        )

        assert [row.name for row in rows] == [
            "TileClassificationTask",
            "TileRegressionTask",
        ], (
            f"the sweep lost a row: {[r.name for r in rows]}. A raising task "
            "must not stop the ones after it."
        )
        assert rows[0].status == FAILED, (
            f"a batch with features=None produced a {rows[0].status!r} row: "
            f"{rows[0].detail}"
        )
        assert rows[1].status == OK, (
            "the task after the broken one was not checked successfully: "
            f"{rows[1].detail}"
        )


class TestDatasetSelection:
    def test_a_dataset_absent_from_the_master_config_is_skipped(
        self, master_config, monkeypatch
    ):
        """A registered entry without a `master.yaml` block makes
        `_build_dataset_config` raise `KeyError`. Walking `DATASETS`
        without that guard made the whole task sweep die on one entry.
        """
        from leaderboard.datasets import DATASETS

        # First in the walk, so the guard is exercised before any match.
        monkeypatch.setattr(
            "leaderboard.datasets.DATASETS",
            {"unconfigured": DATASETS["mihic"], **DATASETS},
        )
        assert "unconfigured" not in master_config
        # The guard is what makes this return at all rather than raise.
        assert (
            smoke_tasks.dataset_for_task(
                master_config, "TileClassificationTask"
            )
            is not None
        )

    def test_instance_segmentation_has_no_dataset_and_says_so(
        self, master_config
    ):
        """No dataset config selects `InstanceSegmentationTask` (`lynsec`
        and `deepliif` use the CellViT variant). Its row must still run,
        and must be labelled as synthesized so nobody reads it as evidence
        about a real cohort.
        """
        assert (
            smoke_tasks.dataset_for_task(
                master_config, "InstanceSegmentationTask"
            )
            is None
        ), (
            "a dataset now selects InstanceSegmentationTask; its TaskSpec "
            "should drop `synthesize_from` so the check uses the real config"
        )
        spec = next(
            s
            for s in smoke_tasks.TASK_SPECS
            if s.class_name == "InstanceSegmentationTask"
        )
        row = smoke_tasks.check_task(
            spec, master_config, dense_dataset="lynsec_256_20X"
        )
        assert row.status == OK
        assert any("synthesized" in note for note in row.notes), (
            f"the synthesized config was not disclosed on the row: {row.notes}"
        )
