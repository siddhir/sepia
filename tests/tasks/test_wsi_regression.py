"""Tests for WSIRegressionTask (slide-level MIL regression)."""

import pytest
import torch

from sepia.datasets.benchmark import DatasetStats
from sepia.heads.attention_based_mil import ABMILHead
from sepia.tasks.wsi_regression import WSIRegressionTask
from sepia.transforms.base import TaskTransform
from sepia.transforms.structural import SlideStructuralTransform

HEAD_CFG = {"in_features": 8, "hidden_features": 8, "dropout": 0.0}


def _make_task(max_tiles: int = 10) -> WSIRegressionTask:
    task = WSIRegressionTask(
        max_tiles=max_tiles, head_config=HEAD_CFG, device="cpu"
    )
    task.setup(DatasetStats())
    return task


class TestTransforms:
    def test_initial_transform_is_mil_slide_transform(self):
        task = _make_task(max_tiles=7)
        transform = task.get_initial_transform()
        assert isinstance(transform, SlideStructuralTransform)
        assert transform.max_tiles == 7

    def test_final_transform_has_no_label_processor(self):
        """The target is numeric -- no LabelEncoderTransform."""
        task = _make_task()
        final = task.get_final_transform()
        assert isinstance(final, TaskTransform)
        assert final.label_processor is None

    def test_final_transform_available_before_setup(self):
        """Unlike WSIClassificationTask, no label_to_idx is needed, so
        this must not raise on a not-yet-setup task.
        """
        task = WSIRegressionTask(
            max_tiles=10, head_config=HEAD_CFG, device="cpu"
        )
        assert isinstance(task.get_final_transform(), TaskTransform)


class TestHead:
    def test_build_head_is_abmil_with_single_output(self):
        task = _make_task()
        head = task.get_head()
        assert isinstance(head, ABMILHead)
        assert head.nb_classes == 1

        features = torch.randn(3, 5, HEAD_CFG["in_features"])
        out = head(features, masks=torch.ones(3, 5, dtype=torch.long))
        assert out.shape == (3, 1)

    def test_nb_classes_is_forced_to_one_even_if_config_says_otherwise(self):
        task = WSIRegressionTask(
            max_tiles=10,
            head_config={**HEAD_CFG, "nb_classes": 4},
            device="cpu",
        )
        task.setup(DatasetStats())
        assert task.get_head().nb_classes == 1

    def test_head_output_is_raw_and_unactivated(self):
        """No sigmoid/softmax anywhere on the regression path: driving the
        classifier bias far out of [0, 1] must show up verbatim.
        """
        task = _make_task()
        head = task.get_head()
        with torch.no_grad():
            head.classifier.weight.zero_()
            head.classifier.bias.fill_(73.5)

        out = head(
            torch.randn(2, 4, HEAD_CFG["in_features"]),
            masks=torch.ones(2, 4, dtype=torch.long),
        )
        assert torch.allclose(out, torch.full((2, 1), 73.5))

        # And it survives postprocess unclamped.
        preds = task.postprocess(out, {"label": torch.zeros(2)})["preds"]
        assert torch.allclose(preds, torch.full((2,), 73.5))


class TestModelInputs:
    def test_passes_masks_through_when_present(self):
        task = _make_task()
        features = torch.randn(2, 4, HEAD_CFG["in_features"])
        mask = torch.tensor([[1, 1, 0, 0], [1, 1, 1, 0]])
        inputs = task.get_model_inputs({"features": features, "mask": mask})
        assert set(inputs) == {"features", "masks"}
        assert torch.equal(inputs["masks"], mask)

    def test_derives_masks_from_zero_padded_features(self):
        task = _make_task()
        features = torch.ones(1, 3, HEAD_CFG["in_features"])
        features[0, 2] = 0.0  # padded tile
        inputs = task.get_model_inputs({"features": features})
        assert torch.equal(inputs["masks"], torch.tensor([[1, 1, 0]]))


class TestLossAndPostprocess:
    def test_compute_loss_casts_integer_labels(self):
        task = _make_task()
        loss = task.compute_loss(
            torch.tensor([[1.0], [2.0]]),
            {"label": torch.tensor([1, 2], dtype=torch.int64)},
        )
        assert torch.isclose(loss, torch.tensor(0.0))

    def test_postprocess_emits_no_probs_key(self):
        task = _make_task()
        outputs = task.postprocess(torch.zeros(2, 1), {"label": torch.zeros(2)})
        assert set(outputs) == {"preds", "targets"}


class TestMetrics:
    def test_reports_exactly_the_four_regression_metrics(self):
        """Qwk is deliberately dropped: TileRegressionTask's QWK_BIN_EDGES
        are LysTo lymphocyte-count bins, meaningless for a percentage.
        """
        task = _make_task()
        outputs = {
            "preds": torch.tensor([0.0, 30.0, 80.0]),
            "targets": torch.tensor([0.0, 30.0, 80.0]),
        }
        assert set(task.compute_metrics(outputs)) == {
            "mae",
            "rmse",
            "r2",
            "spearman",
        }

    def test_spearman_is_one_under_monotone_miscalibration(self):
        """The reason spearman is this task's primary metric: a perfectly
        rank-ordered but badly scaled prediction keeps spearman == 1 while
        mae/r2 both collapse.
        """
        task = _make_task()
        targets = torch.tensor([0.0, 10.0, 40.0, 70.0, 100.0])
        metrics = task.compute_metrics({
            "preds": targets / 10.0,  # right order, wrong scale
            "targets": targets,
        })
        assert metrics["spearman"] == pytest.approx(1.0)
        assert metrics["mae"] > 0.0
        assert metrics["r2"] < 1.0

    def test_spearman_is_minus_one_for_perfectly_inverted_ranks(self):
        task = _make_task()
        metrics = task.compute_metrics({
            "preds": torch.tensor([100.0, 70.0, 40.0, 10.0, 0.0]),
            "targets": torch.tensor([0.0, 10.0, 40.0, 70.0, 100.0]),
        })
        assert metrics["spearman"] == pytest.approx(-1.0)
