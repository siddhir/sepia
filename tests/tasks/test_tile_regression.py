import numpy as np
import pytest
import torch

from sepia.datasets.benchmark import DatasetStats
from sepia.heads.mlp import MLPHead
from sepia.tasks.tile_regression import TileRegressionTask, _digitize_counts

HEAD_CFG = {"in_features": 8, "hidden_dims": [4]}


def _make_task():
    task = TileRegressionTask(head_config=HEAD_CFG, device="cpu")
    task.setup(DatasetStats())
    return task


class TestDigitizeCounts:
    def test_matches_lysto_bin_edges(self):
        values = np.array([0, 0.5, 1, 5, 6, 10, 11, 20, 21, 50, 51, 70])
        bins = _digitize_counts(values)
        # Bin edges: 0 | 1-5 | 6-10 | 11-20 | 21-50 | 51+
        expected = np.array([0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5])
        np.testing.assert_array_equal(bins, expected)

    def test_negative_prediction_falls_in_bin_zero(self):
        bins = _digitize_counts(np.array([-3.0, 0.0]))
        assert bins[0] == bins[1] == 0

    def test_continuous_prediction_is_rounded_to_nearest_count(self):
        # 5.9 predicted for a 6-count tile belongs in the 6-10 bin, as does
        # 6.1; 5.4 rounds to 5 and stays in 1-5. Symmetric about the edge.
        bins = _digitize_counts(np.array([5.9, 6.1, 5.4, 0.6, 0.4]))
        np.testing.assert_array_equal(bins, np.array([2, 2, 1, 1, 0]))


class TestTileRegressionTask:
    def test_build_head_returns_single_output_mlp(self):
        task = _make_task()
        head = task.get_head()
        assert isinstance(head, MLPHead)
        # Single raw scalar output.
        out = head(torch.randn(3, HEAD_CFG["in_features"]))
        assert out.shape == (3, 1)

    def test_get_model_inputs_extracts_features(self):
        task = _make_task()
        features = torch.randn(4, HEAD_CFG["in_features"])
        batch = {"features": features, "label": torch.zeros(4)}
        assert task.get_model_inputs(batch) == {"features": features}

    def test_compute_loss_is_mse_between_squeezed_logits_and_label(self):
        task = _make_task()
        logits = torch.tensor([[1.0], [2.0], [3.0]])
        batch = {"label": torch.tensor([1.0, 0.0, 3.0])}
        loss = task.compute_loss(logits, batch)
        expected = (
            (torch.tensor([1.0, 2.0, 3.0]) - torch.tensor([1.0, 0.0, 3.0])) ** 2
        ).mean()
        assert torch.isclose(loss, expected)

    def test_compute_loss_raises_if_not_setup(self):
        task = TileRegressionTask(head_config=HEAD_CFG, device="cpu")
        with pytest.raises(RuntimeError):
            task.compute_loss(torch.zeros(2, 1), {"label": torch.zeros(2)})

    def test_postprocess_does_not_clamp_negative_predictions(self):
        task = _make_task()
        logits = torch.tensor([[-3.0], [2.0]])
        batch = {"label": torch.tensor([0.0, 2.0])}
        outputs = task.postprocess(logits, batch)
        assert outputs["preds"].tolist() == [-3.0, 2.0]
        assert outputs["targets"].tolist() == [0.0, 2.0]

    def test_compute_metrics_on_known_example(self):
        task = _make_task()
        # Perfect predictions -> mae=0, rmse=0, r2=1, spearman=1, qwk=1.
        outputs = {
            "preds": torch.tensor([0.0, 1.0, 6.0, 20.0, 50.0]),
            "targets": torch.tensor([0.0, 1.0, 6.0, 20.0, 50.0]),
        }
        metrics = task.compute_metrics(outputs)
        assert metrics["mae"] == 0.0
        assert metrics["rmse"] == 0.0
        assert metrics["r2"] == 1.0
        assert metrics["spearman"] == pytest.approx(1.0)
        assert metrics["qwk"] == 1.0

    def test_compute_metrics_mae_and_rmse_on_simple_errors(self):
        task = _make_task()
        outputs = {
            "preds": torch.tensor([1.0, 2.0, 3.0, 4.0]),
            "targets": torch.tensor([0.0, 2.0, 3.0, 8.0]),
        }
        metrics = task.compute_metrics(outputs)
        # errors: 1, 0, 0, 4 -> mae = 5/4 = 1.25, rmse = sqrt((1+0+0+16)/4) = sqrt(4.25)
        assert metrics["mae"] == 1.25
        assert abs(metrics["rmse"] - (17 / 4) ** 0.5) < 1e-6

    def test_qwk_is_dropped_when_bin_edges_are_none(self):
        """A 0-100 IHC percentage must not inherit LysTo's count bins."""
        task = TileRegressionTask(
            head_config=HEAD_CFG, device="cpu", qwk_bin_edges=None
        )
        task.setup(DatasetStats())
        outputs = {
            "preds": torch.tensor([0.0, 30.0, 100.0]),
            "targets": torch.tensor([0.0, 30.0, 100.0]),
        }
        metrics = task.compute_metrics(outputs)
        assert "qwk" not in metrics
        assert set(metrics) == {"mae", "rmse", "r2", "spearman"}

    def test_qwk_uses_custom_bin_edges_when_provided(self):
        task = TileRegressionTask(
            head_config=HEAD_CFG, device="cpu", qwk_bin_edges=(0, 50)
        )
        task.setup(DatasetStats())
        # Perfect agreement under (0, 50) binning: both sides give [0, 0, 1, 1].
        outputs = {
            "preds": torch.tensor([0.0, 40.0, 60.0, 100.0]),
            "targets": torch.tensor([10.0, 20.0, 90.0, 100.0]),
        }
        metrics = task.compute_metrics(outputs)
        assert metrics["qwk"] == 1.0


class TestOutputActivation:
    """A % positivity or count target is bounded below by zero, so a
    negative prediction is an invalid output rather than a near miss. An
    unconstrained head can emit values far below zero on such a target.
    """

    @staticmethod
    def _task(**kw):
        return TileRegressionTask(head_config={"in_features": 4}, **kw)

    def test_softplus_never_emits_a_negative(self):
        task = self._task(output_activation="softplus")
        logits = torch.tensor([[-50.0], [-3.0], [0.0], [7.0]])
        out = task.postprocess(
            logits, {"label": torch.tensor([0.0, 0.0, 0.0, 7.0])}
        )
        assert (out["preds"] >= 0).all()
        # Still monotonic, so rank-based metrics keep their information --
        # the reason for softplus over a hard clamp, which would tie every
        # negative at exactly 0.
        preds = out["preds"].tolist()
        assert preds == sorted(preds)
        assert len(set(preds)) == len(preds)

    def test_activation_applies_to_the_loss_too(self):
        """Trained in the bounded space, not tidied up at evaluation."""
        task = self._task(output_activation="softplus")
        task.setup(DatasetStats())
        logits = torch.tensor([[-5.0]])
        batch = {"label": torch.tensor([0.0])}
        # softplus(-5) ~= 0.0067, so the loss is near zero; on raw logits
        # it would be 25.
        assert float(task.compute_loss(logits, batch)) < 0.01


class TestQwkBins:
    def test_qwk_spaces_the_weights_over_every_bin(self):
        # Counts landing in bins 0, 2, 3 and 5 only: without `labels=` the
        # empty bins 1 and 4 would vanish from the weight spacing.
        from sklearn.metrics import cohen_kappa_score

        from sepia.tasks.tile_regression import _digitize_counts

        targets = torch.tensor([0.0, 8.0, 15.0, 60.0, 8.0, 60.0])
        preds = torch.tensor([0.0, 15.0, 15.0, 8.0, 60.0, 60.0])
        task = _make_task()

        qwk = task.compute_metrics({"preds": preds, "targets": targets})["qwk"]

        expected = cohen_kappa_score(
            _digitize_counts(targets.numpy()),
            _digitize_counts(preds.numpy()),
            weights="quadratic",
            labels=list(range(6)),
        )
        assert qwk == expected
