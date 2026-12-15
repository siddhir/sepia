"""Diagnostics are not aggregated like results.

`nb_events`, the loss, `pred_fg_rate` and `mean_distance_*` do not get the
`_seed_mean`, `_std` and `_seed_ci95` set of a metric. A count of the
evaluation set is the same for every model by construction, so a test
block writes it once, bare, after checking the models agree; a per-model
diagnostic keeps its mean, std and n but gets no interval, which would
invite reading it as a result.
"""

import pytest
from loguru import logger

from sepia.runner import Runner, is_diagnostic_key
from tests.test_runner import _StubLogger

SEED_STATS = ("mean", "std", "n", "ci95", "ci95_unit", "ci95_n", "ci95_std")


@pytest.fixture
def warnings_logged():
    """WARNING-level loguru messages (pytest's caplog does not see loguru)."""
    messages: list[str] = []
    sink_id = logger.add(lambda m: messages.append(str(m)), level="WARNING")
    try:
        yield messages
    finally:
        logger.remove(sink_id)


def _runner(labels: list[dict]) -> Runner:
    runner = object.__new__(Runner)
    runner.logger = _StubLogger()  # type: ignore[assignment]
    runner._model_labels = list(labels)
    return runner


def _survival_models(nb_events=(12.0, 12.0, 12.0)) -> list[dict]:
    return [
        {
            "c_index": c,
            "nb_events": events,
            "loss": loss,
            "mean_distance_positive": dist,
            "pred_fg_rate": rate,
        }
        for c, events, loss, dist, rate in zip(
            (0.70, 0.74, 0.71),
            nb_events,
            (1.2, 1.1, 1.3),
            (2.0, 2.5, 2.2),
            (0.10, 0.12, 0.11),
            strict=True,
        )
    ]


class TestTheRule:
    @pytest.mark.parametrize(
        "key, expected",
        [
            ("nb_events", True),
            ("pool_size", True),
            ("loss", True),
            ("pred_fg_rate", True),
            ("mean_distance_positive", True),
            ("c_index", False),
            ("mf1", False),
            ("f1_positive", False),
        ],
    )
    def test_is_diagnostic_key(self, key, expected):
        assert is_diagnostic_key(key) is expected

    def test_aggregate_metrics_puts_no_interval_on_a_diagnostic(self):
        result = Runner._aggregate_metrics(
            [{"dice": 0.8, "loss": 0.5}, {"dice": 0.7, "loss": 0.6}],
            suffix="seed_",
        )

        assert "dice_seed_ci95" in result
        assert {"loss_seed_mean", "loss_seed_std", "loss_seed_n"} <= set(result)
        assert not any(k.startswith("loss_seed_ci95") for k in result)


class TestASingleSplitTestBlock:
    def test_toy_aggregation_writes_the_expected_keys(self, warnings_logged):
        runner = _runner([{"fold": 0, "seed": s} for s in range(3)])

        result = runner._summarise_seed_block(
            seed_metrics=_survival_models(), split="test", prefix="test_"
        )

        # A result: bare value, seed statistics and an interval.
        assert result["test_c_index"] == pytest.approx(0.7166666)
        for stat in SEED_STATS:
            assert f"test_c_index_seed_{stat}" in result
        # A count of the test set: once, bare, no seed statistics.
        assert result["test_nb_events"] == 12.0
        assert not any(k.startswith("test_nb_events_") for k in result)
        # Per-model diagnostics: bare, mean, std and n, no interval.
        for key in ("loss", "mean_distance_positive", "pred_fg_rate"):
            assert f"test_{key}" in result
            for stat in ("mean", "std", "n"):
                assert f"test_{key}_seed_{stat}" in result
            assert not any(
                k.startswith(f"test_{key}_seed_ci95") for k in result
            )
        assert result["test_loss_seed_std"] == pytest.approx(0.1)
        assert warnings_logged == []

    def test_a_count_that_differs_between_models_is_logged_and_kept(
        self, warnings_logged
    ):
        runner = _runner([{"fold": 0, "seed": s} for s in range(3)])

        result = runner._summarise_seed_block(
            seed_metrics=_survival_models(nb_events=(12.0, 12.0, 11.0)),
            split="test",
            prefix="",
        )

        assert len(warnings_logged) == 1 and "nb_events" in warnings_logged[0]
        # Left visible as a per-model diagnostic: mean and std, no interval.
        assert result["nb_events_seed_mean"] == pytest.approx(35 / 3)
        assert result["nb_events_seed_std"] > 0
        assert not any(k.startswith("nb_events_seed_ci95") for k in result)


class TestKFoldBlocks:
    def test_a_fixed_test_set_keeps_the_count_bare(self, warnings_logged):
        # Plain k-fold: every model is scored on the one test set, so the
        # count still agrees; the fold-level interval skips diagnostics.
        runner = _runner([
            {"fold": f, "seed": s} for f in range(2) for s in (0, 1)
        ])
        models = [
            {"auroc": a, "nb_events": 9.0, "loss": loss}
            for a, loss in ((0.7, 1.0), (0.72, 1.1), (0.8, 0.9), (0.78, 1.2))
        ]

        result = runner._summarise_seed_block(
            seed_metrics=models, split="test", prefix="test_"
        )

        assert result["test_auroc_seed_ci95_unit"] == "folds_fixed_test"
        assert result["test_nb_events"] == 9.0
        assert not any(k.startswith("test_nb_events_") for k in result)
        assert not any(k.startswith("test_loss_seed_ci95") for k in result)
        assert warnings_logged == []

    def test_a_rotating_block_checks_the_count_within_each_outer_fold(
        self, warnings_logged
    ):
        # Nested folds: each outer fold is scored on its own test fold, so
        # counts agree within an outer fold, not across them.
        labels = [
            {"outer_fold": o, "fold": 2 * o + i, "seed": 0}
            for o in range(2)
            for i in range(2)
        ]
        runner = _runner(labels)
        models = [
            {"auroc": a, "nb_events": e}
            for a, e in ((0.7, 5.0), (0.72, 5.0), (0.8, 7.0), (0.78, 7.0))
        ]

        result = runner._summarise_seed_block(
            seed_metrics=models,
            split="test",
            prefix="test_",
            shared_eval_set=False,
        )

        assert warnings_logged == []
        assert result["test_nb_events_seed_mean"] == 6.0
        assert not any(k.startswith("test_nb_events_seed_ci95") for k in result)

        models[1]["nb_events"] = 4.0
        runner._summarise_seed_block(
            seed_metrics=models,
            split="test",
            prefix="test_",
            shared_eval_set=False,
        )
        assert len(warnings_logged) == 1

    def test_the_validation_aggregate_has_no_diagnostic_interval(self):
        runner = _runner([{"fold": f, "seed": 0} for f in range(3)])

        result = runner._aggregate_over_units(
            [
                {"auroc": 0.7, "loss": 1.0},
                {"auroc": 0.8, "loss": 0.9},
                {"auroc": 0.75, "loss": 1.1},
            ],
            shared_eval_set=False,
        )

        assert result["auroc_ci95_unit"] == "folds"
        assert {"loss_mean", "loss_std", "loss_n"} <= set(result)
        assert not any(k.startswith("loss_ci95") for k in result)
