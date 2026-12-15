"""Tests for SurvivalTask (right-censored time-to-event MIL).

The two numerical primitives (`cox_ph_loss`, `concordance_index`) are
checked three ways: against values computed by hand from the closed-form
definition, against independent loop-based reference implementations on
random data, and against the mathematical invariants each is supposed to
satisfy (shift-invariance of the partial likelihood, rank-invariance of
the c-index).
"""

import math

import numpy as np
import pytest
import torch

from sepia.datasets.benchmark import DatasetStats
from sepia.heads.attention_based_mil import ABMILHead
from sepia.tasks.survival import SurvivalTask, concordance_index, cox_ph_loss
from sepia.transforms.base import TaskTransform

HEAD_CFG = {"in_features": 8, "hidden_features": 8, "dropout": 0.0}


def _make_task(max_tiles: int = 10, **kwargs) -> SurvivalTask:
    task = SurvivalTask(
        max_tiles=max_tiles, head_config=HEAD_CFG, device="cpu", **kwargs
    )
    task.setup(DatasetStats())
    return task


# ------------------------------------------------------------------------------
# Independent reference implementations (plain loops, no vectorization).
# ------------------------------------------------------------------------------


def _breslow_reference(
    risk: list[float], time: list[float], event: list[float]
) -> float:
    """
    Negative log Breslow partial likelihood, averaged over events.

    Written straight from the textbook definition with explicit loops, so
    it shares no code path with the vectorized implementation under test.
    """
    total = 0.0
    nb_events = 0
    for i in range(len(risk)):
        if event[i] != 1:
            continue
        denominator = sum(
            math.exp(risk[j]) for j in range(len(risk)) if time[j] >= time[i]
        )
        total += risk[i] - math.log(denominator)
        nb_events += 1
    return -total / nb_events


def _cindex_reference(
    time: list[float], event: list[float], risk: list[float]
) -> float:
    """
    Harrell's c-index by brute force over every ordered pair.
    """
    numerator = 0.0
    denominator = 0
    n = len(time)
    for i in range(n):
        for j in range(n):
            if i == j:
                continue
            # Comparable: i is known to have failed before j was last seen.
            if event[i] != 1 or not time[i] < time[j]:
                continue
            denominator += 1
            if risk[i] > risk[j]:
                numerator += 1.0
            elif risk[i] == risk[j]:
                numerator += 0.5
    if denominator == 0:
        return float("nan")
    return numerator / denominator


# ------------------------------------------------------------------------------
# Cox partial likelihood.
# ------------------------------------------------------------------------------


class TestCoxPhLoss:
    def test_matches_the_hand_written_partial_likelihood(self):
        """Three uncensored samples, no ties -- fully hand-computable."""
        a, b, c = 0.5, -0.2, 1.3
        expected = (
            -(
                (a - math.log(math.exp(a) + math.exp(b) + math.exp(c)))
                + (b - math.log(math.exp(b) + math.exp(c)))
                + (c - math.log(math.exp(c)))
            )
            / 3
        )

        loss = cox_ph_loss(
            risk=torch.tensor([a, b, c]),
            time=torch.tensor([1.0, 2.0, 3.0]),
            event=torch.tensor([1.0, 1.0, 1.0]),
        )
        assert loss.item() == pytest.approx(expected, abs=1e-6)

    def test_single_uncensored_sample_has_zero_loss(self):
        """Its risk set is itself: risk - log(exp(risk)) == 0."""
        loss = cox_ph_loss(
            risk=torch.tensor([2.7]),
            time=torch.tensor([5.0]),
            event=torch.tensor([1.0]),
        )
        assert loss.item() == pytest.approx(0.0, abs=1e-5)

    @pytest.mark.parametrize("seed", [0, 1, 2, 3, 4])
    def test_matches_an_independent_loop_implementation(self, seed):
        rng = np.random.default_rng(seed)
        n = 16
        risk = rng.normal(size=n)
        time = rng.integers(1, 12, size=n).astype(float)  # ties on purpose
        event = rng.integers(0, 2, size=n).astype(float)
        if event.sum() == 0:
            event[0] = 1.0

        expected = _breslow_reference(
            risk.tolist(), time.tolist(), event.tolist()
        )
        loss = cox_ph_loss(
            risk=torch.tensor(risk, dtype=torch.float64),
            time=torch.tensor(time, dtype=torch.float64),
            event=torch.tensor(event, dtype=torch.float64),
        )
        # `rel` rather than `abs`: the implementation adds an `eps=1e-7`
        # floor inside the log, a relative perturbation of that order.
        assert loss.item() == pytest.approx(expected, rel=1e-5)

    def test_lower_when_risk_ranks_the_events_correctly(self):
        """Whoever fails first must carry the highest risk."""
        time = torch.tensor([1.0, 2.0, 3.0, 4.0])
        event = torch.ones(4)

        correct = cox_ph_loss(
            risk=torch.tensor([2.0, 1.0, 0.0, -1.0]), time=time, event=event
        )
        flat = cox_ph_loss(risk=torch.zeros(4), time=time, event=event)
        inverted = cox_ph_loss(
            risk=torch.tensor([-1.0, 0.0, 1.0, 2.0]), time=time, event=event
        )

        assert correct.item() < flat.item() < inverted.item()

    def test_invariant_to_a_constant_shift_of_every_risk(self):
        """A defining property of the partial likelihood: only risk
        *differences* matter. Also exercises the max-subtraction used for
        numerical stability.
        """
        time = torch.tensor([3.0, 1.0, 4.0, 2.0])
        event = torch.tensor([1.0, 0.0, 1.0, 1.0])
        risk = torch.tensor([0.4, -1.1, 0.8, 0.0])

        base = cox_ph_loss(risk=risk, time=time, event=event).item()
        for shift in (-25.0, -3.0, 3.0, 25.0):
            shifted = cox_ph_loss(
                risk=risk + shift, time=time, event=event
            ).item()
            assert shifted == pytest.approx(base, abs=1e-4)

    def test_depends_on_time_only_through_its_ordering(self):
        """Any strictly increasing reparametrization of time leaves the
        risk sets -- and therefore the loss -- unchanged.
        """
        risk = torch.tensor([0.4, -1.1, 0.8, 0.0])
        event = torch.tensor([1.0, 0.0, 1.0, 1.0])

        base = cox_ph_loss(
            risk=risk, time=torch.tensor([1.0, 2.0, 3.0, 4.0]), event=event
        ).item()
        stretched = cox_ph_loss(
            risk=risk,
            time=torch.tensor([10.0, 200.0, 3000.0, 40000.0]),
            event=event,
        ).item()
        assert stretched == pytest.approx(base, abs=1e-6)


class TestCoxPhLossCensoring:
    def test_censored_samples_leave_the_numerator_but_stay_at_risk(self):
        """The middle sample is censored: it must drop out of the sum over
        events while still inflating the first event's risk-set
        denominator.
        """
        a, b, c = 0.5, -0.2, 1.3
        risk = torch.tensor([a, b, c])
        time = torch.tensor([1.0, 2.0, 3.0])
        event = torch.tensor([1.0, 0.0, 1.0])

        expected = (
            -(
                (a - math.log(math.exp(a) + math.exp(b) + math.exp(c)))
                + (c - math.log(math.exp(c)))
            )
            / 2
        )
        assert cox_ph_loss(risk=risk, time=time, event=event).item() == (
            pytest.approx(expected, abs=1e-6)
        )

        # Dropping censored samples from the risk sets too would give a
        # materially different number.
        if_dropped = (
            -(
                (a - math.log(math.exp(a) + math.exp(c)))
                + (c - math.log(math.exp(c)))
            )
            / 2
        )
        assert not math.isclose(expected, if_dropped, abs_tol=1e-3)

    def test_a_late_censored_sample_changes_the_loss(self):
        """Same events, plus one censored patient who outlived them all:
        it belongs to every risk set, so the loss must move.
        """
        events_only = cox_ph_loss(
            risk=torch.tensor([0.5, -0.2]),
            time=torch.tensor([1.0, 2.0]),
            event=torch.tensor([1.0, 1.0]),
        ).item()
        with_censored = cox_ph_loss(
            risk=torch.tensor([0.5, -0.2, 1.3]),
            time=torch.tensor([1.0, 2.0, 9.0]),
            event=torch.tensor([1.0, 1.0, 0.0]),
        ).item()
        assert with_censored > events_only

    def test_a_censored_sample_before_every_event_is_inert(self):
        """Censored at t=0.5, i.e. in nobody's risk set and in no
        numerator -- the loss must be exactly what it was without them.
        """
        without = cox_ph_loss(
            risk=torch.tensor([0.5, -0.2]),
            time=torch.tensor([1.0, 2.0]),
            event=torch.tensor([1.0, 1.0]),
        ).item()
        with_early_censor = cox_ph_loss(
            risk=torch.tensor([0.5, -0.2, 1.3]),
            time=torch.tensor([1.0, 2.0, 0.5]),
            event=torch.tensor([1.0, 1.0, 0.0]),
        ).item()
        assert with_early_censor == pytest.approx(without, abs=1e-6)


class TestCoxPhLossTies:
    def test_tied_event_times_follow_breslow_not_efron(self):
        """Two events share t=1. Breslow keeps both in each other's risk
        set; Efron discounts the tied contributions. The docstring commits
        to Breslow -- check the numbers, not the comment.
        """
        risk = [0.3, -0.4, 0.9]
        time = [1.0, 1.0, 2.0]
        event = [1.0, 1.0, 1.0]
        exp_risk = [math.exp(r) for r in risk]
        risk_set = sum(exp_risk)

        breslow = (
            -(
                (risk[0] - math.log(risk_set))
                + (risk[1] - math.log(risk_set))
                + (risk[2] - math.log(exp_risk[2]))
            )
            / 3
        )
        efron = (
            -(
                (risk[0] + risk[1])
                - math.log(risk_set)
                - math.log(risk_set - 0.5 * (exp_risk[0] + exp_risk[1]))
                + (risk[2] - math.log(exp_risk[2]))
            )
            / 3
        )
        assert not math.isclose(breslow, efron, abs_tol=1e-3), (
            "test is vacuous unless the two conventions disagree here"
        )

        got = cox_ph_loss(
            risk=torch.tensor(risk),
            time=torch.tensor(time),
            event=torch.tensor(event),
        ).item()
        assert got == pytest.approx(breslow, abs=1e-6)
        assert got != pytest.approx(efron, abs=1e-3)

    def test_tied_events_are_symmetric_in_their_own_risk_set(self):
        """Breslow's signature: with all times tied, every sample sees the
        same denominator, so the loss is a plain softmax cross-entropy
        against the uniform distribution.
        """
        risk = torch.tensor([0.3, -0.4, 0.9])
        loss = cox_ph_loss(
            risk=risk,
            time=torch.ones(3),
            event=torch.ones(3),
        ).item()
        expected = -(risk - torch.logsumexp(risk, dim=0)).mean().item()
        assert loss == pytest.approx(expected, abs=1e-6)


class TestCoxPhLossDegenerateBatches:
    def test_zero_event_batch_is_a_finite_zero(self):
        loss = cox_ph_loss(
            risk=torch.tensor([0.5, -0.2, 1.3]),
            time=torch.tensor([1.0, 2.0, 3.0]),
            event=torch.zeros(3),
        )
        assert math.isfinite(loss.item())
        assert loss.item() == 0.0
        assert not torch.isnan(loss)

    def test_zero_event_batch_still_backpropagates_a_zero_gradient(self):
        """The batch must be skipped, not poisoned: `.backward()` has to
        run and leave every gradient at exactly zero (a NaN here would
        contaminate the optimizer state for the rest of training).
        """
        risk = torch.tensor([0.5, -0.2, 1.3], requires_grad=True)
        loss = cox_ph_loss(
            risk=risk,
            time=torch.tensor([1.0, 2.0, 3.0]),
            event=torch.zeros(3),
        )
        assert loss.requires_grad
        loss.backward()
        assert risk.grad is not None
        assert torch.equal(risk.grad, torch.zeros(3))

    def test_a_single_event_among_censored_samples_is_well_defined(self):
        loss = cox_ph_loss(
            risk=torch.tensor([0.5, -0.2, 1.3]),
            time=torch.tensor([1.0, 2.0, 3.0]),
            event=torch.tensor([0.0, 1.0, 0.0]),
        )
        assert math.isfinite(loss.item())
        assert loss.item() > 0.0


class TestCoxPhLossInterface:
    def test_accepts_a_column_vector_of_risks(self):
        """The head emits (B, 1); the loss must not care."""
        time = torch.tensor([1.0, 2.0, 3.0])
        event = torch.tensor([1.0, 0.0, 1.0])
        flat = cox_ph_loss(
            risk=torch.tensor([0.5, -0.2, 1.3]), time=time, event=event
        )
        column = cox_ph_loss(
            risk=torch.tensor([[0.5], [-0.2], [1.3]]), time=time, event=event
        )
        assert column.item() == pytest.approx(flat.item(), abs=1e-7)

    def test_integer_event_indicator_is_accepted(self):
        loss = cox_ph_loss(
            risk=torch.tensor([0.5, -0.2, 1.3]),
            time=torch.tensor([1.0, 2.0, 3.0]),
            event=torch.tensor([1, 0, 1], dtype=torch.int64),
        )
        assert math.isfinite(loss.item())

    def test_length_mismatch_raises(self):
        with pytest.raises(ValueError, match="share a length"):
            cox_ph_loss(
                risk=torch.zeros(3),
                time=torch.zeros(4),
                event=torch.ones(3),
            )

    def test_gradient_points_towards_the_correct_ranking(self):
        """One step of gradient descent must raise the risk of whoever
        failed first relative to the survivor.
        """
        risk = torch.tensor([0.0, 0.0], requires_grad=True)
        loss = cox_ph_loss(
            risk=risk,
            time=torch.tensor([1.0, 2.0]),
            event=torch.tensor([1.0, 1.0]),
        )
        loss.backward()
        # Descending the gradient increases risk[0] and decreases risk[1].
        assert risk.grad[0] < 0
        assert risk.grad[1] > 0


# ------------------------------------------------------------------------------
# Concordance index.
# ------------------------------------------------------------------------------


class TestConcordanceIndex:
    def test_perfect_ranking_scores_one(self):
        assert concordance_index(
            time=np.array([1.0, 2.0, 3.0, 4.0]),
            event=np.ones(4),
            risk=np.array([4.0, 3.0, 2.0, 1.0]),
        ) == pytest.approx(1.0)

    def test_inverted_ranking_scores_zero(self):
        assert concordance_index(
            time=np.array([1.0, 2.0, 3.0, 4.0]),
            event=np.ones(4),
            risk=np.array([1.0, 2.0, 3.0, 4.0]),
        ) == pytest.approx(0.0)

    def test_constant_risk_scores_a_half(self):
        assert concordance_index(
            time=np.array([1.0, 2.0, 3.0, 4.0]),
            event=np.ones(4),
            risk=np.zeros(4),
        ) == pytest.approx(0.5)

    def test_partially_tied_risks_get_half_credit(self):
        """Two comparable pairs: one concordant, one tied -> 0.75."""
        assert concordance_index(
            time=np.array([1.0, 2.0, 3.0]),
            event=np.array([1.0, 0.0, 0.0]),
            risk=np.array([5.0, 5.0, 1.0]),
        ) == pytest.approx(0.75)

    def test_only_the_ranking_of_risks_matters(self):
        time = np.array([1.0, 5.0, 2.0, 9.0])
        event = np.array([1.0, 0.0, 1.0, 1.0])
        risk = np.array([0.7, -1.2, 0.1, 2.0])

        base = concordance_index(time=time, event=event, risk=risk)
        rescaled = concordance_index(
            time=time, event=event, risk=100.0 * risk + 7.0
        )
        assert rescaled == pytest.approx(base)

    @pytest.mark.parametrize("seed", [0, 1, 2, 3, 4, 5])
    def test_matches_an_independent_brute_force_implementation(self, seed):
        rng = np.random.default_rng(seed)
        n = 25
        time = rng.integers(1, 15, size=n).astype(float)  # ties on purpose
        event = rng.integers(0, 2, size=n).astype(float)
        risk = rng.choice([-1.0, 0.0, 1.0, 2.5], size=n)  # tied risks too

        expected = _cindex_reference(
            time.tolist(), event.tolist(), risk.tolist()
        )
        got = concordance_index(time=time, event=event, risk=risk)
        assert got == pytest.approx(expected)


class TestConcordanceIndexComparability:
    def test_a_censored_sample_can_be_the_survivor_of_a_pair(self):
        """Sample i failed at t=1, j was censored at t=2: j is known to
        have outlived i, so the pair is comparable whatever happens to j
        later.
        """
        assert concordance_index(
            time=np.array([1.0, 2.0]),
            event=np.array([1.0, 0.0]),
            risk=np.array([1.0, 0.0]),
        ) == pytest.approx(1.0)

    def test_a_pair_censored_first_is_not_comparable(self):
        """Sample i was censored at t=1 and j failed at t=3. Sample i's
        true failure time is unknown -- it could be before or after 3 --
        so the pair must not enter the denominator at all.
        """
        result = concordance_index(
            time=np.array([1.0, 3.0]),
            event=np.array([0.0, 1.0]),
            risk=np.array([0.0, 1.0]),
        )
        assert math.isnan(result)

    def test_incomparable_censored_pairs_are_out_of_the_denominator(self):
        """The classic c-index bug: counting the censored sample as if it
        had failed at its censoring time.

        Patient 0 is censored at t=1 with a very high risk. Only the pair
        (1, 2) is comparable, and it is discordant, so the answer is 0.0.
        An implementation that treated patient 0 as an event would find
        two extra (concordant) pairs and report 2/3.
        """
        got = concordance_index(
            time=np.array([1.0, 2.0, 3.0]),
            event=np.array([0.0, 1.0, 1.0]),
            risk=np.array([10.0, 0.0, 1.0]),
        )
        assert got == pytest.approx(0.0)
        assert got != pytest.approx(2.0 / 3.0)

    def test_tied_times_are_not_comparable(self):
        """Two events at the same time carry no ordering information."""
        assert math.isnan(
            concordance_index(
                time=np.array([4.0, 4.0]),
                event=np.array([1.0, 1.0]),
                risk=np.array([1.0, 0.0]),
            )
        )

    def test_a_fully_censored_cohort_returns_nan(self):
        assert math.isnan(
            concordance_index(
                time=np.array([1.0, 2.0, 3.0]),
                event=np.zeros(3),
                risk=np.array([3.0, 2.0, 1.0]),
            )
        )

    def test_length_mismatch_raises(self):
        with pytest.raises(ValueError, match="share a length"):
            concordance_index(
                time=np.zeros(3), event=np.zeros(3), risk=np.zeros(2)
            )


# ------------------------------------------------------------------------------
# Task wiring.
# ------------------------------------------------------------------------------


class TestStatsAndSetup:
    def test_probs_to_preds_is_unavailable(self):
        with pytest.raises(NotImplementedError):
            _make_task().probs_to_preds(torch.zeros(2, 1))


class TestTransforms:
    def test_final_transform_has_no_label_processor(self):
        """The target is a continuous time -- encoding it as a class key
        would be nonsense.
        """
        final = _make_task().get_final_transform()
        assert isinstance(final, TaskTransform)
        assert final.label_processor is None

    def test_final_transform_available_before_setup(self):
        task = SurvivalTask(max_tiles=10, head_config=HEAD_CFG, device="cpu")
        assert isinstance(task.get_final_transform(), TaskTransform)


class TestHead:
    def test_build_head_is_abmil_with_a_single_risk_output(self):
        head = _make_task().get_head()
        assert isinstance(head, ABMILHead)
        assert head.nb_classes == 1

        out = head(
            torch.randn(3, 5, HEAD_CFG["in_features"]),
            masks=torch.ones(3, 5, dtype=torch.long),
        )
        assert out.shape == (3, 1)

    def test_explicit_nb_classes_of_one_is_accepted(self):
        task = SurvivalTask(
            max_tiles=10,
            head_config={**HEAD_CFG, "nb_classes": 1},
            device="cpu",
        )
        task.setup(DatasetStats())
        assert task.get_head().nb_classes == 1

    def test_a_multiclass_head_config_is_rejected(self):
        """Silently forcing nb_classes to 1 would hide a misconfigured
        task; the Cox objective has no multi-output form here.
        """
        task = SurvivalTask(
            max_tiles=10,
            head_config={**HEAD_CFG, "nb_classes": 4},
            device="cpu",
        )
        task.setup(DatasetStats())
        with pytest.raises(RuntimeError, match="single risk score"):
            task.get_head()

    def test_head_config_is_not_mutated(self):
        head_config = {**HEAD_CFG}
        task = SurvivalTask(max_tiles=10, head_config=head_config, device="cpu")
        task.setup(DatasetStats())
        task.get_head()
        assert head_config == HEAD_CFG


class TestTrainingHooks:
    @staticmethod
    def _batch() -> dict:
        return {
            "label": torch.tensor([10.0, 20.0, 30.0, 40.0]),
            "event": torch.tensor([1, 0, 1, 0]),
        }

    def test_compute_loss_is_the_cox_partial_likelihood(self):
        task = _make_task()
        batch = self._batch()
        logits = torch.tensor([[0.5], [-0.2], [1.3], [0.0]])

        assert task.compute_loss(logits=logits, batch=batch).item() == (
            pytest.approx(
                cox_ph_loss(
                    risk=logits.squeeze(-1),
                    time=batch["label"],
                    event=batch["event"],
                ).item()
            )
        )

    def test_missing_event_key_raises_an_actionable_error(self):
        task = _make_task()
        with pytest.raises(KeyError, match="event_column"):
            task.compute_loss(
                logits=torch.zeros(2, 1),
                batch={"label": torch.tensor([1.0, 2.0])},
            )

    def test_a_custom_event_key_is_honoured(self):
        task = _make_task(event_key="recurrence_event")
        batch = {
            "label": torch.tensor([10.0, 20.0]),
            "recurrence_event": torch.tensor([1, 0]),
        }
        assert math.isfinite(
            task.compute_loss(
                logits=torch.tensor([[0.5], [-0.2]]), batch=batch
            ).item()
        )

    def test_postprocess_returns_flat_preds_targets_and_events(self):
        task = _make_task()
        batch = self._batch()
        logits = torch.tensor([[0.5], [-0.2], [1.3], [0.0]])

        outputs = task.postprocess(logits=logits, batch=batch)
        assert set(outputs) == {"preds", "targets", "events"}
        for value in outputs.values():
            assert value.shape == (4,)
        # Risk scores pass through unscaled -- the c-index only ranks.
        assert torch.equal(outputs["preds"], logits.squeeze(-1))
        assert torch.equal(outputs["targets"], batch["label"])
        assert torch.equal(outputs["events"], batch["event"])

    def test_compute_metrics_reports_the_c_index_and_the_event_count(self):
        task = _make_task()
        outputs = {
            "preds": torch.tensor([4.0, 3.0, 2.0, 1.0]),
            "targets": torch.tensor([1.0, 2.0, 3.0, 4.0]),
            "events": torch.tensor([1, 1, 1, 1]),
        }
        metrics = task.compute_metrics(outputs)
        assert metrics["c_index"] == pytest.approx(1.0)
        assert metrics["nb_events"] == pytest.approx(4.0)

    def test_compute_metrics_survives_a_split_with_no_event(self):
        task = _make_task()
        metrics = task.compute_metrics({
            "preds": torch.tensor([1.0, 2.0]),
            "targets": torch.tensor([1.0, 2.0]),
            "events": torch.tensor([0, 0]),
        })
        assert math.isnan(metrics["c_index"])
        assert metrics["nb_events"] == 0.0


class TestEndToEnd:
    def test_training_on_separable_bags_raises_the_c_index(self):
        """A short optimization on synthetic bags whose feature mean
        encodes the true risk: if loss, head and metric are wired
        consistently, the c-index must climb well above chance.
        """
        torch.manual_seed(0)
        task = _make_task(max_tiles=6)
        head = task.get_head()

        n = 40
        rng = np.random.default_rng(0)
        signal = rng.normal(size=n)
        # Higher signal -> shorter time to event.
        time = torch.tensor(20.0 - 5.0 * signal, dtype=torch.float32)
        event = torch.ones(n, dtype=torch.int64)
        features = torch.tensor(
            rng.normal(size=(n, 6, HEAD_CFG["in_features"])) * 0.1
            + signal[:, None, None],
            dtype=torch.float32,
        )
        batch = {"features": features, "label": time, "event": event}

        def c_index() -> float:
            with torch.no_grad():
                logits = head(**task.get_model_inputs(batch))
            outputs = task.postprocess(logits=logits, batch=batch)
            return task.compute_metrics(outputs)["c_index"]

        before = c_index()
        optimizer = torch.optim.AdamW(head.parameters(), lr=5e-2)
        for _ in range(150):
            logits = head(**task.get_model_inputs(batch))
            loss = task.compute_loss(logits=logits, batch=batch)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
        after = c_index()

        assert after > 0.9, f"c-index only reached {after} (was {before})"


class TestAZeroEventBatchSkipsTheOptimizerStep:
    """A zero gradient is not a no-op under AdamW: its momentum and
    decoupled weight decay would still move the head on a zero-event
    batch. `train_epoch` must leave the parameters bit-identical
    on such a batch, while the scheduler and the step counter advance so
    the budget and the cosine horizon are unchanged.
    """

    class _Model(torch.nn.Module):
        def __init__(self, task):
            super().__init__()
            self.task = task
            self.head = task.get_head()

        def forward(self, batch):
            return self.head(**self.task.get_model_inputs(batch))

    @staticmethod
    def _batch(event) -> dict:
        n = len(event)
        return {
            "features": torch.randn(n, 4, HEAD_CFG["in_features"]),
            "label": torch.arange(1.0, n + 1.0),
            "event": torch.tensor(event, dtype=torch.int64),
            "sample_id": [f"s{i}" for i in range(n)],
        }

    def _train(self, model, task, optimizer, scheduler, batches, step=0):
        from sepia.accumulator import OutputAccumulator
        from sepia.training import train_epoch

        return train_epoch(
            dataloader=batches,
            model=model,
            task=task,
            optimizer=optimizer,
            accumulator=OutputAccumulator(),
            device="cpu",
            max_steps=100,
            current_step=step,
            scheduler=scheduler,
        )

    def test_the_task_flags_only_batches_without_an_event(self):
        task = _make_task()
        assert task.skip_optimizer_step(self._batch([0, 0, 0]))
        assert not task.skip_optimizer_step(self._batch([0, 1, 0]))

    def test_parameters_are_bit_identical_across_such_a_batch(self):
        torch.manual_seed(0)
        task = _make_task(max_tiles=4)
        model = self._Model(task)
        optimizer = torch.optim.AdamW(
            model.parameters(), lr=1e-2, weight_decay=1e-2
        )
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer, T_max=10
        )
        # One real step first, so AdamW carries momentum into the
        # zero-event batch -- the case where an optimizer step would move
        # the head.
        _, step, _ = self._train(
            model, task, optimizer, scheduler, [self._batch([1, 0, 1])]
        )
        assert step == 1
        before = [p.detach().clone() for p in model.parameters()]
        lr_before = optimizer.param_groups[0]["lr"]

        _, step, _ = self._train(
            model,
            task,
            optimizer,
            scheduler,
            [self._batch([0, 0, 0])],
            step=step,
        )

        for parameter, snapshot in zip(model.parameters(), before, strict=True):
            assert torch.equal(parameter.detach(), snapshot)
        # Still a step: the counter and the schedule moved on.
        assert step == 2
        assert scheduler.last_epoch == 2
        assert optimizer.param_groups[0]["lr"] != lr_before

    def test_a_batch_with_an_event_still_trains(self):
        torch.manual_seed(0)
        task = _make_task(max_tiles=4)
        model = self._Model(task)
        optimizer = torch.optim.AdamW(model.parameters(), lr=1e-2)
        before = [p.detach().clone() for p in model.parameters()]

        self._train(model, task, optimizer, None, [self._batch([1, 0, 1])])

        assert any(
            not torch.equal(parameter.detach(), snapshot)
            for parameter, snapshot in zip(
                model.parameters(), before, strict=True
            )
        )
