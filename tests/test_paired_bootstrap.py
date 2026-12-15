"""The test-set bootstrap over stored predictions.

Every run here is written the way a benchmark run writes one: the real
task scores each head (`compute_metrics`), `BenchmarkLogger.save_predictions`
writes its table, and `Runner._summarise_seed_block` -- the runner's own
code, on an uninitialised `Runner` carrying only the model labels --
averages the heads and records `per_model_metrics`, before
`log_final_results` writes `final_results.json`. So "reproduces the stored
value" is checked against the number the benchmark itself would store.
"""

import json
import math

import numpy as np
import pytest
import torch
from scipy import stats

from sepia.analysis import bootstrap
from sepia.analysis.bootstrap import (
    FEW_UNITS,
    ReproductionError,
    Resampler,
    TrainingVariance,
    UnscorableError,
    check_reproduces,
    frame_to_outputs,
    load_block,
    model_summary,
    paired_difference,
    percentile_interval,
    scoring_task,
    t_quantile,
    training_variance,
    welch_satterthwaite,
)
from sepia.analysis.multiplicity import benjamini_hochberg, holm
from sepia.logging import (
    PREDICTIONS_DIRNAME,
    BenchmarkLogger,
    _per_sample_frame,
)
from sepia.runner import Runner
from sepia.tasks.cellvit_instance_segmentation import (
    CellViTInstanceSegmentationTask,
)
from sepia.tasks.point_detection import PointDetectionTask
from sepia.tasks.segmentation import SegmentationTask
from sepia.tasks.survival import SurvivalTask
from sepia.tasks.tile_classification import TileClassificationTask
from sepia.tasks.tile_regression import TileRegressionTask
from sepia.tasks.wsi_classification import WSIClassificationTask
from sepia.tasks.wsi_regression import WSIRegressionTask

# ==============================================================================
# Writing a run as the benchmark does
# ==============================================================================


def write_run(tmp_path, name, task, blocks, extra_metadata=None):
    """
    Write one run dir and return `(run_dir, final_results)`.

    `blocks` maps a block `(split, prefix, shared_eval_set)` to a list of
    heads `(label, tensors, sample_ids)`; every block must list the same
    labels in the same order (one per trained model), as the runner's are.
    """
    logger = BenchmarkLogger(experiment_name=name, output_dir=tmp_path / name)
    shim = object.__new__(Runner)
    shim.task = task
    shim.logger = logger
    logger.log_run_metadata(shim._task_metadata())
    if extra_metadata:
        logger.log_run_metadata(extra_metadata)
    final = {}
    for (split, prefix, shared), heads in blocks.items():
        shim._model_labels = [label for label, _, _ in heads]
        seed_metrics = []
        for label, tensors, sample_ids in heads:
            seed_metrics.append(task.compute_metrics(dict(tensors)))
            logger.save_predictions(
                tensors=tensors,
                sample_ids=sample_ids,
                split=split,
                fold=label.get("fold"),
                seed=label.get("seed"),
            )
        final.update(
            shim._summarise_seed_block(
                seed_metrics=seed_metrics,
                split=split,
                prefix=prefix,
                shared_eval_set=shared,
            )
        )
    logger.log_final_results(final)
    payload = json.loads((logger.run_dir / "final_results.json").read_text())
    return logger.run_dir, payload


def _classification_outputs(rng, n, nb_classes, signal):
    targets = torch.from_numpy(rng.integers(0, nb_classes, n))
    logits = torch.from_numpy(rng.normal(size=(n, nb_classes))).float()
    logits[torch.arange(n), targets] += signal
    if nb_classes == 2:
        probs = torch.sigmoid(logits[:, 1] - logits[:, 0])
        preds = (probs > 0.5).float()
    else:
        probs = logits.softmax(dim=1)
        preds = probs.argmax(dim=1)
    return {"probs": probs, "preds": preds, "targets": targets}


def _classification_task(nb_classes, cls=TileClassificationTask, **kwargs):
    task = cls(head_config={}, **kwargs)
    task.nb_classes = nb_classes
    return task


def _single_split(rng, task, make, n=60, seeds=3, ids=None):
    ids = ids or [f"s{i:03d}" for i in range(n)]
    heads = [
        ({"fold": None, "seed": s}, make(rng, n), ids) for s in range(seeds)
    ]
    return {("test", "", True): heads}


def _counts(rng, n, nb_classes, dtype=torch.int64, extra=None):
    tp = torch.from_numpy(rng.integers(0, 50, (n, nb_classes))).to(dtype)
    fp = torch.from_numpy(rng.integers(0, 20, (n, nb_classes))).to(dtype)
    fn = torch.from_numpy(rng.integers(0, 20, (n, nb_classes))).to(dtype)
    out = {"tp": tp, "fp": fp, "fn": fn}
    if extra:
        out[extra] = tp.double() * torch.from_numpy(
            rng.uniform(0.5, 1, (n, nb_classes))
        )
    return out


def _survival_outputs(rng, n):
    return {
        "preds": torch.from_numpy(rng.normal(size=n)).float(),
        "targets": torch.from_numpy(rng.uniform(1, 100, n)).float(),
        "events": torch.from_numpy(rng.integers(0, 2, n)).float(),
    }


def _regression_outputs(rng, n):
    targets = torch.from_numpy(rng.integers(0, 60, n)).float()
    return {
        "preds": targets + torch.from_numpy(rng.normal(0, 5, n)).float(),
        "targets": targets,
    }


#: (name, task factory, block factory, headline metric), one per task type.
TASK_CASES = [
    (
        "tile_binary",
        lambda: _classification_task(2),
        lambda rng, t: _single_split(
            rng, t, lambda r, n: _classification_outputs(r, n, 2, 1.0)
        ),
        "auroc",
    ),
    (
        "tile_ordinal",
        lambda: _classification_task(4),
        lambda rng, t: _single_split(
            rng, t, lambda r, n: _classification_outputs(r, n, 4, 1.5)
        ),
        "kappa",
    ),
    (
        "lysto_qwk",
        lambda: TileRegressionTask(head_config={}),
        lambda rng, t: _single_split(rng, t, _regression_outputs),
        "qwk",
    ),
    (
        "segmentation",
        lambda: SegmentationTask(head_config={"nb_classes": 4}),
        lambda rng, t: _single_split(rng, t, lambda r, n: _counts(r, n, 4)),
        "dice",
    ),
    (
        "binary_segmentation",
        lambda: SegmentationTask(head_config={"nb_classes": 2}),
        lambda rng, t: _single_split(
            rng,
            t,
            lambda r, n: {
                **_counts(r, n, 1),
                "pred_pos": torch.from_numpy(r.integers(0, 99, (n, 1))),
                "pixel_total": torch.full((n, 1), 4096),
            },
        ),
        "dice",
    ),
    (
        "cellvit_pq",
        lambda: CellViTInstanceSegmentationTask(head_config={"nc_classes": 3}),
        lambda rng, t: _single_split(
            rng,
            t,
            lambda r, n: _counts(r, n, 2, torch.float64, extra="sum_iou"),
        ),
        "mpq",
    ),
    (
        "point_detection",
        lambda: PointDetectionTask(
            hit_radius_um=5.0,
            mpp=0.5,
            head_config={"nb_classes": 3},
            class_names=("a", "b", "c"),
        ),
        lambda rng, t: _single_split(
            rng,
            t,
            lambda r, n: _counts(r, n, 3, torch.float64, extra="sum_distance"),
        ),
        "mf1",
    ),
    (
        "survival",
        lambda: SurvivalTask(max_tiles=8, head_config={}),
        lambda rng, t: _single_split(rng, t, _survival_outputs),
        "c_index",
    ),
    (
        "wsi_regression",
        lambda: WSIRegressionTask(max_tiles=8, head_config={}),
        lambda rng, t: _single_split(rng, t, _regression_outputs),
        "spearman",
    ),
]


def _kfold_fixed_test(rng, n_folds=5, seeds=3, n=40, drop=None):
    """PRECISE's design: every (fold, seed) scored on one test set, ids in
    its `sub-XX_ses-YY_x_y` format (four tiles a patient).

    `drop` removes one (fold, seed) model, as `_train_seeded_models` drops
    a model with no selected epoch.
    """
    ids = [f"sub-{i // 4:02d}_ses-01_{i:06d}_000000" for i in range(n)]
    heads = []
    for fold in range(n_folds):
        for s in range(seeds):
            if (fold, s) == drop:
                continue
            heads.append((
                {"fold": fold, "seed": fold * seeds + s},
                _counts(rng, n, 3),
                ids,
            ))
    return {("test", "test_", True): heads}


def _nested(rng, n_outer=3, n_inner=2, seeds=2, per_fold=12, external=16):
    """ADEL's design: rotating internal test, fixed external test."""
    internal, fixed = [], []
    ext_ids = [f"ext{i:02d}" for i in range(external)]
    ext_targets = torch.from_numpy(rng.integers(0, 4, external))
    fold = 0
    for outer in range(n_outer):
        ids = [f"case{outer}_{i:02d}" for i in range(per_fold)]
        targets = torch.from_numpy(rng.integers(0, 4, per_fold))
        for _ in range(n_inner):
            for s in range(seeds):
                label = {
                    "fold": fold,
                    "seed": fold * seeds + s,
                    "outer_fold": outer,
                }
                out = _classification_outputs(rng, per_fold, 4, 2.0)
                out["targets"] = targets
                internal.append((label, out, ids))
                ext = _classification_outputs(rng, external, 4, 2.0)
                ext["targets"] = ext_targets
                fixed.append((label, ext, ext_ids))
            fold += 1
    return {
        ("test_her2match", "test_her2match_", True): fixed,
        ("internal_test", "internal_test_", False): internal,
    }


# ==============================================================================
# Reproducing the stored value
# ==============================================================================


class TestTables:
    def test_frame_round_trip_rebuilds_every_tensor(self):
        tensors = {
            "probs": torch.rand(5, 3),
            "preds": torch.arange(5),
            "tp": torch.ones(5, 1, dtype=torch.int64),
        }
        frame = _per_sample_frame(tensors, [f"s{i}" for i in range(5)])
        frame.insert(1, "split", "test")
        frame.insert(2, "seed", 0)
        back = frame_to_outputs(frame)
        assert set(back) == set(tensors)
        for key, value in tensors.items():
            assert back[key].shape == value.shape
            assert back[key].dtype == value.dtype
            assert torch.equal(back[key], value)


class TestReproduction:
    @pytest.mark.parametrize(
        ("name", "make_task", "make_blocks", "metric"),
        TASK_CASES,
        ids=[case[0] for case in TASK_CASES],
    )
    def test_every_task_type_gives_back_the_stored_value(
        self, tmp_path, name, make_task, make_blocks, metric
    ):
        rng = np.random.default_rng(0)
        task = make_task()
        run_dir, payload = write_run(
            tmp_path, name, task, make_blocks(rng, task)
        )
        block = load_block(
            name, run_dir / PREDICTIONS_DIRNAME, payload, "test", metric
        )
        assert check_reproduces(block) == pytest.approx(payload[metric], abs=0)
        assert len(block.heads) == 3

    def test_kfold_fixed_test_with_a_dropped_model(self, tmp_path):
        # 14 heads over five folds: the bare value is the mean of the fold
        # means, which differs from the mean over heads.
        rng = np.random.default_rng(1)
        task = SegmentationTask(head_config={"nb_classes": 3})
        run_dir, payload = write_run(
            tmp_path, "precise", task, _kfold_fixed_test(rng, drop=(2, 1))
        )
        block = load_block(
            "m", run_dir / PREDICTIONS_DIRNAME, payload, "test", "dice"
        )
        assert len(block.heads) == 14
        assert payload["test_dice"] != pytest.approx(
            payload["test_dice_seed_mean"]
        )
        assert check_reproduces(block) == payload["test_dice"]
        assert block.design == "fixed"

    def test_nested_rotating_and_external_blocks(self, tmp_path):
        rng = np.random.default_rng(2)
        task = _classification_task(4, WSIClassificationTask, max_tiles=8)
        run_dir, payload = write_run(tmp_path, "adel", task, _nested(rng))
        internal = load_block(
            "m",
            run_dir / PREDICTIONS_DIRNAME,
            payload,
            "internal_test",
            "kappa",
        )
        external = load_block(
            "m",
            run_dir / PREDICTIONS_DIRNAME,
            payload,
            "test_her2match",
            "kappa",
        )
        assert internal.design == "rotating" and external.design == "fixed"
        assert check_reproduces(internal) == payload["internal_test_kappa"]
        assert check_reproduces(external) == payload["test_her2match_kappa"]
        # The outer-fold means the nested comparison pairs on: one per
        # outer fold, averaging back to the stored value.
        means = internal.fold_means()
        assert sorted(means) == [0, 1, 2]
        assert np.mean(list(means.values())) == pytest.approx(
            payload["internal_test_kappa"]
        )
        assert external.fold_means() is None

    def test_a_tampered_table_is_refused(self, tmp_path):
        rng = np.random.default_rng(3)
        task = _classification_task(2)
        blocks = _single_split(
            rng, task, lambda r, n: _classification_outputs(r, n, 2, 1.0)
        )
        run_dir, payload = write_run(tmp_path, "t", task, blocks)
        payload["per_model_metrics"][-1]["entries"][0]["metrics"]["auroc"] += (
            0.01
        )
        block = load_block(
            "t", run_dir / PREDICTIONS_DIRNAME, payload, "test", "auroc"
        )
        with pytest.raises(ReproductionError, match="seed=0"):
            check_reproduces(block)

    def test_a_metric_the_columns_cannot_give_is_refused(self, tmp_path):
        rng = np.random.default_rng(4)
        task = _classification_task(2)
        blocks = _single_split(
            rng, task, lambda r, n: _classification_outputs(r, n, 2, 1.0)
        )
        run_dir, payload = write_run(tmp_path, "t", task, blocks)
        payload["kappa"] = 0.5  # binary tasks compute no kappa
        payload["per_model_metrics"][-1]["entries"][0]["metrics"]["kappa"] = 0.5
        block = load_block(
            "t", run_dir / PREDICTIONS_DIRNAME, payload, "test", "kappa"
        )
        with pytest.raises(UnscorableError, match="gives no 'kappa'"):
            check_reproduces(block)

    def test_an_unknown_task_is_refused(self):
        with pytest.raises(UnscorableError, match="no known scoring state"):
            scoring_task({"task": "RetrievalTask"})

    def test_task_state_comes_from_metadata_then_config_then_default(self):
        assert scoring_task({"task": "TileRegressionTask"}).qwk_bin_edges == (
            0,
            1,
            6,
            11,
            21,
            51,
        )
        assert (
            scoring_task(
                {"task": "TileRegressionTask"}, {"qwk_bin_edges": None}
            ).qwk_bin_edges
            is None
        )
        assert (
            scoring_task({
                "task": "TileClassificationTask",
                "nb_classes": 7,
            }).nb_classes
            == 7
        )
        with pytest.raises(UnscorableError, match="nb_classes"):
            scoring_task({"task": "TileClassificationTask"})


# ==============================================================================
# Resampling
# ==============================================================================


def _two_models(tmp_path, correlated=True, n=80):
    """Two binary classifiers on one 3-seed test set, two tiles a patient."""
    rng = np.random.default_rng(5)
    ids = [f"pat{i // 2:03d}_tile{i % 2}" for i in range(n)]
    targets = torch.from_numpy(rng.integers(0, 2, n))
    base = rng.normal(size=n) + 1.2 * (targets.numpy() * 2 - 1)
    task = _classification_task(2)
    runs = {}
    for model, shift in (("a", 0.0), ("b", 0.4)):
        heads = []
        for s in range(3):
            noise = rng.normal(0, 0.3 if correlated else 3.0, n)
            score = base + noise + shift * rng.normal(size=n)
            probs = torch.sigmoid(torch.from_numpy(score)).float()
            heads.append((
                {"fold": None, "seed": s},
                {
                    "probs": probs,
                    "preds": (probs > 0.5).float(),
                    "targets": targets,
                },
                ids,
            ))
        run_dir, payload = write_run(
            tmp_path, model, task, {("test", "", True): heads}
        )
        runs[model] = load_block(
            model, run_dir / PREDICTIONS_DIRNAME, payload, "test", "auroc"
        )
    return runs


def _patient(sample_id):
    return sample_id.split("_")[0]


class TestResampling:
    def test_units_are_resampled_whole(self, tmp_path):
        runs = _two_models(tmp_path)
        resampler = Resampler(list(runs.values()), _patient, seed=0)
        assert resampler.n_units == 40 and resampler.n_samples == 80
        counts = resampler.counts(3)
        assert counts.sum() == 40
        rows = resampler.head_rows(runs["a"], counts)[0]
        drawn = np.bincount(rows, minlength=80)
        ids = runs["a"].heads[0].sample_ids
        for patient, count in zip(resampler.units, counts, strict=True):
            tiles = [i for i, s in enumerate(ids) if _patient(s) == patient]
            assert list(drawn[tiles]) == [count] * len(tiles)

    def test_replicates_are_deterministic_under_a_seed(self, tmp_path):
        runs = _two_models(tmp_path)
        first = Resampler(list(runs.values()), _patient, seed=7).replicates(
            runs["a"], 50
        )
        again = Resampler(list(runs.values()), _patient, seed=7).replicates(
            runs["a"], 50
        )
        other = Resampler(list(runs.values()), _patient, seed=8).replicates(
            runs["a"], 50
        )
        np.testing.assert_array_equal(first, again)
        assert not np.array_equal(first, other)

    def test_paired_is_narrower_than_unpaired_when_models_correlate(
        self, tmp_path
    ):
        runs = _two_models(tmp_path, correlated=True)
        blocks = list(runs.values())
        shared = Resampler(blocks, _patient, seed=0)
        a, b = (
            shared.replicates(runs["a"], 200),
            shared.replicates(runs["b"], 200),
        )
        independent = Resampler(blocks, _patient, seed=1).replicates(
            runs["b"], 200
        )
        va, vb = check_reproduces(runs["a"]), check_reproduces(runs["b"])
        kwargs = {
            "training_a": runs["a"].training_variance(),
            "training_b": runs["b"].training_variance(),
            "n_units": shared.n_units,
        }
        paired = paired_difference(va, vb, a, b, **kwargs)
        unpaired = paired_difference(va, vb, a, independent, **kwargs)
        assert paired["se_test"] < 0.6 * unpaired["se_test"]
        assert paired["difference"] == pytest.approx(va - vb)

    def test_models_on_different_samples_are_not_paired(self, tmp_path):
        runs = _two_models(tmp_path)
        runs["b"].heads[0].sample_ids = (
            runs["b"].heads[0].sample_ids[::-1].copy()
        )
        runs["b"].heads[0].sample_ids[0] = "elsewhere_tile0"
        with pytest.raises(UnscorableError, match="same 'test' samples"):
            Resampler(list(runs.values()), _patient)

    def test_nested_heads_are_scored_on_their_own_outer_folds_draw(
        self, tmp_path
    ):
        rng = np.random.default_rng(6)
        task = _classification_task(4, WSIClassificationTask, max_tiles=8)
        run_dir, payload = write_run(tmp_path, "adel", task, _nested(rng))
        block = load_block(
            "m",
            run_dir / PREDICTIONS_DIRNAME,
            payload,
            "internal_test",
            "kappa",
        )
        resampler = Resampler([block], lambda s: s, seed=0)
        assert resampler.n_units == 36
        counts = resampler.counts(0)
        for head, rows in zip(
            block.heads, resampler.head_rows(block, counts), strict=True
        ):
            outer = head.label["outer_fold"]
            own = [resampler.units.index(s) for s in head.sample_ids]
            assert len(rows) == counts[own].sum()
            assert all(
                s.startswith(f"case{outer}_") for s in head.sample_ids[rows]
            )
        reps = resampler.replicates(block, 30)
        assert np.isfinite(reps).sum() >= 25

    def test_percentile_interval_and_holm(self):
        values = np.arange(1, 1001, dtype=float)
        low, high = percentile_interval(values)
        assert low == pytest.approx(np.percentile(values, 2.5))
        assert high == pytest.approx(np.percentile(values, 97.5))
        assert holm([0.01, 0.04, 0.03]) == pytest.approx([0.03, 0.06, 0.06])

    def test_p_value_is_small_for_a_clear_difference(self):
        a = np.full(999, 0.8) + np.linspace(-0.01, 0.01, 999)
        b = np.full(999, 0.6)
        quiet = TrainingVariance(1e-6, 2, "seeds", 3)
        kwargs = {"training_a": quiet, "training_b": quiet, "n_units": 30}
        result = paired_difference(0.8, 0.6, a, b, **kwargs)
        assert result["p_value"] < 1e-6
        same = paired_difference(0.7, 0.7, a, a, **kwargs)
        assert same["p_value"] == 1.0


# ==============================================================================
# Training variance and the training-aware comparison
# ==============================================================================


class TestTrainingVariance:
    def test_single_split_is_the_variance_of_the_seed_mean(self):
        tv = training_variance([0.70, 0.72, 0.75], None)
        assert tv.variance == pytest.approx(
            np.var([0.70, 0.72, 0.75], ddof=1) / 3
        )
        assert (tv.df, tv.unit, tv.n) == (2, "seeds", 3)

    def test_fixed_test_folds_take_the_fold_means(self):
        values = [0.6, 0.62, 0.7, 0.71, 0.8]
        groups = [[0, 1], [2, 3], [4]]
        means = [0.61, 0.705, 0.8]
        tv = training_variance(values, groups)
        assert tv.variance == pytest.approx(np.var(means, ddof=1) / 3)
        assert (tv.df, tv.unit, tv.n) == (2, "folds_fixed_test", 3)
        assert training_variance(values, groups, outer=True).unit == (
            "outer_folds_fixed_test"
        )

    def test_rotating_folds_take_the_spread_within_each_outer_fold(self):
        # Each outer fold is scored on its own cases, so the fold means
        # differ by test set too; only the spread within a fold is training.
        values = [0.5, 0.52, 0.9, 0.96, 0.7, 0.7]
        groups = [[0, 1], [2, 3], [4, 5]]
        parts = [np.var(values[i : i + 2], ddof=1) / 2 / 9 for i in (0, 2, 4)]
        tv = training_variance(values, groups, rotating=True, outer=True)
        assert tv.variance == pytest.approx(sum(parts))
        assert tv.variance < np.var([0.51, 0.93, 0.7], ddof=1) / 3
        assert tv.df == pytest.approx(
            sum(parts) ** 2 / sum(p**2 / 1 for p in parts if p > 0)
        )
        assert tv.unit == "heads within outer folds"

    def test_one_head_has_no_training_variance(self):
        assert math.isnan(training_variance([0.7], None).variance)
        rotating = training_variance(
            [0.5, 0.6, 0.7], [[0, 1], [2]], rotating=True, outer=True
        )
        assert math.isnan(rotating.variance)

    def test_welch_satterthwaite(self):
        assert welch_satterthwaite([1.0], [7]) == 7
        # Two equal parts with equal df: twice the df.
        assert welch_satterthwaite([1.0, 1.0], [4, 4]) == pytest.approx(8)
        assert welch_satterthwaite([1.0, 0.0], [4, 0]) == pytest.approx(4)
        assert welch_satterthwaite([0.0, 0.0], [4, 4]) == math.inf
        assert math.isnan(welch_satterthwaite([1.0, float("nan")], [4, 4]))

    def test_is_the_runners_seed_interval_on_a_single_split(self, tmp_path):
        rng = np.random.default_rng(10)
        task = _classification_task(2)
        blocks = _single_split(
            rng, task, lambda r, n: _classification_outputs(r, n, 2, 1.0)
        )
        run_dir, payload = write_run(tmp_path, "t", task, blocks)
        block = load_block(
            "t", run_dir / PREDICTIONS_DIRNAME, payload, "test", "auroc"
        )
        with pytest.raises(RuntimeError, match="check_reproduces"):
            block.training_variance()
        check_reproduces(block)
        tv = block.training_variance()
        assert tv.unit == payload["auroc_seed_ci95_unit"] == "seeds"
        assert t_quantile(tv.df) * math.sqrt(tv.variance) == pytest.approx(
            payload["auroc_seed_ci95"], rel=1e-12
        )

    def test_is_the_runners_fold_interval_on_a_fixed_test_set(self, tmp_path):
        # PRECISE with a dropped model: the interval over the fold means.
        rng = np.random.default_rng(11)
        task = SegmentationTask(head_config={"nb_classes": 3})
        run_dir, payload = write_run(
            tmp_path, "precise", task, _kfold_fixed_test(rng, drop=(2, 1))
        )
        block = load_block(
            "m", run_dir / PREDICTIONS_DIRNAME, payload, "test", "dice"
        )
        check_reproduces(block)
        tv = block.training_variance()
        assert tv.unit == payload["test_dice_seed_ci95_unit"]
        assert tv.unit == "folds_fixed_test" and tv.n == 5
        assert t_quantile(tv.df) * math.sqrt(tv.variance) == pytest.approx(
            payload["test_dice_seed_ci95"], rel=1e-12
        )

    def test_nested_external_block_is_outer_folds_fixed_test(self, tmp_path):
        rng = np.random.default_rng(12)
        task = _classification_task(4, WSIClassificationTask, max_tiles=8)
        run_dir, payload = write_run(tmp_path, "adel", task, _nested(rng))
        external = load_block(
            "m",
            run_dir / PREDICTIONS_DIRNAME,
            payload,
            "test_her2match",
            "kappa",
        )
        check_reproduces(external)
        tv = external.training_variance()
        assert tv.unit == payload["test_her2match_kappa_seed_ci95_unit"]
        assert t_quantile(tv.df) * math.sqrt(tv.variance) == pytest.approx(
            payload["test_her2match_kappa_seed_ci95"], rel=1e-12
        )
        internal = load_block(
            "m",
            run_dir / PREDICTIONS_DIRNAME,
            payload,
            "internal_test",
            "kappa",
        )
        check_reproduces(internal)
        assert internal.training_variance().unit == "heads within outer folds"


def _quiet(variance=0.0, df=2):
    return TrainingVariance(variance, df, "seeds", df + 1)


class TestTrainingAwareComparison:
    def test_seed_spread_the_replicates_never_see_is_counted(self):
        # The replicates differ by the same hair on every draw, so a test of
        # the replicates alone would call the gap certain; the heads' own
        # spread swamps it, so equal models are not called different.
        rng = np.random.default_rng(0)
        base = rng.normal(0.8, 0.01, 1999)
        result = paired_difference(
            0.801,
            0.800,
            base + 0.001,
            base,
            training_a=_quiet(0.004**2 / 3),
            training_b=_quiet(0.004**2 / 3),
            n_units=19,
        )
        assert result["se_test"] < 1e-12
        assert result["p_value"] > 0.5
        assert result["ci_low"] < 0 < result["ci_high"]

    def test_the_primary_test_is_welch_t_on_the_total_se(self):
        rng = np.random.default_rng(1)
        a = rng.normal(0.7, 0.02, 4000)
        b = a - 0.01 + rng.normal(0, 0.005, 4000)
        ta = TrainingVariance(2e-5, 2, "seeds", 3)
        tb = TrainingVariance(1e-5, 4, "folds_fixed_test", 5)
        result = paired_difference(
            0.71, 0.70, a, b, training_a=ta, training_b=tb, n_units=10
        )
        se_test = np.std(a - b, ddof=1)
        # SE_boot^2 with the K / (K - 1) correction, K = 10 units.
        parts = [se_test**2 * 10 / 9, 2e-5, 1e-5]
        df = sum(parts) ** 2 / (
            parts[0] ** 2 / 9 + parts[1] ** 2 / 2 + parts[2] ** 2 / 4
        )
        se = math.sqrt(sum(parts))
        assert result["se_test"] == pytest.approx(se_test)
        assert result["se_total"] == pytest.approx(se)
        assert result["df"] == pytest.approx(df)
        assert result["p_value"] == pytest.approx(
            2 * (1 - stats.t.cdf(0.01 / se, df))
        )
        half = stats.t.ppf(0.975, df) * se
        assert result["ci_low"] == pytest.approx(0.01 - half)
        assert result["ci_high"] == pytest.approx(0.01 + half)

    def test_nested_columns_take_the_paired_t_over_outer_folds(self):
        """The heads of an outer fold share its lr and training set, which
        the within-fold spread never sees; the outer-fold difference does.
        No bootstrap term is added to it.
        """
        rng = np.random.default_rng(3)
        a = rng.normal(0.7, 0.02, 500)
        means_a = {0: 0.71, 1: 0.69, 2: 0.74, 3: 0.70, 4: 0.72}
        means_b = {0: 0.70, 1: 0.70, 2: 0.71, 3: 0.68, 4: 0.70}
        result = paired_difference(
            np.mean(list(means_a.values())),
            np.mean(list(means_b.values())),
            a,
            a - 0.01,
            training_a=_quiet(1e-9),
            training_b=_quiet(1e-9),
            n_units=60,
            fold_means_a=means_a,
            fold_means_b=means_b,
        )
        expected = stats.ttest_rel(
            [means_a[f] for f in range(5)], [means_b[f] for f in range(5)]
        )
        assert result["primary_method"] == "paired_outer_folds"
        assert result["df"] == 4
        assert result["p_value"] == pytest.approx(expected.pvalue)
        d = np.array([means_a[f] - means_b[f] for f in range(5)])
        half = stats.t.ppf(0.975, 4) * d.std(ddof=1) / math.sqrt(5)
        assert result["ci_low"] == pytest.approx(d.mean() - half)
        assert result["ci_high"] == pytest.approx(d.mean() + half)
        # The replicates still give the test-set SD, reported beside it.
        assert result["se_test"] == pytest.approx(0.0, abs=1e-12)
        assert result["n_replicates"] == 500

    def test_nested_comparison_needs_both_models_on_the_same_folds(self):
        a = np.linspace(0.6, 0.8, 50)
        kwargs = dict(training_a=_quiet(), training_b=_quiet(), n_units=10)
        with pytest.raises(ValueError, match="go together"):
            paired_difference(
                0.7, 0.6, a, a, fold_means_a={0: 0.7, 1: 0.7}, **kwargs
            )
        with pytest.raises(ValueError, match="different outer folds"):
            paired_difference(
                0.7,
                0.6,
                a,
                a,
                fold_means_a={0: 0.7, 1: 0.7},
                fold_means_b={0: 0.6, 2: 0.6},
                **kwargs,
            )

    def test_single_split_comparisons_stay_welch(self):
        a = np.linspace(0.6, 0.8, 50)
        result = paired_difference(
            0.7,
            0.6,
            a,
            a - 0.1,
            training_a=_quiet(1e-4),
            training_b=_quiet(1e-4),
            n_units=30,
        )
        assert result["primary_method"] == "welch"

    def test_undefined_training_variance_leaves_no_p_value(self):
        a = np.linspace(0.6, 0.8, 100)
        result = paired_difference(
            0.7,
            0.6,
            a,
            a - 0.1,
            training_a=training_variance([0.7], None),
            training_b=_quiet(1e-4),
            n_units=30,
        )
        assert math.isnan(result["p_value"]) and math.isnan(result["ci_low"])
        # No test-only p stands in for it.
        assert not [k for k in result if "test_only" in k]


class TestFewUnits:
    def test_below_twenty_units_the_interval_is_t_type(self):
        rng = np.random.default_rng(2)
        replicates = rng.normal(0.7, 0.03, 2000)
        few = model_summary(0.71, replicates, n_units=5)
        half = (
            stats.t.ppf(0.975, 4)
            * np.std(replicates, ddof=1)
            * math.sqrt(5 / 4)
        )
        assert few["interval_method"] == "t, 4 df"
        assert few["ci_low"] == pytest.approx(0.71 - half)
        assert few["ci_high"] == pytest.approx(0.71 + half)
        low, high = percentile_interval(replicates)
        assert (few["ci_low_percentile"], few["ci_high_percentile"]) == (
            low,
            high,
        )
        many = model_summary(0.71, replicates, n_units=FEW_UNITS)
        assert many["interval_method"] == "percentile"
        assert (many["ci_low"], many["ci_high"]) == (low, high)


# ==============================================================================
# Scoring the headline only
# ==============================================================================


def _mihic_like_block(
    tmp_path, nb_classes=7, n=300, metric="balanced_accuracy"
):
    rng = np.random.default_rng(13)
    task = _classification_task(nb_classes)
    ids = [f"test/c{i % nb_classes}/0009-CD20-{i % 40}-{i}" for i in range(n)]
    blocks = _single_split(
        rng,
        task,
        lambda r, m: _classification_outputs(r, m, nb_classes, 1.0),
        n=n,
        ids=ids,
    )
    run_dir, payload = write_run(tmp_path, "m", task, blocks)
    return load_block(
        "m", run_dir / PREDICTIONS_DIRNAME, payload, "test", metric
    )


class TestHeadlineOnly:
    @pytest.mark.parametrize(
        ("nb_classes", "metric"),
        [(7, "balanced_accuracy"), (4, "kappa"), (4, "auroc"), (2, "auroc")],
    )
    def test_replicates_do_not_run_compute_metrics(
        self, tmp_path, monkeypatch, nb_classes, metric
    ):
        block = _mihic_like_block(tmp_path, nb_classes, metric=metric)
        check_reproduces(block)
        resampler = Resampler([block], lambda s: s.rsplit("-", 1)[0], seed=0)
        fast = resampler.replicates(block, 20)

        calls = []
        full = type(block.task).compute_metrics

        def counting(task, outputs):
            calls.append(1)
            return full(task, outputs)

        monkeypatch.setattr(type(block.task), "compute_metrics", counting)
        again = resampler.replicates(block, 20)
        assert not calls
        monkeypatch.setattr(bootstrap, "_HEADLINE_SCORERS", {})
        slow = resampler.replicates(block, 20)
        assert len(calls) == 20 * len(block.heads)
        np.testing.assert_array_equal(fast, again)
        np.testing.assert_array_equal(fast, slow)

    def test_a_headline_line_that_disagrees_is_refused(
        self, tmp_path, monkeypatch
    ):
        block = _mihic_like_block(tmp_path)
        monkeypatch.setitem(
            bootstrap._HEADLINE_SCORERS,
            ("TileClassificationTask", "balanced_accuracy"),
            lambda task, outputs: 0.5,
        )
        with pytest.raises(ReproductionError, match="headline alone"):
            check_reproduces(block)


def test_holm_keeps_an_undefined_p_value_undefined():
    adjusted = holm([0.01, float("nan"), 0.04])
    assert adjusted[0] == pytest.approx(0.02)
    assert math.isnan(adjusted[1])
    assert adjusted[2] == pytest.approx(0.04)
    # A JSON report stores an undefined p as null.
    assert math.isnan(holm([None, 0.01])[0])


class TestBenjaminiHochberg:
    """The who-beats-whom family: BH over every pair of a
    column, on the primary p-values.
    """

    def test_step_up_adjusted_values_in_input_order(self):
        # Sorted: .005 (k=1), .01 (2), .03 (3), .04 (4); m p / k = .02, .02,
        # .04, .04; the minimum from the top down leaves them as they are.
        assert benjamini_hochberg([0.01, 0.04, 0.03, 0.005]) == pytest.approx([
            0.02,
            0.04,
            0.04,
            0.02,
        ])
        # A larger p further up pulls a smaller one's adjusted value down
        # to its own: .02 x 4 / 2 = .04 > .03 x 4 / 4 = .03.
        assert benjamini_hochberg([0.001, 0.02, 0.025, 0.03]) == pytest.approx([
            0.004,
            0.03,
            0.03,
            0.03,
        ])

    def test_is_the_bh_procedure_at_level_q(self):
        # BH rejects the k smallest p for the largest k with p_(k) <= k q / m.
        rng = np.random.default_rng(0)
        p = np.concatenate([rng.uniform(0, 0.01, 8), rng.uniform(0, 1, 70)])
        q, m = 0.05, p.size
        ordered = np.sort(p)
        passing = [k for k in range(1, m + 1) if ordered[k - 1] <= k * q / m]
        expected = ordered[: max(passing)] if passing else ordered[:0]
        adjusted = np.array(benjamini_hochberg(p.tolist()))
        assert sorted(p[adjusted <= q]) == pytest.approx(sorted(expected))

    def test_rejects_everything_holm_does_and_more(self):
        # 78 pairs at 13 models: BH's adjusted p is never above Holm's.
        rng = np.random.default_rng(1)
        p = np.concatenate([rng.uniform(0, 0.002, 20), rng.uniform(0, 1, 58)])
        bh = np.array(benjamini_hochberg(p.tolist()))
        hm = np.array(holm(p.tolist()))
        assert np.all(bh <= hm + 1e-15)
        assert (bh < 0.05).sum() > (hm < 0.05).sum()

    def test_an_undefined_p_value_stays_undefined_and_is_not_counted(self):
        adjusted = benjamini_hochberg([0.01, float("nan"), None, 0.04])
        assert math.isnan(adjusted[1]) and math.isnan(adjusted[2])
        # m = 2: .01 x 2 / 1 = .02 and .04 x 2 / 2 = .04.
        assert adjusted[0] == pytest.approx(0.02)
        assert adjusted[3] == pytest.approx(0.04)
        assert benjamini_hochberg([]) == []
        assert benjamini_hochberg([0.3]) == [0.3]
        assert max(benjamini_hochberg([0.9, 0.95, 0.99])) <= 1.0


def test_many_undefined_replicates_warn():
    replicates = np.array([0.5] * 95 + [np.nan] * 5)
    with pytest.warns(UserWarning, match="5 of 100 bootstrap replicates"):
        summary = model_summary(0.5, replicates, n_units=40)
    assert summary["n_undefined"] == 5
