import numpy as np
import pytest
import torch

from sepia.tasks.point_detection import (
    PAD_VALUE,
    PointDetectionTask,
    gaussian_heatmap,
    pad_points,
    peak_nms,
    penalty_reduced_focal_loss,
)

HEAD_CFG = {
    "nb_classes": 3,
    "encoder_channels": [8, 16],
    "decoder_channels": [8],
}


def _make_task(**overrides):
    kwargs = {
        "hit_radius_um": 10.0,
        "mpp": 0.478,
        "head_config": HEAD_CFG,
        "target_size": (64, 64),
        "device": "cpu",
    }
    kwargs.update(overrides)
    return PointDetectionTask(**kwargs)


def _as_logits(heatmap: np.ndarray) -> torch.Tensor:
    """
    Inverse-sigmoid a target heatmap so `sigmoid(logits) == heatmap`.

    Lets a test drive `postprocess`/`compute_loss` with an exactly-correct
    prediction, isolating the peak-decoding and matching logic from any
    model behaviour.
    """
    clipped = np.clip(heatmap, 1e-6, 1 - 1e-6)
    return torch.from_numpy(np.log(clipped / (1 - clipped)))[None]


class TestGaussianHeatmap:
    def test_peak_is_exactly_one_at_each_point(self):
        points = np.array([[10.0, 20.0], [40.0, 8.0]], dtype=np.float32)
        classes = np.array([0, 2], dtype=np.int64)

        heatmap = gaussian_heatmap(points, classes, (64, 64), 3, sigma=3.0)

        assert heatmap.shape == (3, 64, 64)
        assert heatmap.dtype == np.float32
        assert heatmap[0, 20, 10] == pytest.approx(1.0)
        assert heatmap[2, 8, 40] == pytest.approx(1.0)

    def test_points_land_only_in_their_own_class_channel(self):
        points = np.array([[10.0, 20.0]], dtype=np.float32)
        classes = np.array([1], dtype=np.int64)

        heatmap = gaussian_heatmap(points, classes, (64, 64), 3, sigma=3.0)

        assert heatmap[1].max() == pytest.approx(1.0)
        assert heatmap[0].max() == 0.0
        assert heatmap[2].max() == 0.0

    def test_values_decay_with_distance_and_stay_in_unit_range(self):
        points = np.array([[32.0, 32.0]], dtype=np.float32)
        classes = np.array([0], dtype=np.int64)

        heatmap = gaussian_heatmap(points, classes, (64, 64), 1, sigma=4.0)

        assert heatmap.min() >= 0.0
        assert heatmap.max() <= 1.0
        assert heatmap[0, 32, 32] > heatmap[0, 32, 36] > heatmap[0, 32, 44]

    def test_larger_sigma_spreads_the_peak_wider(self):
        points = np.array([[32.0, 32.0]], dtype=np.float32)
        classes = np.array([0], dtype=np.int64)

        narrow = gaussian_heatmap(points, classes, (64, 64), 1, sigma=2.0)
        wide = gaussian_heatmap(points, classes, (64, 64), 1, sigma=8.0)

        assert wide[0, 32, 38] > narrow[0, 32, 38]
        assert wide.sum() > narrow.sum()

    def test_overlapping_peaks_combine_by_max_not_sum(self):
        # Two points 2px apart with a wide sigma overlap heavily. Summing
        # would push the target above 1.0, which is unreachable for a
        # bounded regression target and would make peak height encode
        # local density rather than presence.
        points = np.array([[32.0, 32.0], [34.0, 32.0]], dtype=np.float32)
        classes = np.array([0, 0], dtype=np.int64)

        heatmap = gaussian_heatmap(points, classes, (64, 64), 1, sigma=6.0)

        assert heatmap.max() == pytest.approx(1.0)

    def test_empty_point_set_yields_all_zero_heatmap(self):
        heatmap = gaussian_heatmap(
            np.zeros((0, 2), dtype=np.float32),
            np.zeros((0,), dtype=np.int64),
            (32, 32),
            2,
            sigma=3.0,
        )

        assert heatmap.shape == (2, 32, 32)
        assert not heatmap.any()

    def test_out_of_range_class_is_skipped_not_crashed(self):
        points = np.array([[10.0, 10.0], [20.0, 20.0]], dtype=np.float32)
        classes = np.array([0, 5], dtype=np.int64)  # 5 >= nb_classes

        heatmap = gaussian_heatmap(points, classes, (32, 32), 2, sigma=2.0)

        assert heatmap[0, 10, 10] == pytest.approx(1.0)
        assert heatmap[1].max() == 0.0

    def test_non_positive_sigma_is_rejected(self):
        with pytest.raises(ValueError, match="sigma must be > 0"):
            gaussian_heatmap(
                np.array([[1.0, 1.0]], dtype=np.float32),
                np.array([0], dtype=np.int64),
                (8, 8),
                1,
                sigma=0.0,
            )


class TestPadPoints:
    def test_pads_to_fixed_width_and_reports_true_count(self):
        points = np.array([[1.0, 2.0], [3.0, 4.0]], dtype=np.float32)
        classes = np.array([0, 1], dtype=np.int64)

        xy, cls, n = pad_points(points, classes, max_points=5)

        assert xy.shape == (5, 2)
        assert cls.shape == (5,)
        assert n == 2
        np.testing.assert_allclose(xy[:2], points)
        np.testing.assert_array_equal(cls[:2], classes)
        assert (xy[2:] == PAD_VALUE).all()
        assert (cls[2:] == PAD_VALUE).all()

    def test_empty_input_gives_all_padding(self):
        xy, cls, n = pad_points(
            np.zeros((0, 2), dtype=np.float32),
            np.zeros((0,), dtype=np.int64),
            max_points=3,
        )

        assert n == 0
        assert (xy == PAD_VALUE).all()
        assert (cls == PAD_VALUE).all()

    def test_overflow_is_truncated_to_max_points(self):
        points = np.arange(20, dtype=np.float32).reshape(10, 2)
        classes = np.zeros(10, dtype=np.int64)

        xy, cls, n = pad_points(points, classes, max_points=4)

        assert n == 4
        assert xy.shape == (4, 2)


class TestPeakNMS:
    def test_isolated_peaks_all_survive(self):
        heatmap = torch.zeros(1, 1, 32, 32)
        heatmap[0, 0, 5, 5] = 0.9
        heatmap[0, 0, 20, 20] = 0.8

        mask = peak_nms(heatmap, nms_kernel_size=3, conf_threshold=0.5)

        assert mask.sum().item() == 2
        assert mask[0, 0, 5, 5]
        assert mask[0, 0, 20, 20]

    def test_two_peaks_closer_than_kernel_collapse_to_one(self):
        heatmap = torch.zeros(1, 1, 32, 32)
        heatmap[0, 0, 10, 10] = 0.9
        heatmap[0, 0, 10, 11] = 0.7  # adjacent, weaker

        mask = peak_nms(heatmap, nms_kernel_size=3, conf_threshold=0.5)

        assert mask.sum().item() == 1
        assert mask[0, 0, 10, 10]
        assert not mask[0, 0, 10, 11]

    def test_same_pair_survives_separately_with_a_kernel_of_one(self):
        # kernel_size=1 makes max-pool the identity, so NMS suppresses
        # nothing -- proves the collapse above is the kernel's doing.
        heatmap = torch.zeros(1, 1, 32, 32)
        heatmap[0, 0, 10, 10] = 0.9
        heatmap[0, 0, 10, 11] = 0.7

        mask = peak_nms(heatmap, nms_kernel_size=1, conf_threshold=0.5)

        assert mask.sum().item() == 2

    def test_below_threshold_peaks_are_dropped(self):
        heatmap = torch.zeros(1, 1, 32, 32)
        heatmap[0, 0, 5, 5] = 0.9
        heatmap[0, 0, 20, 20] = 0.3  # below threshold

        mask = peak_nms(heatmap, nms_kernel_size=3, conf_threshold=0.5)

        assert mask.sum().item() == 1
        assert mask[0, 0, 5, 5]

    def test_wider_kernel_suppresses_a_more_distant_neighbour(self):
        heatmap = torch.zeros(1, 1, 32, 32)
        heatmap[0, 0, 10, 10] = 0.9
        heatmap[0, 0, 10, 13] = 0.7  # 3px away

        kept_small = peak_nms(heatmap, 3, 0.5).sum().item()
        kept_large = peak_nms(heatmap, 9, 0.5).sum().item()

        assert kept_small == 2
        assert kept_large == 1

    def test_exactly_tied_adjacent_pixels_yield_one_peak(self):
        # Two adjacent pixels of identical value both equal the pooled max.
        # Without a tie-break both are emitted, which is how a single
        # annotation on a half-pixel coordinate turns into two detections.
        heatmap = torch.zeros(1, 1, 32, 32)
        heatmap[0, 0, 10, 10] = 0.9
        heatmap[0, 0, 10, 11] = 0.9  # exact tie

        mask = peak_nms(heatmap, nms_kernel_size=3, conf_threshold=0.5)

        assert mask.sum().item() == 1
        # Raster order keeps the earlier of the two.
        assert mask[0, 0, 10, 10]
        assert not mask[0, 0, 10, 11]

    def test_half_pixel_point_produces_exactly_one_detection(self):
        # The end-to-end version of the above, through the real target
        # renderer: a point at x = 10.5 sits exactly between two pixels.
        points = np.array([[10.5, 12.0]], dtype=np.float32)
        classes = np.array([0], dtype=np.int64)
        heatmap = gaussian_heatmap(points, classes, (32, 32), 1, sigma=2.0)

        mask = peak_nms(
            torch.from_numpy(heatmap)[None],
            nms_kernel_size=3,
            conf_threshold=0.5,
        )

        assert mask.sum().item() == 1

    def test_even_kernel_is_rejected(self):
        with pytest.raises(ValueError, match="must be odd"):
            peak_nms(
                torch.zeros(1, 1, 8, 8), nms_kernel_size=4, conf_threshold=0.5
            )


class TestRoundTrip:
    """Points in -> heatmap -> peaks out recovers the input points."""

    def test_postprocess_recovers_every_input_point_exactly(self):
        points = np.array(
            [[10.0, 12.0], [40.0, 20.0], [25.0, 50.0]], dtype=np.float32
        )
        classes = np.array([0, 1, 2], dtype=np.int64)
        heatmap = gaussian_heatmap(points, classes, (64, 64), 3, sigma=3.0)

        task = _make_task()
        xy, cls, n = pad_points(points, classes, 512)
        batch = {
            "heatmap": torch.from_numpy(heatmap)[None],
            "points_xy": torch.from_numpy(xy)[None],
            "points_class": torch.from_numpy(cls)[None],
            "n_points": torch.tensor([n]),
        }

        outputs = task.postprocess(_as_logits(heatmap), batch)

        # One TP per class, no FP, no FN, and every match at distance 0.
        np.testing.assert_allclose(outputs["tp"].numpy(), [[1.0, 1.0, 1.0]])
        np.testing.assert_allclose(outputs["fp"].numpy(), [[0.0, 0.0, 0.0]])
        np.testing.assert_allclose(outputs["fn"].numpy(), [[0.0, 0.0, 0.0]])
        np.testing.assert_allclose(
            outputs["sum_distance"].numpy(), [[0.0, 0.0, 0.0]], atol=1e-9
        )

    def test_round_trip_scores_a_perfect_f1(self):
        points = np.array([[10.0, 12.0], [40.0, 20.0]], dtype=np.float32)
        classes = np.array([0, 1], dtype=np.int64)
        heatmap = gaussian_heatmap(points, classes, (64, 64), 3, sigma=3.0)

        task = _make_task(class_names=["a", "b", "c"])
        xy, cls, n = pad_points(points, classes, 512)
        batch = {
            "heatmap": torch.from_numpy(heatmap)[None],
            "points_xy": torch.from_numpy(xy)[None],
            "points_class": torch.from_numpy(cls)[None],
            "n_points": torch.tensor([n]),
        }

        outputs = task.postprocess(_as_logits(heatmap), batch)
        metrics = task.compute_metrics({k: v for k, v in outputs.items()})

        assert metrics["f1_a"] == pytest.approx(1.0, abs=1e-6)
        assert metrics["f1_b"] == pytest.approx(1.0, abs=1e-6)
        # Class "c" has no GT and no prediction, so it is excluded from
        # the mean rather than scored as a zero.
        assert metrics["mf1"] == pytest.approx(1.0, abs=1e-6)

    def test_empty_prediction_gives_all_false_negatives(self):
        points = np.array([[10.0, 12.0], [40.0, 20.0]], dtype=np.float32)
        classes = np.array([0, 0], dtype=np.int64)
        heatmap = gaussian_heatmap(points, classes, (64, 64), 3, sigma=3.0)

        task = _make_task()
        xy, cls, n = pad_points(points, classes, 512)
        batch = {
            "heatmap": torch.from_numpy(heatmap)[None],
            "points_xy": torch.from_numpy(xy)[None],
            "points_class": torch.from_numpy(cls)[None],
            "n_points": torch.tensor([n]),
        }
        # All-background prediction.
        flat = torch.full((1, 3, 64, 64), -10.0)

        outputs = task.postprocess(flat, batch)

        assert outputs["tp"].sum().item() == 0.0
        assert outputs["fn"][0, 0].item() == 2.0
        assert outputs["fp"].sum().item() == 0.0


class TestRadiusIsConfigured:
    def test_hit_radius_px_is_um_divided_by_mpp(self):
        task = _make_task(hit_radius_um=10.0, mpp=0.5)
        assert task.hit_radius_px == pytest.approx(20.0)

        task = _make_task(hit_radius_um=4.0, mpp=0.4851)
        assert task.hit_radius_px == pytest.approx(4.0 / 0.4851)

    def test_same_prediction_scores_differently_under_two_radii(self):
        # A prediction 12px from its GT point: inside a 20px radius
        # (10um @ 0.5mpp), outside a 4px one (4um @ 1.0mpp). If the
        # radius were a hardcoded constant, both would score the same.
        gt = np.array([[20.0, 20.0]], dtype=np.float32)
        gt_cls = np.array([0], dtype=np.int64)
        heatmap = gaussian_heatmap(gt, gt_cls, (64, 64), 3, sigma=3.0)

        pred = np.zeros((3, 64, 64), dtype=np.float32)
        pred[0, 32, 20] = 1.0  # 12px below the GT point

        xy, cls, n = pad_points(gt, gt_cls, 512)
        batch = {
            "heatmap": torch.from_numpy(heatmap)[None],
            "points_xy": torch.from_numpy(xy)[None],
            "points_class": torch.from_numpy(cls)[None],
            "n_points": torch.tensor([n]),
        }
        logits = _as_logits(pred)

        generous = _make_task(hit_radius_um=10.0, mpp=0.5)
        strict = _make_task(hit_radius_um=4.0, mpp=1.0)

        assert generous.postprocess(logits, batch)["tp"][0, 0].item() == 1.0
        assert strict.postprocess(logits, batch)["tp"][0, 0].item() == 0.0

    @pytest.mark.parametrize(
        "kwargs, match",
        [
            ({"hit_radius_um": 0.0}, "hit_radius_um must be > 0"),
            ({"mpp": 0.0}, "mpp must be > 0"),
            ({"nms_kernel_size": 2}, "must be odd"),
        ],
    )
    def test_invalid_configuration_is_rejected(self, kwargs, match):
        with pytest.raises(ValueError, match=match):
            _make_task(**kwargs)

    def test_class_names_length_must_match_nb_classes(self):
        with pytest.raises(ValueError, match="class_names has 2 entries"):
            _make_task(class_names=["a", "b"])


class TestBuildHead:
    def test_head_gets_one_channel_per_real_class(self):
        task = _make_task()
        task.setup(stats=None)

        head = task.get_head()

        assert head.nb_classes == 3

    def test_single_class_is_not_collapsed_to_binary(self):
        # SegmentationTask rewrites nb_classes=2 to a single logit channel.
        # Here nb_classes=1 means "one class of object", so it must stay 1.
        task = _make_task(
            head_config={
                "nb_classes": 1,
                "encoder_channels": [8, 16],
                "decoder_channels": [8],
            }
        )
        task.setup(stats=None)

        assert task.get_head().nb_classes == 1


class TestComputeLoss:
    def test_perfect_prediction_gives_near_zero_loss(self):
        points = np.array([[10.0, 12.0]], dtype=np.float32)
        classes = np.array([0], dtype=np.int64)
        heatmap = gaussian_heatmap(points, classes, (64, 64), 3, sigma=3.0)

        task = _make_task()
        batch = {"heatmap": torch.from_numpy(heatmap)[None]}

        loss = task.compute_loss(_as_logits(heatmap), batch)

        assert loss.item() == pytest.approx(0.0, abs=1e-8)

    def test_wrong_prediction_gives_larger_loss_than_right_one(self):
        points = np.array([[10.0, 12.0]], dtype=np.float32)
        classes = np.array([0], dtype=np.int64)
        heatmap = gaussian_heatmap(points, classes, (64, 64), 3, sigma=3.0)

        task = _make_task()
        batch = {"heatmap": torch.from_numpy(heatmap)[None]}

        good = task.compute_loss(_as_logits(heatmap), batch)
        bad = task.compute_loss(torch.zeros(1, 3, 64, 64), batch)

        assert bad.item() > good.item()

    def test_logits_at_a_coarser_resolution_are_interpolated_up(self):
        points = np.array([[10.0, 12.0]], dtype=np.float32)
        classes = np.array([0], dtype=np.int64)
        heatmap = gaussian_heatmap(points, classes, (64, 64), 3, sigma=3.0)

        task = _make_task()
        batch = {"heatmap": torch.from_numpy(heatmap)[None]}
        coarse = torch.zeros(1, 3, 16, 16)  # backbone patch-grid resolution

        loss = task.compute_loss(coarse, batch)

        assert torch.isfinite(loss)


class TestPenaltyReducedFocalLoss:
    """The focal loss avoids MSE's all-background minimum.

    Under MSE a rare channel such as `rumc_pdl1`'s `tumor_pos` (9.2% of
    annotations) can stay below `conf_threshold` everywhere, so `peak_nms`
    emits nothing and precision, recall, F1 and mean distance are all 0.
    """

    @staticmethod
    def _target(sigma=3.0, size=64):
        points = np.array([[10.0, 12.0]], dtype=np.float32)
        classes = np.array([0], dtype=np.int64)
        hm = gaussian_heatmap(points, classes, (size, size), 1, sigma=sigma)
        return torch.from_numpy(hm)[None]

    def test_all_background_is_penalised_far_above_mse(self):
        target = self._target()
        allbg = torch.full_like(target, 1e-3)

        focal = penalty_reduced_focal_loss(allbg, target)
        mse = torch.nn.MSELoss()(allbg, target)

        # MSE scores the degenerate all-background prediction at ~0.03 --
        # so small it exerts almost no pressure to raise peak confidence.
        assert mse.item() < 0.05
        assert focal.item() > 1.0

    def test_sharp_peak_is_the_optimum(self):
        """Only `target == 1` pixels are positives.

        The Gaussian shoulder is a penalty-*reduction* mask, not a
        regression target, so the optimum is a sharp peak on near-zero
        background -- not a faithful reproduction of the Gaussian. That
        distinction is why this loss rewards confident peaks where MSE
        rewards matching a mostly-zero surface.
        """
        target = self._target()
        sharp = torch.full_like(target, 1e-4)
        sharp[target == 1.0] = 1 - 1e-4

        gaussian_copy = target.clamp(1e-4, 1 - 1e-4)
        allbg = torch.full_like(target, 1e-3)

        sharp_loss = penalty_reduced_focal_loss(sharp, target)
        assert sharp_loss < penalty_reduced_focal_loss(gaussian_copy, target)
        assert sharp_loss < penalty_reduced_focal_loss(allbg, target)

    def test_under_confident_peak_costs_more_than_confident_one(self):
        """The failure mode behind `tumor_pos`: a peak that never reaches
        `conf_threshold` must cost more than one that does.
        """
        target = self._target()
        confident = torch.full_like(target, 1e-4)
        confident[target == 1.0] = 1 - 1e-4

        shy = torch.full_like(target, 1e-4)
        shy[target == 1.0] = 0.2  # below the 0.5 conf_threshold

        assert penalty_reduced_focal_loss(
            shy, target
        ) > penalty_reduced_focal_loss(confident, target)

    def test_task_selects_the_loss(self):
        target = self._target()
        batch = {"heatmap": target}
        logits = _as_logits(target.numpy()[0])

        mse_task = _make_task(loss_type="mse")
        focal_task = _make_task(loss_type="focal")

        assert mse_task.compute_loss(logits, batch).item() != pytest.approx(
            focal_task.compute_loss(logits, batch).item()
        )

    def test_rejects_unknown_loss_type(self):
        with pytest.raises(ValueError, match="loss_type"):
            _make_task(loss_type="huber")


class TestValidationCalibration:
    """A single global threshold assumes every class peaks equally high.

    `rumc_pdl1`'s rare `tumor_pos` channel peaks well below the common
    classes', so one configured value can score it 0 although a lower
    threshold finds its cells. Calibration picks one threshold per class.
    """

    class _FakeModel(torch.nn.Module):
        """Emits a fixed heatmap: class 0 confident, class 1 timid."""

        def __init__(self, peaks_hw, size=64, highs=(0.9, 0.25)):
            super().__init__()
            self.register_parameter("_p", torch.nn.Parameter(torch.zeros(1)))
            hm = torch.zeros(1, len(highs), size, size)
            ys, xs = torch.meshgrid(
                torch.arange(float(size)),
                torch.arange(float(size)),
                indexing="ij",
            )
            for c, high in enumerate(highs):
                y, x = peaks_hw[c]
                hm[0, c] = high * torch.exp(
                    -(((xs - x) ** 2 + (ys - y) ** 2) / (2 * 3.0**2))
                )
            # store as logits so sigmoid() recovers the intended heights
            self._hm = torch.log(hm.clamp(1e-6, 1 - 1e-6)) - torch.log1p(
                -hm.clamp(1e-6, 1 - 1e-6)
            )

        def forward(self, batch):
            return self._hm.expand(batch["heatmap"].shape[0], -1, -1, -1)

    @staticmethod
    def _batch(peaks_hw, size=64, n_cls=2):
        pts = np.array(
            [[peaks_hw[c][1], peaks_hw[c][0]] for c in range(n_cls)],
            dtype=np.float32,
        )
        cls = np.arange(n_cls, dtype=np.int64)
        hm = gaussian_heatmap(pts, cls, (size, size), n_cls, sigma=3.0)
        return {
            "heatmap": torch.from_numpy(hm)[None],
            "points_xy": torch.from_numpy(pts)[None],
            "points_class": torch.from_numpy(cls)[None],
            "n_points": torch.tensor([n_cls]),
        }

    def test_picks_a_lower_threshold_for_the_timid_class(self):
        peaks = [(20, 20), (40, 40)]
        task = _make_task(
            head_config={"nb_classes": 2},
            class_names=("confident", "timid"),
            conf_threshold=0.5,
        )
        model = self._FakeModel(peaks)
        chosen = task.calibrate(model, [self._batch(peaks)], device="cpu")

        # The timid channel tops out at 0.25, so 0.5 can never fire on it.
        assert chosen["timid"] < 0.5
        assert chosen["confident"] <= 0.9
        assert task.conf_threshold_per_class is not None

    def test_calibrated_thresholds_are_used_by_postprocess(self):
        peaks = [(20, 20), (40, 40)]
        batch = self._batch(peaks)
        model = self._FakeModel(peaks)

        task = _make_task(
            head_config={"nb_classes": 2},
            class_names=("confident", "timid"),
            conf_threshold=0.5,
        )
        logits = model(batch)

        before = task.compute_metrics(task.postprocess(logits, batch))
        task.calibrate(model, [batch], device="cpu")
        after = task.compute_metrics(task.postprocess(logits, batch))

        # Uncalibrated, the timid class is invisible; calibrated, it is found.
        assert before["f1_timid"] == pytest.approx(0.0)
        assert after["f1_timid"] > before["f1_timid"]


class TestEndonukeWiring:
    """EndoNuke is scored by point detection, not by CellViT/mPQ instance
    segmentation.

    Its ground truth is a click per nucleus with a class label; its
    instance masks are reconstructed from those clicks by the dataset
    authors' own watershed script (which they use to measure DAB
    intensity, not as segmentation ground truth), so mPQ would score
    agreement with a script rather than with ground truth. These tests
    pin the config invariants the point-detection entry depends on.
    """

    @staticmethod
    def _reference_config():
        import yaml

        yaml.SafeLoader.add_constructor(
            "!path", lambda loader, node: str(loader.construct_scalar(node))
        )
        return yaml.safe_load(
            open("leaderboard/configs/datasets/endonuke_1_reference.yaml")
        )

    def test_class_count_agrees_across_dataset_head_and_task(self):
        # A mismatch here silently drops a class from the training target
        # or raises deep inside the head, so it is worth pinning.
        cfg = self._reference_config()

        assert (
            cfg["dataset"]["nb_classes"]
            == cfg["head"]["nb_classes"]
            == len(cfg["task"]["class_names"])
            == 2
        )
        assert cfg["task"]["class_names"] == ["stroma", "epithelium"]

    def test_other_is_an_ignore_class_not_a_scored_one(self):
        """The "other" class is excluded from scoring, and excluded the
        only way the task allows.

        It makes up 0.82% of annotations, and trained as a third class
        it scores 0.0 F1 (zero precision and zero recall) on val and
        test alike.

        `ignore_class_indices` requires an index >= nb_classes, so this
        is only coherent if nb_classes is 2 and "other" (class 2) sits
        outside the trained range. Pinning both together is the point:
        setting nb_classes to 3 while leaving [2] here would raise
        at construction, and dropping the ignore entry while leaving
        nb_classes at 2 would silently charge every "other" nucleus as a
        false positive against stroma or epithelium.
        """
        cfg = self._reference_config()

        assert cfg["task"]["ignore_class_indices"] == [2]
        assert (
            min(cfg["task"]["ignore_class_indices"])
            >= (cfg["dataset"]["nb_classes"])
        )
        assert "other" not in cfg["task"]["class_names"]

    def test_mpp_is_exact_and_sigma_follows_the_hit_radius(self):
        # EndoNuke tiles are a fixed 100x100um field of view normalised to
        # 200x200 px, so mpp is exactly 0.5 -- not a measured average like
        # the RUMC cohorts'. Sigma follows both cohorts' hit_radius_px / 3
        # convention.
        cfg = self._reference_config()

        assert cfg["task"]["mpp"] == 0.5
        assert cfg["task"]["target_size"] == [200, 200]

        # 2.8 um / 0.5 um/px = 5.6 px -- the authors' own measured mean
        # nucleus radius, deliberately stricter than rumc_nuclei's 4.0 um
        # (which would be 8 px here, wider than the average nucleus).
        hit_radius_px = cfg["task"]["hit_radius_um"] / cfg["task"]["mpp"]
        assert cfg["task"]["hit_radius_um"] == 2.8
        assert hit_radius_px == pytest.approx(5.6)
        assert cfg["dataset"]["gaussian_sigma_px"] == pytest.approx(
            hit_radius_px / 3, abs=0.01
        )

    def test_max_points_covers_the_densest_tile(self):
        # Measured max is 329 points on one tile across the 1,780-tile
        # corpus; `pad_points` truncates silently past this width.
        cfg = self._reference_config()

        assert cfg["dataset"]["max_points"] >= 329


class TestIgnoreClassIndices:
    """`pan_tumor_tlymph`'s consensus-only `Diverse` class (index 3) marks
    cells the raters agreed exist but disagreed on the type of. They are
    stored in the parquet but must not be scored: a prediction landing on
    one is correct about detection, so charging it as a false positive
    against a real class would penalise correct behaviour on 8.1% of that
    dataset's test points.
    """

    def test_rejects_ignored_index_inside_scored_range(self):
        with pytest.raises(ValueError, match="must all be >= nb_classes"):
            _make_task(ignore_class_indices=[2])

    @staticmethod
    def _batch_with_ignored_cell(task, ignored_xy, scored_xy):
        """One 64x64 tile: a scored class-0 cell and an ignored class-3 cell."""
        points_xy = np.array([scored_xy, ignored_xy], dtype=np.float32)
        points_class = np.array([0, 3], dtype=np.int64)
        # Only the scored point renders -- `gaussian_heatmap` drops ids
        # outside [0, nb_classes).
        heatmap = gaussian_heatmap(
            points_xy, points_class, shape=(64, 64), sigma=2.0, nb_classes=3
        )
        padded_xy, padded_cls, n_pts = pad_points(points_xy, points_class, 8)
        batch = {
            "heatmap": torch.from_numpy(heatmap)[None],
            "points_xy": torch.from_numpy(padded_xy)[None],
            "points_class": torch.from_numpy(padded_cls)[None],
            "n_points": torch.tensor([n_pts]),
        }
        # Predict BOTH cells on channel 0: the scored one (a true positive)
        # and the ignored one (which must not count either way).
        predicted = gaussian_heatmap(
            points_xy,
            np.array([0, 0], dtype=np.int64),
            shape=(64, 64),
            sigma=2.0,
            nb_classes=3,
        )
        return batch, _as_logits(predicted)

    def test_prediction_on_ignored_cell_is_not_a_false_positive(self):
        scored_xy, ignored_xy = (16.0, 16.0), (44.0, 44.0)

        without = _make_task()
        batch, logits = self._batch_with_ignored_cell(
            without, ignored_xy, scored_xy
        )
        baseline = without.postprocess(logits, batch)

        with_ignore = _make_task(ignore_class_indices=[3])
        batch, logits = self._batch_with_ignored_cell(
            with_ignore, ignored_xy, scored_xy
        )
        ignored = with_ignore.postprocess(logits, batch)

        # Both find the real cell; only the un-ignored task is charged for
        # the prediction on the diverse cell.
        assert baseline["tp"][0, 0] == 1
        assert ignored["tp"][0, 0] == 1
        assert baseline["fp"][0, 0] == 1, "expected the uncorrected FP"
        assert ignored["fp"][0, 0] == 0, (
            "prediction on an ignored-class cell must not count as a "
            "false positive"
        )
        assert ignored["fn"][0, 0] == 0

    def test_far_predictions_still_count_as_false_positives(self):
        """The ignore must be local -- it is a radius around the cell, not
        a blanket amnesty for the whole tile.
        """
        task = _make_task(ignore_class_indices=[3])
        batch, logits = self._batch_with_ignored_cell(
            task, ignored_xy=(44.0, 44.0), scored_xy=(16.0, 16.0)
        )
        # Move the ignored GT far from the prediction it was excusing.
        batch["points_xy"][0, 1] = torch.tensor([4.0, 60.0])
        result = task.postprocess(logits, batch)
        assert result["fp"][0, 0] == 1

    def test_a_scored_cell_beside_an_ignored_one_is_still_matched(self):
        """Predictions are matched to scored cells first; only an unmatched
        one near an ignored cell is dropped. Dropping predictions near an
        ignored cell before matching would discard the prediction a scored
        cell 6 px away deserves and count that cell as a miss.
        """
        task = _make_task(ignore_class_indices=[3])
        batch, logits = self._batch_with_ignored_cell(
            task, ignored_xy=(26.0, 20.0), scored_xy=(20.0, 20.0)
        )

        result = task.postprocess(logits, batch)

        assert result["tp"][0, 0] == 1
        assert result["fn"][0, 0] == 0
        assert result["fp"][0, 0] == 0

    def test_the_loss_does_not_train_an_ignored_cell_as_background(self):
        """An ignored cell renders no target, so a plain loss would teach
        the model that nothing is there; pixels within the hit radius of an
        ignored point are left out of the loss instead.
        """
        scored_xy, ignored_xy = (16.0, 16.0), (44.0, 44.0)
        with_ignore = _make_task(ignore_class_indices=[3])
        without = _make_task()
        batch, logits = self._batch_with_ignored_cell(
            with_ignore, ignored_xy, scored_xy
        )

        # The logits fire on both cells; the target has only the scored one.
        assert without.compute_loss(logits, batch) > 1e-4
        assert with_ignore.compute_loss(logits, batch) < 1e-9

    def test_without_ignored_points_the_loss_is_the_plain_mse(self):
        task = _make_task(ignore_class_indices=[3])
        batch, logits = self._batch_with_ignored_cell(
            task, ignored_xy=(44.0, 44.0), scored_xy=(16.0, 16.0)
        )
        batch["n_points"] = torch.tensor([1])  # only the scored cell
        probs = torch.sigmoid(logits)

        assert task.compute_loss(logits, batch) == torch.nn.functional.mse_loss(
            probs, batch["heatmap"].float()
        )


class _TableModel(torch.nn.Module):
    """Returns a fixed per-tile heatmap, indexed by `batch["tile"]`."""

    def __init__(self, probs: torch.Tensor):
        super().__init__()
        clipped = probs.clamp(1e-6, 1 - 1e-6)
        self._logits = torch.log(clipped) - torch.log1p(-clipped)

    def forward(self, batch):
        return self._logits[batch["tile"]]


def _random_calibration_set(seed: int, n_tiles=6, n_cls=2, size=48):
    """Heatmaps with 12 peaks of random height per class, some with exact
    ties on half-pixel centres, and ground truth near about half of them.
    """
    rng = np.random.default_rng(seed)
    ys, xs = np.meshgrid(np.arange(size), np.arange(size), indexing="ij")
    probs = np.zeros((n_tiles, n_cls, size, size), dtype=np.float32)
    batches = []
    for t in range(n_tiles):
        gt_xy, gt_cls = [], []
        for c in range(n_cls):
            for _ in range(12):
                cy, cx = rng.uniform(4, size - 4, 2)
                if rng.random() < 0.2:
                    cx = np.floor(cx) + 0.5  # two pixels tie exactly
                high = rng.uniform(0.06, 0.95)
                probs[t, c] = np.maximum(
                    probs[t, c],
                    high * np.exp(-((xs - cx) ** 2 + (ys - cy) ** 2) / 8.0),
                )
                if rng.random() < 0.5:
                    gt_xy.append((cx + rng.normal(0, 1), cy + rng.normal(0, 1)))
                    gt_cls.append(c)
        pts = pad_points(np.asarray(gt_xy, np.float32), np.asarray(gt_cls), 64)
        batches.append({
            "tile": torch.tensor([t]),
            "heatmap": torch.zeros(1, n_cls, size, size),
            "points_xy": torch.from_numpy(pts[0])[None],
            "points_class": torch.from_numpy(pts[1])[None],
            "n_points": torch.tensor([len(gt_cls)]),
        })
    return torch.from_numpy(probs), batches


def _reference_thresholds(task, probs, batches):
    """A reference calibration that decodes once per grid threshold."""
    from sepia.tasks.instance_segmentation import greedy_match_centroids

    grid = task.calibration_grid
    counts = np.zeros((len(grid), task.nb_classes, 3))
    for batch in batches:
        t = int(batch["tile"][0])
        n = int(batch["n_points"][0])
        xy = batch["points_xy"][0, :n].numpy()
        cls = batch["points_class"][0, :n].numpy()
        for c in range(task.nb_classes):
            gt = xy[cls == c][:, ::-1].astype(np.float64)
            for ti, thr in enumerate(grid):
                mask = peak_nms(
                    probs[t, c][None, None], task.nms_kernel_size, thr
                )
                ys, xs = torch.nonzero(mask[0, 0], as_tuple=True)
                pred = torch.stack([ys, xs], 1).double().numpy()
                tp, fp, fn, _ = greedy_match_centroids(
                    pred, gt, task.hit_radius_px
                )
                counts[ti, c] += (tp, fp, fn)
    tp, fp, fn = counts[..., 0], counts[..., 1], counts[..., 2]
    denom = 2 * tp + fp + fn
    f1 = np.divide(2 * tp, denom, out=np.zeros_like(tp), where=denom > 0)
    return [task._select_threshold(f1[:, c]) for c in range(task.nb_classes)]


class TestCalibrationDecodesEachMapOnce:
    """`calibrate` runs every epoch, and peak NMS once per grid threshold
    (18) for every (tile, class) would cost ~6.1M decode + match calls per
    rumc_pdl1 pair. After max-pool NMS every candidate in a peak's
    window has that peak's value, so thresholding never changes a tie-break
    and one decode at the lowest threshold, filtered by value, is exact.
    """

    @pytest.mark.parametrize("seed", [0, 1, 2])
    def test_chooses_what_the_per_threshold_decode_chose(self, seed):
        probs, batches = _random_calibration_set(seed)
        task = _make_task(head_config={"nb_classes": 2}, class_names=("a", "b"))

        chosen = task.calibrate(_TableModel(probs), batches, device="cpu")

        assert list(chosen.values()) == _reference_thresholds(
            task, probs, batches
        )
