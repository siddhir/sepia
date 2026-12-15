import numpy as np
import pytest
import torch

from sepia.tasks.instance_segmentation import (
    InstanceSegmentationTask,
    _derive_predicted_instances,
    _gt_instance_classes,
    _match_by_iou,
    _relabel_by_class,
    compute_panoptic_quality_metrics,
    compute_point_detection_metrics,
    greedy_match_centroids,
    ignore_label_map,
    ignored_nuclei,
    score_one_class,
    upsample_label_map_nearest,
)

HEAD_CFG = {"nb_classes": 4, "encoder_channels": [8], "decoder_channels": [8]}


def _make_task():
    return InstanceSegmentationTask(
        head_config=HEAD_CFG, target_size=(8, 8), device="cpu"
    )


class TestDerivePredictedInstances:
    def test_single_core_blob_becomes_one_instance(self):
        # 0=bg, 1=boundary, 2=core-negative, 3=core-positive
        pred_class_map = np.zeros((6, 6), dtype=np.int64)
        pred_class_map[1:4, 1:4] = 1  # boundary ring
        pred_class_map[2, 2] = 2  # core-negative seed

        instance_map, classes = _derive_predicted_instances(pred_class_map)

        instance_id = instance_map[2, 2]
        assert instance_id != 0
        assert classes[instance_id] == 0  # normalized: 0=negative
        # Watershed fills the whole boundary-bounded foreground region.
        assert (instance_map[1:4, 1:4] == instance_id).all()

    def test_two_separate_blobs_become_two_instances(self):
        pred_class_map = np.zeros((5, 10), dtype=np.int64)
        pred_class_map[1:4, 1:4] = 1
        pred_class_map[2, 2] = 2  # negative
        pred_class_map[1:4, 6:9] = 1
        pred_class_map[2, 7] = 3  # positive

        instance_map, classes = _derive_predicted_instances(pred_class_map)

        id_a, id_b = instance_map[2, 2], instance_map[2, 7]
        assert id_a != id_b
        assert classes[id_a] == 0
        assert classes[id_b] == 1

    def test_no_foreground_produces_no_instances(self):
        pred_class_map = np.zeros((4, 4), dtype=np.int64)
        instance_map, classes = _derive_predicted_instances(pred_class_map)
        assert (instance_map == 0).all()
        assert classes == {}


class TestGtInstanceClasses:
    def test_majority_class_per_instance(self):
        instance_map = np.zeros((4, 4), dtype=np.int32)
        instance_map[0:2, 0:2] = 1
        instance_map[2:4, 2:4] = 2
        class_map = np.zeros((4, 4), dtype=np.uint8)
        class_map[0:2, 0:2] = 1  # negative
        class_map[2:4, 2:4] = 2  # positive

        classes = _gt_instance_classes(instance_map, class_map)

        assert classes[1] == 0
        assert classes[2] == 1

    def test_background_id_zero_excluded(self):
        instance_map = np.zeros((3, 3), dtype=np.int32)
        class_map = np.zeros((3, 3), dtype=np.uint8)
        classes = _gt_instance_classes(instance_map, class_map)
        assert classes == {}

    def test_three_class_alphabet_maps_value_to_value_minus_one(self):
        # A 3-class cohort: class_map {1=stroma, 2=epithelium, 3=other} -> the
        # 0-based column indices {0, 1, 2}. Getting this offset wrong is
        # what would silently mislabel every instance of such a cohort.
        instance_map = np.zeros((2, 6), dtype=np.int32)
        instance_map[:, 0:2] = 1
        instance_map[:, 2:4] = 2
        instance_map[:, 4:6] = 3
        class_map = np.zeros((2, 6), dtype=np.uint8)
        class_map[:, 0:2] = 1  # stroma
        class_map[:, 2:4] = 2  # epithelium
        class_map[:, 4:6] = 3  # other

        classes = _gt_instance_classes(instance_map, class_map, nb_classes=3)

        assert classes == {1: 0, 2: 1, 3: 2}

    def test_third_class_is_invisible_when_only_two_are_requested(self):
        # With the default nb_classes=2, a pure "other" (value 3) instance
        # votes for nothing and is dropped, rather than being counted as
        # negative.
        instance_map = np.ones((2, 2), dtype=np.int32)
        class_map = np.full((2, 2), 3, dtype=np.uint8)

        assert _gt_instance_classes(instance_map, class_map) == {}
        assert _gt_instance_classes(instance_map, class_map, nb_classes=3) == {
            1: 2
        }

    def test_majority_vote_ties_break_toward_the_lower_class(self):
        instance_map = np.ones((1, 4), dtype=np.int32)
        class_map = np.array([[1, 1, 2, 2]], dtype=np.uint8)
        # 2 vs 2: a tie stays negative, as the binary rule
        # `positive / total > 0.5` decides it.
        assert _gt_instance_classes(instance_map, class_map) == {1: 0}


class TestRelabelByClass:
    def test_selects_only_matching_class(self):
        instance_map = np.zeros((4, 4), dtype=np.int32)
        instance_map[0:2, 0:2] = 1
        instance_map[2:4, 2:4] = 2
        classes = {1: 0, 2: 1}

        label_map, n = _relabel_by_class(
            instance_map, classes, normalized_class=0
        )

        assert n == 1
        assert (label_map[0:2, 0:2] == 1).all()
        assert (label_map[2:4, 2:4] == 0).all()

    def test_no_matching_instances_returns_empty(self):
        instance_map = np.zeros((4, 4), dtype=np.int32)
        instance_map[0:2, 0:2] = 1
        classes = {1: 1}

        label_map, n = _relabel_by_class(
            instance_map, classes, normalized_class=0
        )

        assert n == 0
        assert (label_map == 0).all()

    def test_compacts_ids_starting_at_one(self):
        instance_map = np.zeros((4, 4), dtype=np.int32)
        instance_map[0, 0] = 5
        instance_map[3, 3] = 9
        classes = {5: 0, 9: 0}

        label_map, n = _relabel_by_class(
            instance_map, classes, normalized_class=0
        )

        assert n == 2
        assert {label_map[0, 0], label_map[3, 3]} == {1, 2}


class TestMatchByIou:
    def test_perfect_match_gives_tp_and_iou_one(self):
        instance_map = np.zeros((4, 4), dtype=np.int32)
        instance_map[0:2, 0:2] = 1
        classes = {1: 0}

        label_map, n = _relabel_by_class(
            instance_map, classes, normalized_class=0
        )
        tp, fp, fn, sum_iou = _match_by_iou(label_map, n, label_map, n)

        assert (tp, fp, fn) == (1, 0, 0)
        assert sum_iou == pytest.approx(1.0)

    def test_no_overlap_gives_one_fp_and_one_fn(self):
        pred_instance_map = np.zeros((4, 4), dtype=np.int32)
        pred_instance_map[0:2, 0:2] = 1
        gt_instance_map = np.zeros((4, 4), dtype=np.int32)
        gt_instance_map[2:4, 2:4] = 1

        pred_map, n_pred = _relabel_by_class(
            pred_instance_map, {1: 0}, normalized_class=0
        )
        gt_map, n_gt = _relabel_by_class(
            gt_instance_map, {1: 0}, normalized_class=0
        )
        tp, fp, fn, sum_iou = _match_by_iou(pred_map, n_pred, gt_map, n_gt)

        assert (tp, fp, fn) == (0, 1, 1)
        assert sum_iou == pytest.approx(0.0)

    def test_empty_pred_and_gt_gives_all_zeros(self):
        empty = np.zeros((4, 4), dtype=np.int32)
        tp, fp, fn, sum_iou = _match_by_iou(empty, 0, empty, 0)
        assert (tp, fp, fn, sum_iou) == (0, 0, 0, 0.0)

    def test_many_instances_matches_quickly(self):
        # An undertrained or noisy model can produce thousands of spurious
        # single-pixel-scale "instances" via connected-component labeling
        # (4,376 against a 113-instance ground-truth tile on real data). A
        # Python double loop over instance pairs takes tens of seconds on
        # that; this test uses the same order of magnitude and must stay
        # fast.
        size = 256
        n_pred, n_gt = 4376, 113
        pred_map = np.zeros((size, size), dtype=np.int32)
        gt_map = np.zeros((size, size), dtype=np.int32)
        rng = np.random.default_rng(0)
        pred_coords = rng.choice(size * size, size=n_pred, replace=False)
        gt_coords = rng.choice(size * size, size=n_gt, replace=False)
        pred_map.ravel()[pred_coords] = np.arange(1, n_pred + 1)
        gt_map.ravel()[gt_coords] = np.arange(1, n_gt + 1)

        import time

        t0 = time.time()
        tp, fp, fn, sum_iou = _match_by_iou(pred_map, n_pred, gt_map, n_gt)
        elapsed = time.time() - t0

        assert elapsed < 1.0, (
            f"_match_by_iou took {elapsed:.2f}s for {n_pred}x{n_gt} instances"
        )
        # Pred/gt coordinates are independent random draws, so a handful of
        # exact-pixel coincidences (IoU=1.0 matches) are expected by chance
        # (~4376*113/65536 =~ 7.5) -- just check the counts stay consistent.
        assert tp + fp == n_pred
        assert tp + fn == n_gt

    def test_iou_of_exactly_one_half_does_not_match(self):
        # HoVer-Net's get_fast_pq zeroes `pairwise_iou <= match_iou`, so a
        # pair needs IoU strictly above 0.5. A 2-pixel
        # prediction over a 1-pixel nucleus is IoU 0.5 exactly.
        pred_map = np.zeros((4, 4), dtype=np.int64)
        pred_map[1, 1:3] = 1
        gt_map = np.zeros((4, 4), dtype=np.int64)
        gt_map[1, 1] = 1

        assert _match_by_iou(pred_map, 1, gt_map, 1) == (0, 1, 1, 0.0)


class TestIgnoredNuclei:
    """Out-of-range ground-truth classes are an ignore region: no TP, no
    FP, whatever the prediction does there.
    """

    @staticmethod
    def _toy():
        instance_map = np.zeros((12, 12), dtype=np.int64)
        class_map = np.zeros((12, 12), dtype=np.uint8)
        instance_map[1:4, 1:4] = 1  # an ordinary negative nucleus
        class_map[1:4, 1:4] = 1
        instance_map[6:9, 6:9] = 2  # drawn only with 126: ignored
        class_map[6:9, 6:9] = 126
        instance_map[1:4, 7:10] = 3  # mostly positive, one stray 126 pixel
        class_map[1:4, 7:10] = 2
        class_map[1, 7] = 126
        return instance_map, class_map

    def test_only_a_nucleus_without_any_valid_class_is_ignored(self):
        instance_map, class_map = self._toy()
        ids, invalid = ignored_nuclei(instance_map, class_map, nb_classes=2)
        assert ids.tolist() == [2]
        assert invalid.sum() == 9 + 1
        # Nucleus 3 keeps its class; nucleus 2 is dropped from the GT.
        assert _gt_instance_classes(instance_map, class_map) == {1: 0, 3: 1}

    def test_no_out_of_range_value_means_nothing_ignored(self):
        instance_map, class_map = self._toy()
        class_map[class_map == 126] = 1
        ids, invalid = ignored_nuclei(instance_map, class_map)
        assert ids.size == 0 and not invalid.any()
        assert ignore_label_map(instance_map, ids) is None

    def test_mask_prediction_on_an_ignored_nucleus_is_not_a_false_positive(
        self,
    ):
        instance_map, class_map = self._toy()
        ignore = ignore_label_map(
            instance_map, ignored_nuclei(instance_map, class_map)[0]
        )
        gt_classes = _gt_instance_classes(instance_map, class_map)
        gt_neg, n_gt = _relabel_by_class(instance_map, gt_classes, 0)
        # Three negative predictions: on nucleus 1, on the ignored nucleus
        # 2 (a little larger than it, so not an exact copy), on background.
        pred = np.zeros_like(instance_map)
        pred[1:4, 1:4] = 1
        pred[6:10, 6:9] = 2
        pred[10:12, 0:3] = 3

        counted = score_one_class(
            pred,
            3,
            gt_neg,
            n_gt,
            ignore_map=ignore,
        )
        plain = _match_by_iou(pred, 3, gt_neg, n_gt)

        assert plain[:3] == (1, 2, 0)  # unignored, the ignored hit is an FP
        assert counted == (1, 1, 0, plain[3])

    @pytest.mark.parametrize(
        "v_cols, i_cols",
        [
            # Without voiding I's pixels:
            (5, 5),  # an FP and an FN: IoU 0.5 is not above 0.5
            (4, 5),  # an FN: IoU 0.44, prediction dropped as ignored
            (6, 4),  # a TP at IoU 0.6
        ],
    )
    def test_ignored_pixels_leave_a_prediction_before_iou(self, v_cols, i_cols):
        """One prediction exactly covering a valid nucleus V
        and the ignored nucleus I beside it is V once I's pixels, void in
        panoptic quality's convention, are taken out -- a TP at IoU 1.
        """
        instance_map = np.zeros((12, 16), dtype=np.int64)
        class_map = np.zeros_like(instance_map)
        instance_map[2:10, 2 : 2 + v_cols] = 1
        class_map[2:10, 2 : 2 + v_cols] = 1
        i_slice = slice(2 + v_cols, 2 + v_cols + i_cols)
        instance_map[2:10, i_slice] = 2
        class_map[2:10, i_slice] = 126
        gt_classes = _gt_instance_classes(instance_map, class_map)
        gt_neg, n_gt = _relabel_by_class(instance_map, gt_classes, 0)
        ignore = ignore_label_map(
            instance_map, ignored_nuclei(instance_map, class_map)[0]
        )
        pred = (instance_map > 0).astype(np.int64)

        counted = score_one_class(
            pred,
            1,
            gt_neg,
            n_gt,
            ignore_map=ignore,
        )

        assert counted == (1, 0, 0, pytest.approx(1.0))

    def test_unmatched_prediction_drop_uses_its_original_area(self):
        """Void removal decides the match only. Whether an
        unmatched prediction is dropped is still judged on all its pixels.
        """
        instance_map = np.zeros((12, 20), dtype=np.int64)
        class_map = np.zeros_like(instance_map)
        instance_map[2:10, 2:6] = 1  # valid nucleus V, 32 px
        class_map[2:10, 2:6] = 1
        instance_map[2:10, 12:15] = 2  # ignored nucleus I, 24 px
        class_map[2:10, 12:15] = 126
        gt_classes = _gt_instance_classes(instance_map, class_map)
        gt_neg, n_gt = _relabel_by_class(instance_map, gt_classes, 0)
        ignore = ignore_label_map(
            instance_map, ignored_nuclei(instance_map, class_map)[0]
        )

        def score(pred):
            return score_one_class(
                pred,
                1,
                gt_neg,
                n_gt,
                ignore_map=ignore,
            )

        # 24 px on I and 20 px of background: more than half ignored, and
        # nothing valid is left to match -- neither TP nor FP.
        pred = np.zeros_like(instance_map)
        pred[2:10, 12:15] = 1
        pred[2:7, 15:19] = 1
        assert score(pred)[:3] == (0, 0, 1)
        # 24 px on I and 28 px of background: half or less ignored -- an FP,
        # although with I removed it is all background.
        pred[7:9, 15:19] = 1
        assert score(pred)[:3] == (0, 1, 1)

    def test_without_ignore_it_is_the_plain_matcher(self):
        rng = np.random.default_rng(1)
        pred = rng.integers(0, 6, size=(16, 16))
        gt = rng.integers(0, 4, size=(16, 16))
        assert score_one_class(pred, 5, gt, 3) == _match_by_iou(pred, 5, gt, 3)

    def test_instance_segmentation_task_ignores_them_too(self):
        instance_map, class_map = self._toy()
        # Predict every nucleus as negative core (class 2 of the 4-class
        # head): nucleus 1 is a TP, the ignored nucleus 2 must not be an FP.
        pred = np.zeros((12, 12), dtype=np.int64)
        pred[1:4, 1:4] = 2
        pred[6:9, 6:9] = 2
        logits = torch.from_numpy(
            np.eye(4, dtype=np.float32)[pred].transpose(2, 0, 1)[None] * 10
        )
        batch = {
            "instance_map": torch.from_numpy(instance_map)[None],
            "class_map": torch.from_numpy(class_map)[None],
        }
        out = _make_task().postprocess(logits, batch)
        assert out["tp"][0].tolist() == [1.0, 0.0]
        assert out["fp"][0].tolist() == [0.0, 0.0]
        assert out["fn"][0].tolist() == [0.0, 1.0]  # nucleus 3, positive


class TestFrameMapping:
    def test_nearest_upsample_keeps_labels_and_scales_area(self):
        label_map = np.zeros((4, 4), dtype=np.int64)
        label_map[1:3, 1:3] = 7
        up = upsample_label_map_nearest(label_map, (8, 8))
        assert set(np.unique(up).tolist()) == {0, 7}
        assert (up == 7).sum() == 16
        assert (up[2:6, 2:6] == 7).all()


class TestGreedyMatchCentroids:
    """The closest-first one-to-one matcher PointDetectionTask scores with."""

    def test_close_points_match(self):
        tp, fp, fn, sum_distance = greedy_match_centroids(
            np.array([[2.0, 2.0]]), np.array([[2.0, 5.0]]), 5.0
        )

        assert (tp, fp, fn) == (1, 0, 0)
        assert sum_distance == pytest.approx(3.0)

    def test_far_points_do_not_match(self):
        tp, fp, fn, sum_distance = greedy_match_centroids(
            np.array([[0.0, 0.0]]), np.array([[9.0, 9.0]]), 5.0
        )

        assert (tp, fp, fn) == (0, 1, 1)
        assert sum_distance == pytest.approx(0.0)

    def test_greedy_matching_prefers_closest_pair(self):
        # pred A is close to gt 1 (dist 1) and far from gt 2 (dist 7).
        # pred B is close to gt 2 (dist 1). A 1-to-1 greedy match by
        # ascending distance must pick (A, gt1) and (B, gt2), not leave
        # either unmatched.
        pred = np.array([[0.0, 0.0], [0.0, 9.0]])
        gt = np.array([[0.0, 1.0], [0.0, 8.0]])

        tp, fp, fn, sum_distance = greedy_match_centroids(pred, gt, 5.0)

        assert (tp, fp, fn) == (2, 0, 0)
        assert sum_distance == pytest.approx(2.0)

    def test_empty_pred_and_gt_gives_all_zeros(self):
        empty = np.zeros((0, 2))
        assert greedy_match_centroids(empty, empty, 5.0) == (0, 0, 0, 0.0)

    def test_many_instances_completes_quickly(self):
        # Same order-of-magnitude guard as
        # TestMatchByIou.test_many_instances_matches_quickly: an
        # undertrained model can produce thousands of spurious peaks.
        size = 256
        n_pred, n_gt = 4376, 113
        rng = np.random.default_rng(0)
        pred_coords = rng.choice(size * size, size=n_pred, replace=False)
        gt_coords = rng.choice(size * size, size=n_gt, replace=False)
        pred = np.stack(np.divmod(pred_coords, size), axis=1).astype(float)
        gt = np.stack(np.divmod(gt_coords, size), axis=1).astype(float)

        import time

        t0 = time.time()
        tp, fp, fn, _ = greedy_match_centroids(pred, gt, 5.0)
        elapsed = time.time() - t0

        assert elapsed < 1.0, (
            f"greedy_match_centroids took {elapsed:.2f}s for "
            f"{n_pred}x{n_gt} points"
        )
        assert tp + fp == n_pred
        assert tp + fn == n_gt


class TestComputePanopticQualityMetrics:
    """
    `compute_panoptic_quality_metrics` reports N classes named by
    `class_names`, negative/positive by default. lynsec and deepliif are
    published and benchmarked on the 2-class default, so that path is
    pinned here bit-for-bit -- exact `==`, not `approx` -- against golden
    values.
    """

    # tp/fp/fn/sum_iou -> the exact dict the 2-class default returns.
    BINARY_GOLDEN = [
        (
            ([[3.0, 2.0]], [[1.0, 0.0]], [[0.0, 1.0]], [[2.5, 1.8]]),
            {
                "pq_negative": 0.714285712244898,
                "pq_positive": 0.7199999971200001,
                "mpq": 0.717142854682449,
                "dq_negative": 0.8571428546938775,
                "dq_positive": 0.7999999968,
                "sq_negative": 0.8333333333333334,
                "sq_positive": 0.9,
            },
        ),
        (
            # Multiple accumulated batches, summed over dim 0.
            (
                [[3.0, 2.0], [1.0, 4.0]],
                [[1.0, 0.0], [2.0, 1.0]],
                [[0.0, 1.0], [1.0, 0.0]],
                [[2.5, 1.8], [0.7, 3.3]],
            ),
            {
                "pq_negative": 0.5333333324444445,
                "pq_positive": 0.7285714275306122,
                "mpq": 0.6309523799875283,
                "dq_negative": 0.6666666655555555,
                "dq_positive": 0.8571428559183674,
                "sq_negative": 0.8,
                "sq_positive": 0.85,
            },
        ),
        (
            # Nothing detected anywhere: no class has support, mpq is 0.
            ([[0.0, 0.0]], [[0.0, 0.0]], [[0.0, 0.0]], [[0.0, 0.0]]),
            {
                "pq_negative": 0.0,
                "pq_positive": 0.0,
                "mpq": 0.0,
                "dq_negative": 0.0,
                "dq_positive": 0.0,
                "sq_negative": 0.0,
                "sq_positive": 0.0,
            },
        ),
    ]

    @staticmethod
    def _outputs(tp, fp, fn, sum_iou):
        return {
            "tp": torch.tensor(tp, dtype=torch.float64),
            "fp": torch.tensor(fp, dtype=torch.float64),
            "fn": torch.tensor(fn, dtype=torch.float64),
            "sum_iou": torch.tensor(sum_iou, dtype=torch.float64),
        }

    @pytest.mark.parametrize("counts,expected", BINARY_GOLDEN)
    def test_binary_default_output_is_unchanged(self, counts, expected):
        metrics = compute_panoptic_quality_metrics(self._outputs(*counts))
        # Exact equality, not approx: these are the published datasets'
        # numbers and must not drift by a single ULP.
        assert metrics == expected
        # Key order is part of the contract -- serialized metric dicts in
        # data/out/results/ and docs/leaderboard/data/results.json keep it.
        assert list(metrics) == list(expected)

    def test_three_classes_are_all_reported_by_name(self):
        # A 3-class alphabet: class_map 1/2/3 -> columns 0/1/2.
        outputs = self._outputs(
            [[5.0, 3.0, 2.0]],
            [[1.0, 2.0, 0.0]],
            [[0.0, 1.0, 1.0]],
            [[4.0, 2.4, 1.6]],
        )
        metrics = compute_panoptic_quality_metrics(
            outputs, class_names=("stroma", "epithelium", "other")
        )

        assert set(metrics) == {
            "pq_stroma",
            "pq_epithelium",
            "pq_other",
            "mpq",
            "dq_stroma",
            "dq_epithelium",
            "dq_other",
            "sq_stroma",
            "sq_epithelium",
            "sq_other",
        }
        # The third class is genuinely computed, not dropped: it had 2 TP
        # with a summed IoU of 1.6, and one FN.
        assert metrics["sq_other"] == pytest.approx(0.8)
        assert metrics["dq_other"] == pytest.approx(2 / (2 + 0.5))
        assert metrics["pq_other"] == pytest.approx(0.8 * 2 / 2.5)
        assert metrics["mpq"] == pytest.approx(
            (
                metrics["pq_stroma"]
                + metrics["pq_epithelium"]
                + metrics["pq_other"]
            )
            / 3
        )

    def test_class_columns_map_to_class_names_in_order(self):
        # Only the middle column has any support at all, so only the
        # middle name may carry a non-zero PQ.
        outputs = self._outputs(
            [[0.0, 4.0, 0.0]],
            [[0.0, 0.0, 0.0]],
            [[0.0, 0.0, 0.0]],
            [[0.0, 4.0, 0.0]],
        )
        metrics = compute_panoptic_quality_metrics(
            outputs, class_names=("stroma", "epithelium", "other")
        )
        assert metrics["pq_stroma"] == 0.0
        assert metrics["pq_epithelium"] == pytest.approx(1.0)
        assert metrics["pq_other"] == 0.0

    def test_class_without_support_is_excluded_from_mpq(self):
        # "other" has no ground-truth and no predicted instance: there was
        # nothing to detect, so it is left out of the mean rather than
        # dragging it down as a 0 (same rule as mf1).
        outputs = self._outputs(
            [[5.0, 3.0, 0.0]],
            [[1.0, 2.0, 0.0]],
            [[0.0, 1.0, 0.0]],
            [[4.0, 2.4, 0.0]],
        )
        metrics = compute_panoptic_quality_metrics(
            outputs, class_names=("stroma", "epithelium", "other")
        )

        assert metrics["pq_other"] == 0.0
        assert metrics["mpq"] == pytest.approx(
            (metrics["pq_stroma"] + metrics["pq_epithelium"]) / 2
        )
        # ... and is strictly better than counting the absent class as 0.
        assert (
            metrics["mpq"]
            > (metrics["pq_stroma"] + metrics["pq_epithelium"] + 0.0) / 3
        )

    def test_class_names_length_must_match_the_count_columns(self):
        outputs = self._outputs(
            [[5.0, 3.0, 2.0]],
            [[1.0, 2.0, 0.0]],
            [[0.0, 1.0, 1.0]],
            [[4.0, 2.4, 1.6]],
        )
        # The default two names would silently report only the first two
        # of three classes, so the mismatch is refused.
        with pytest.raises(ValueError, match="3 class columns"):
            compute_panoptic_quality_metrics(outputs)


class TestComputePointDetectionMetrics:
    def test_perfect_detection_gives_f1_one(self):
        outputs = {
            "tp": torch.tensor([[3.0, 2.0]], dtype=torch.float64),
            "fp": torch.tensor([[0.0, 0.0]], dtype=torch.float64),
            "fn": torch.tensor([[0.0, 0.0]], dtype=torch.float64),
            "sum_distance": torch.tensor([[6.0, 4.0]], dtype=torch.float64),
        }
        metrics = compute_point_detection_metrics(outputs)

        assert metrics["precision_negative"] == pytest.approx(1.0)
        assert metrics["recall_negative"] == pytest.approx(1.0)
        assert metrics["f1_negative"] == pytest.approx(1.0)
        assert metrics["precision_positive"] == pytest.approx(1.0)
        assert metrics["recall_positive"] == pytest.approx(1.0)
        assert metrics["f1_positive"] == pytest.approx(1.0)
        assert metrics["mf1"] == pytest.approx(1.0)
        assert metrics["mean_distance_negative"] == pytest.approx(2.0)
        assert metrics["mean_distance_positive"] == pytest.approx(2.0)

    def test_missed_class_gives_zero_recall_and_excludes_absent_class_from_mean(
        self,
    ):
        # Negative class: no GT and no predictions at all -- excluded from
        # mf1 (nothing to detect), mirroring mpq's "has_support" rule.
        outputs = {
            "tp": torch.tensor([[0.0, 1.0]], dtype=torch.float64),
            "fp": torch.tensor([[0.0, 1.0]], dtype=torch.float64),
            "fn": torch.tensor([[0.0, 0.0]], dtype=torch.float64),
            "sum_distance": torch.tensor([[0.0, 3.0]], dtype=torch.float64),
        }
        metrics = compute_point_detection_metrics(outputs)

        assert metrics["f1_positive"] == pytest.approx(2 / 3)  # P=0.5, R=1.0
        assert metrics["mf1"] == pytest.approx(2 / 3)  # negative excluded

    def test_no_support_at_all_gives_zero_mf1(self):
        zeros = torch.zeros(1, 2, dtype=torch.float64)
        outputs = {"tp": zeros, "fp": zeros, "fn": zeros, "sum_distance": zeros}
        metrics = compute_point_detection_metrics(outputs)
        assert metrics["mf1"] == pytest.approx(0.0)


def _one_hot_logits(
    pred_class_map: np.ndarray, nb_classes: int = 4
) -> torch.Tensor:
    """Build logits that argmax exactly to `pred_class_map` (B=1)."""
    h, w = pred_class_map.shape
    logits = torch.full((1, nb_classes, h, w), -10.0)
    for c in range(nb_classes):
        logits[0, c][torch.from_numpy(pred_class_map == c)] = 10.0
    return logits


class TestInstanceSegmentationTaskEndToEnd:
    def test_perfect_prediction_gives_pq_one(self):
        task = _make_task()

        gt_instance_map = np.zeros((6, 6), dtype=np.int64)
        gt_instance_map[1:4, 1:4] = 1
        gt_class_map = np.zeros((6, 6), dtype=np.uint8)
        gt_class_map[1:4, 1:4] = 2  # positive

        pred_class_map = np.zeros((6, 6), dtype=np.int64)
        pred_class_map[1:4, 1:4] = 1  # boundary
        pred_class_map[2, 2] = (
            3  # core-positive seed -> watershed fills the ring
        )

        logits = _one_hot_logits(pred_class_map)
        batch = {
            "instance_map": torch.from_numpy(gt_instance_map).unsqueeze(0),
            "class_map": torch.from_numpy(gt_class_map).unsqueeze(0),
        }

        with torch.no_grad():
            out = task.postprocess(logits, batch)
        metrics = task.compute_metrics(dict(out.items()))

        assert metrics["mpq"] == pytest.approx(1.0)
        assert metrics["pq_positive"] == pytest.approx(1.0)
        assert metrics["dq_negative"] == pytest.approx(
            0.0
        )  # no negative instances at all

    def test_missed_instance_gives_zero_recall_for_its_class(self):
        task = _make_task()

        gt_instance_map = np.zeros((6, 6), dtype=np.int64)
        gt_instance_map[1:4, 1:4] = 1
        gt_class_map = np.zeros((6, 6), dtype=np.uint8)
        gt_class_map[1:4, 1:4] = 1  # negative

        pred_class_map = np.zeros(
            (6, 6), dtype=np.int64
        )  # predicts all background

        logits = _one_hot_logits(pred_class_map)
        batch = {
            "instance_map": torch.from_numpy(gt_instance_map).unsqueeze(0),
            "class_map": torch.from_numpy(gt_class_map).unsqueeze(0),
        }

        with torch.no_grad():
            out = task.postprocess(logits, batch)
        metrics = task.compute_metrics(out)

        assert metrics["dq_negative"] == pytest.approx(0.0)
        assert metrics["mpq"] == pytest.approx(0.0)
