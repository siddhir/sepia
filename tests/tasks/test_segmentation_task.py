import pytest
import torch

from sepia.tasks.segmentation import SegmentationTask

HEAD_CFG = {"nb_classes": 2, "encoder_channels": [8], "decoder_channels": [8]}


def _make_task(pos_weight=None, dice_ignore_empty=False):
    return SegmentationTask(
        head_config=HEAD_CFG,
        target_size=(16, 16),
        loss_pos_weight=pos_weight,
        dice_ignore_empty=dice_ignore_empty,
        device="cpu",
    )


def test_pos_weight_shifts_loss_minimum_toward_foreground():
    """
    With severe class imbalance (10% fg) and no pos_weight, the combined
    BCE+Dice loss minimum is in the all-background region (logit < 0).
    With pos_weight ≈ 9 the minimum must shift toward logit > -0.5.
    """
    B, H, W = 8, 16, 16
    fg_frac = 0.10

    targets = torch.zeros(B, H, W)
    n_fg = int(fg_frac * H * W)
    # Place foreground pixels in a contiguous block.
    rows = n_fg // W + 1
    cols = min(W, n_fg)
    targets[:, :rows, :cols] = 1.0

    def combined_loss(logit_val, task):
        logits = torch.full((B, 1, H, W), logit_val)
        batch = {"mask": targets}
        return task.compute_loss(logits, batch).item()

    task_no_pw = _make_task(pos_weight=None)
    task_with_pw = _make_task(pos_weight=9.0)

    # Without pos_weight: loss at logit=-2 must be lower than at logit=0
    # (minimum is in background territory).
    assert combined_loss(-2.0, task_no_pw) < combined_loss(0.0, task_no_pw)

    # With pos_weight=9: loss at logit=0 must be lower than at logit=-2
    # (minimum has shifted toward the foreground side).
    assert combined_loss(0.0, task_with_pw) < combined_loss(-2.0, task_with_pw)


def test_dice_ignore_empty_forwarded():
    """dice_ignore_empty=True must reach the DiceLoss instance inside CombinedLoss."""
    task = _make_task(dice_ignore_empty=True)
    dice = task.loss.losses[1]
    assert dice.ignore_empty is True


def test_pred_fg_rate_zero_when_all_background():
    """pred_fg_rate must be 0 when the model predicts all background."""
    task = _make_task()
    B, H, W = 4, 16, 16
    logits = torch.full((B, 1, H, W), -5.0)  # all-background
    targets = torch.zeros(B, H, W)
    targets[0, :4, :4] = 1.0  # some true foreground
    batch = {"mask": targets}
    with torch.no_grad():
        out = task.postprocess(logits, batch)
    metrics = task.compute_metrics({k: v.unsqueeze(0) for k, v in out.items()})
    assert "pred_fg_rate" in metrics
    assert metrics["pred_fg_rate"] < 0.001


def test_pred_fg_rate_positive_when_model_predicts_foreground():
    """pred_fg_rate > 0 when model outputs positive logits on some pixels."""
    task = _make_task()
    B, H, W = 4, 16, 16
    logits = torch.full((B, 1, H, W), -5.0)
    logits[:, :, :4, :4] = 5.0  # predict top-left as foreground
    targets = torch.zeros(B, H, W)
    batch = {"mask": targets}
    with torch.no_grad():
        out = task.postprocess(logits, batch)
    metrics = task.compute_metrics({k: v.unsqueeze(0) for k, v in out.items()})
    expected_rate = (4 * 4) / (H * W)  # 16/256 — each image has a 4×4 fg block
    assert abs(metrics["pred_fg_rate"] - expected_rate) < 1e-4


def test_multiclass_dice_iou_excludes_zero_support_class():
    """
    A class absent from both predictions and ground truth (zero support)
    must not drag the macro dice/iou mean toward 0 -- it should be excluded
    from the mean entirely, mirroring `compute_panoptic_quality_metrics`'s
    `has_support` guard in instance_segmentation.py.
    """
    task = SegmentationTask(
        head_config={
            "nb_classes": 4,
            "encoder_channels": [8],
            "decoder_channels": [8],
        },
        target_size=(16, 16),
        device="cpu",
    )
    # Class 0 is background and never enters the macro (see
    # test_multiclass_dice_macro_is_over_foreground_classes). Class 1:
    # tp=5, fp=1, fn=1 (has support). Class 2: tp=3, fp=0, fn=2 (has
    # support). Class 3: tp=fp=fn=0 -- never predicted nor present in
    # ground truth, i.e. genuinely zero support, not just a bad prediction.
    outputs = {
        "tp": torch.tensor([[100.0, 5.0, 3.0, 0.0]]),
        "fp": torch.tensor([[2.0, 1.0, 0.0, 0.0]]),
        "fn": torch.tensor([[3.0, 1.0, 2.0, 0.0]]),
    }
    metrics = task.compute_metrics(outputs)

    dice0 = 2 * 5 / (2 * 5 + 1 + 1)
    dice1 = 2 * 3 / (2 * 3 + 0 + 2)
    expected_dice_macro = (dice0 + dice1) / 2
    assert metrics["dice"] == pytest.approx(expected_dice_macro, rel=1e-4)

    iou0 = 5 / (5 + 1 + 1)
    iou1 = 3 / (3 + 0 + 2)
    expected_iou_macro = (iou0 + iou1) / 2
    assert metrics["iou"] == pytest.approx(expected_iou_macro, rel=1e-4)

    # The naive (unguarded) mean over all 3 classes -- including the
    # zero-support class's degenerate dice/iou of 0 -- would have been
    # noticeably lower; assert we are NOT computing that.
    naive_dice_macro = (dice0 + dice1 + 0.0) / 3
    assert metrics["dice"] != pytest.approx(naive_dice_macro, rel=1e-4)


def test_dice_ignore_empty_rejected_for_multiclass():
    """
    dice_ignore_empty=True has no well-defined meaning across more than
    one foreground class, so nb_classes > 2 combined with it must raise.
    """
    with pytest.raises(ValueError, match="dice_ignore_empty"):
        SegmentationTask(
            head_config={
                "nb_classes": 3,
                "encoder_channels": [8],
                "decoder_channels": [8],
            },
            target_size=(16, 16),
            dice_ignore_empty=True,
            device="cpu",
        )


def test_class_weights_reach_both_ce_and_dice_terms():
    """class_weights must be forwarded to both the CE and Dice terms."""
    task = SegmentationTask(
        head_config={
            "nb_classes": 3,
            "encoder_channels": [8],
            "decoder_channels": [8],
        },
        target_size=(16, 16),
        class_weights=[1.0, 2.0, 3.0],
        device="cpu",
    )
    ce, dice = task.loss.losses
    assert torch.allclose(ce.weight, torch.tensor([1.0, 2.0, 3.0]))
    assert torch.allclose(dice.class_weights, torch.tensor([1.0, 2.0, 3.0]))


def test_multiclass_dice_macro_is_over_foreground_classes():
    """The multi-class macro leaves the background class out, as binary
    Dice does: averaged in, a near-perfect background would lift it.
    """
    task = SegmentationTask(
        head_config={
            "nb_classes": 3,
            "encoder_channels": [8],
            "decoder_channels": [8],
        },
        device="cpu",
    )
    # Background perfect (Dice 1); classes 1 and 2 at Dice 2/3 each.
    counts = {
        "tp": torch.tensor([[1000.0, 1.0, 1.0]]),
        "fp": torch.tensor([[0.0, 1.0, 0.0]]),
        "fn": torch.tensor([[0.0, 0.0, 1.0]]),
    }

    metrics = task.compute_metrics(counts)

    assert abs(metrics["dice"] - 2 / 3) < 1e-6
    assert abs(metrics["iou"] - 1 / 2) < 1e-6
