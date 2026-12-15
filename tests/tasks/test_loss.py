import pytest
import torch

from sepia.tasks.loss import DiceLoss, HVLoss


def test_dice_loss_ignore_empty_excludes_background_only_images():
    """DiceLoss(ignore_empty=True) must not penalise all-background targets."""
    B, H, W = 4, 16, 16
    logits = torch.zeros(B, H, W)

    # First 2 images: empty masks.  Last 2: half foreground.
    targets = torch.zeros(B, H, W)
    targets[2:, : H // 2, :] = 1.0

    loss_with = DiceLoss(smooth=1.0, ignore_empty=True)(logits, targets)
    loss_without = DiceLoss(smooth=1.0, ignore_empty=False)(logits, targets)

    # ignore_empty should give a different (higher) loss because the easy
    # all-background images are excluded from the average.
    assert not torch.isclose(loss_with, loss_without, atol=1e-4)
    # With empty images excluded the loss is computed on the 2 non-empty images
    # only — those have real foreground, so loss must be < 1.
    assert loss_with < 1.0


def test_dice_loss_ignore_empty_all_background_batch_returns_zero():
    """When every image in the batch is background and ignore_empty=True, loss=0."""
    logits = torch.zeros(4, 16, 16)
    targets = torch.zeros(4, 16, 16)
    loss = DiceLoss(smooth=1.0, ignore_empty=True)(logits, targets)
    assert torch.isclose(loss, torch.tensor(0.0), atol=1e-6)


def test_dice_loss_ignore_empty_all_empty_fallback_is_graph_connected():
    """
    The all-empty fallback must stay attached to the autograd graph
    (`(probs * 0.0).sum()`, a function of `logits`) rather than a
    disconnected `torch.tensor(0.0, requires_grad=True)` leaf, so
    `.backward()` gives a well-defined (zero) gradient w.r.t. `logits`.
    """
    logits = torch.zeros(4, 16, 16, requires_grad=True)
    targets = torch.zeros(4, 16, 16)
    loss = DiceLoss(smooth=1.0, ignore_empty=True)(logits, targets)
    loss.backward()
    assert logits.grad is not None
    assert torch.allclose(logits.grad, torch.zeros_like(logits))


class TestDiceLossMultiClassExtras:
    """`exclude_background` and `class_weights` (multi-class-only, opt-in)."""

    @staticmethod
    def _manual_dice_per_class(logits, targets, num_classes, smooth=1.0):
        probs = torch.softmax(logits, dim=1)
        targets_oh = (
            torch.nn.functional.one_hot(targets, num_classes)
            .permute(0, 3, 1, 2)
            .float()
        )
        intersection = (probs * targets_oh).sum(dim=(2, 3))
        union = probs.sum(dim=(2, 3)) + targets_oh.sum(dim=(2, 3))
        dice = (2.0 * intersection + smooth) / (union + smooth)
        return dice.mean(dim=0)  # (C,)

    def test_exclude_background_matches_manual_computation(self):
        torch.manual_seed(1)
        logits = torch.randn(2, 3, 8, 8)
        targets = torch.randint(0, 3, (2, 8, 8))
        loss = DiceLoss(smooth=1.0, exclude_background=True)(logits, targets)

        dice_per_class = self._manual_dice_per_class(logits, targets, 3)
        expected = 1.0 - dice_per_class[1:].mean()
        assert torch.isclose(loss, expected, atol=1e-6)

    def test_class_weights_matches_weighted_mean_convention(self):
        torch.manual_seed(3)
        logits = torch.randn(2, 3, 8, 8)
        targets = torch.randint(0, 3, (2, 8, 8))
        weights = [1.0, 2.0, 3.0]

        loss = DiceLoss(smooth=1.0, class_weights=weights)(logits, targets)

        dice_per_class = self._manual_dice_per_class(logits, targets, 3)
        w = torch.tensor(weights)
        expected = 1.0 - (dice_per_class * w).sum() / w.sum()
        assert torch.isclose(loss, expected, atol=1e-6)

    def test_uniform_class_weights_match_unweighted(self):
        """Equal weights must reduce to the plain (unweighted) class mean."""
        torch.manual_seed(4)
        logits = torch.randn(2, 3, 8, 8)
        targets = torch.randint(0, 3, (2, 8, 8))
        unweighted = DiceLoss(smooth=1.0)(logits, targets)
        uniform = DiceLoss(smooth=1.0, class_weights=[2.0, 2.0, 2.0])(
            logits, targets
        )
        assert torch.isclose(unweighted, uniform, atol=1e-5)

    def test_class_weights_wrong_length_raises(self):
        logits = torch.randn(2, 3, 8, 8)
        targets = torch.randint(0, 3, (2, 8, 8))
        loss_fn = DiceLoss(smooth=1.0, class_weights=[1.0, 2.0])
        with pytest.raises(ValueError, match="class_weights"):
            loss_fn(logits, targets)

    def test_exclude_background_drops_matching_weight_entry(self):
        torch.manual_seed(5)
        logits = torch.randn(2, 3, 8, 8)
        targets = torch.randint(0, 3, (2, 8, 8))
        weights = [10.0, 1.0, 3.0]  # background weight (10.0) must be dropped

        loss = DiceLoss(
            smooth=1.0, exclude_background=True, class_weights=weights
        )(logits, targets)

        dice_per_class = self._manual_dice_per_class(logits, targets, 3)[1:]
        w = torch.tensor(weights[1:])
        expected = 1.0 - (dice_per_class * w).sum() / w.sum()
        assert torch.isclose(loss, expected, atol=1e-6)

    def test_binary_mode_ignores_multiclass_only_kwargs(self):
        torch.manual_seed(6)
        logits = torch.randn(3, 16, 16)
        targets = torch.randint(0, 2, (3, 16, 16)).float()
        plain = DiceLoss(smooth=1.0)(logits, targets)
        with_extras = DiceLoss(
            smooth=1.0, exclude_background=True, class_weights=[1.0, 2.0]
        )(logits, targets)
        assert torch.isclose(plain, with_extras, atol=1e-6)


class TestHVLoss:
    def test_zero_when_prediction_matches_target_exactly(self):
        torch.manual_seed(0)
        target = torch.randn(2, 2, 16, 16)
        fg_mask = torch.ones(2, 16, 16)
        loss = HVLoss(lambda_grad=2.0)(target.clone(), target, fg_mask)
        assert torch.isclose(loss, torch.tensor(0.0), atol=1e-5)

    def test_nonzero_when_prediction_differs(self):
        torch.manual_seed(0)
        target = torch.randn(2, 2, 16, 16)
        pred = target + torch.randn_like(target)
        fg_mask = torch.ones(2, 16, 16)
        loss = HVLoss(lambda_grad=2.0)(pred, target, fg_mask)
        assert loss.item() > 0

    def test_gradient_term_is_masked_to_foreground(self):
        # Same pred/target pair (spatially-varying, so the raw Sobel
        # gradients genuinely differ) scored with an all-zero fg_mask vs
        # an all-one fg_mask: the gradient term must vanish entirely under
        # the all-zero mask, leaving only the plain-MSE term -- so the
        # all-one-mask loss must be strictly larger.
        torch.manual_seed(0)
        target = (
            torch.arange(16 * 16, dtype=torch.float32)
            .reshape(1, 1, 16, 16)
            .repeat(1, 2, 1, 1)
        )
        pred = target + torch.randn_like(target)

        loss_fn = HVLoss(lambda_grad=2.0)
        loss_no_fg = loss_fn(pred, target, torch.zeros(1, 16, 16))
        loss_full_fg = loss_fn(pred, target, torch.ones(1, 16, 16))
        mse_only = torch.nn.functional.mse_loss(pred, target)

        assert torch.isclose(loss_no_fg, mse_only, atol=1e-5)
        assert loss_full_fg.item() > loss_no_fg.item()

    def test_shapes_batch_and_spatial_preserved_in_computation(self):
        torch.manual_seed(0)
        pred = torch.randn(4, 2, 32, 32, requires_grad=True)
        target = torch.randn(4, 2, 32, 32)
        fg_mask = torch.randint(0, 2, (4, 32, 32)).float()
        loss = HVLoss()(pred, target, fg_mask)
        assert loss.dim() == 0  # scalar
        loss.backward()
        assert pred.grad is not None


class TestHVLossCrossTermsOnly:
    """`cross_terms_only` (opt-in scaffold for HoVer-Net's canonical MSGE)."""

    def test_zero_when_prediction_matches_target_exactly(self):
        torch.manual_seed(0)
        target = torch.randn(2, 2, 16, 16)
        fg_mask = torch.ones(2, 16, 16)
        loss = HVLoss(lambda_grad=2.0, cross_terms_only=True)(
            target.clone(), target, fg_mask
        )
        assert torch.isclose(loss, torch.tensor(0.0), atol=1e-5)

    def test_matches_manual_two_term_msge(self):
        torch.manual_seed(1)
        pred = torch.randn(2, 2, 16, 16)
        target = torch.randn(2, 2, 16, 16)
        fg_mask = torch.randint(0, 2, (2, 16, 16)).float()

        loss_fn = HVLoss(lambda_grad=2.0, cross_terms_only=True)
        loss = loss_fn(pred, target, fg_mask)

        mse = torch.nn.functional.mse_loss(pred, target)
        fg = fg_mask.unsqueeze(1)
        pred_grad = loss_fn._sobel_gradients(pred) * fg
        target_grad = loss_fn._sobel_gradients(target) * fg
        # Channel order from `_sobel_gradients`: [grad_x(H), grad_x(V),
        # grad_y(H), grad_y(V)]. The canonical MSGE keeps only grad_x(H)
        # (index 0) and grad_y(V) (index 3).
        cross_idx = torch.tensor([0, 3])
        grad_loss = torch.nn.functional.mse_loss(
            pred_grad.index_select(1, cross_idx),
            target_grad.index_select(1, cross_idx),
        )
        expected = mse + 2.0 * grad_loss
        assert torch.isclose(loss, expected, atol=1e-5)

    def test_wrong_channel_count_raises(self):
        pred = torch.randn(2, 3, 16, 16)
        target = torch.randn(2, 3, 16, 16)
        fg_mask = torch.ones(2, 16, 16)
        loss_fn = HVLoss(lambda_grad=2.0, cross_terms_only=True)
        with pytest.raises(ValueError, match="2-channel"):
            loss_fn(pred, target, fg_mask)
