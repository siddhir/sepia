import torch
import torch.nn as nn
import torch.nn.functional as F

_SOBEL_X = torch.tensor([
    [-1.0, 0.0, 1.0],
    [-2.0, 0.0, 2.0],
    [-1.0, 0.0, 1.0],
]).view(1, 1, 3, 3)
_SOBEL_Y = _SOBEL_X.transpose(2, 3)


class DiceLoss(nn.Module):
    """Binary or multi-class Dice loss with additive numerator/denominator smoothing.

    Binary ignore_empty excludes images without foreground; an all-empty batch
    returns a graph-connected zero. This avoids the all-background Dice
    plateau on sparse-mask cohorts. Multi-class exclude_background drops
    channel 0; by default background is included. These options are independent.

    Multi-class class_weights must cover the full alphabet, including background
    when excluded. Average Dice over the batch first, then use
    sum(weight * dice) / sum(weight) across retained classes. Without weights,
    use the class mean. Multi-class options have no effect in binary mode.
    """

    def __init__(
        self,
        smooth: float = 1.0,
        ignore_empty: bool = False,
        exclude_background: bool = False,
        class_weights: torch.Tensor | list[float] | None = None,
    ):
        super().__init__()
        self.smooth = smooth
        self.ignore_empty = ignore_empty
        self.exclude_background = exclude_background
        if class_weights is not None and not torch.is_tensor(class_weights):
            class_weights = torch.tensor(class_weights, dtype=torch.float32)
        # Nonpersistent buffer: follows device moves without entering checkpoints.
        self.register_buffer("class_weights", class_weights, persistent=False)

    def forward(
        self, logits: torch.Tensor, targets: torch.Tensor
    ) -> torch.Tensor:
        """Return scalar Dice loss for (B, H, W) targets.

        Binary logits are (B, H, W), passed through sigmoid; multi-class logits
        are (B, C, H, W), passed through softmax. Channel 0 is background.
        """
        if logits.dim() == 3:
            probs = torch.sigmoid(logits)
            targets = targets.float()

            if self.ignore_empty:
                has_fg = targets.sum(dim=(1, 2)) > 0  # (B,)
                if not has_fg.any():
                    # Keep zero loss connected to the prediction graph.
                    return (probs * 0.0).sum()
                probs = probs[has_fg]
                targets = targets[has_fg]

            intersection = (probs * targets).sum(dim=(1, 2))
            union = probs.sum(dim=(1, 2)) + targets.sum(dim=(1, 2))

            dice = (2.0 * intersection + self.smooth) / (union + self.smooth)
            return 1.0 - dice.mean()

        probs = F.softmax(logits, dim=1)
        num_classes = logits.shape[1]

        targets_one_hot = F.one_hot(targets.long(), num_classes=num_classes)
        targets_one_hot = targets_one_hot.permute(0, 3, 1, 2).float()

        intersection = (probs * targets_one_hot).sum(dim=(2, 3))
        union = probs.sum(dim=(2, 3)) + targets_one_hot.sum(dim=(2, 3))

        dice = (2.0 * intersection + self.smooth) / (
            union + self.smooth
        )  # (B, C)

        if not self.exclude_background and self.class_weights is None:
            return 1.0 - dice.mean()

        if (
            self.class_weights is not None
            and self.class_weights.numel() != num_classes
        ):
            raise ValueError(
                f"class_weights has {self.class_weights.numel()} entries, "
                f"expected num_classes={num_classes}."
            )

        dice_per_class = dice.mean(dim=0)  # (C,) -- mean over batch first.
        weight = self.class_weights
        if self.exclude_background:
            dice_per_class = dice_per_class[1:]
            if weight is not None:
                weight = weight[1:]

        if weight is None:
            weighted_dice = dice_per_class.mean()
        else:
            weight = weight.to(
                device=dice_per_class.device, dtype=dice_per_class.dtype
            )
            weighted_dice = (dice_per_class * weight).sum() / weight.sum()

        return 1.0 - weighted_dice


class CombinedLoss(nn.Module):
    """Sum component losses with weights normalized by their total; lengths must match."""

    def __init__(self, losses: list[nn.Module], weights: list[float]):
        super().__init__()

        if len(losses) != len(weights):
            raise ValueError(
                f"Number of losses ({len(losses)}) must match number of weights ({len(weights)})."
            )

        self.losses = nn.ModuleList(losses)

        total = sum(weights)
        self.weights = [w / total for w in weights]

    def forward(
        self, logits: torch.Tensor, targets: torch.Tensor
    ) -> torch.Tensor:
        """Return the weighted sum, passing the same logits and targets to each loss."""
        total_loss = 0.0
        for loss_fn, weight in zip(self.losses, self.weights, strict=False):
            total_loss += weight * loss_fn(logits, targets)
        return total_loss


class HVLoss(nn.Module):
    """HoVer-Net-style HV loss, with a different gradient term from canonical MSGE.

    For P, T shaped (B, 2, H, W), channels H then V:
        loss = mean((P - T)^2) + lambda_grad * mean((fg * (S(P) - S(T)))^2)
    S uses zero-padded, unnormalized 3x3 Sobel kernels (unit-ramp gain 8),
    ordered [dx(H), dx(V), dy(H), dy(V)]. Both means include all pixels in
    the denominator; foreground masks only the gradient numerator.

    cross_terms_only=True retains dx(H), dy(V) and requires two input channels.
    It changes only channel selection: HoVer-Net's msge_loss
    (vqdang/hover_net, models/hovernet/utils.py; paper eq. 3) also uses a
    normalized 5x5 h/(h^2+v^2) kernel (gain 12) and a nuclear-pixel denominator.
    Thus no fixed rescaling makes the two losses equivalent. Defaults retain
    four terms and lambda_grad=2, matching HoVer-Net's 1:2 MSE/gradient ratio.
    Changing this loss moves every CellViT result; keep it until a deliberate
    rebaseline.
    """

    def __init__(
        self, lambda_grad: float = 2.0, cross_terms_only: bool = False
    ):
        super().__init__()
        self.lambda_grad = lambda_grad
        self.cross_terms_only = cross_terms_only
        self.register_buffer("sobel_x", _SOBEL_X.clone())
        self.register_buffer("sobel_y", _SOBEL_Y.clone())

    def _sobel_gradients(self, x: torch.Tensor) -> torch.Tensor:
        """Return (B, 2*C, H, W) gradients: all x channels, then all y channels."""
        b, c, h, w = x.shape
        x_flat = x.reshape(b * c, 1, h, w)
        grad_x = F.conv2d(x_flat, self.sobel_x, padding=1).reshape(b, c, h, w)
        grad_y = F.conv2d(x_flat, self.sobel_y, padding=1).reshape(b, c, h, w)
        return torch.cat([grad_x, grad_y], dim=1)

    def forward(
        self,
        pred_hv: torch.Tensor,
        target_hv: torch.Tensor,
        fg_mask: torch.Tensor,
    ) -> torch.Tensor:
        """Return scalar HV loss for pred/target (B, 2, H, W) and fg (B, H, W).

        fg_mask uses {0, 1}; background contributes to the all-pixel denominators.
        """
        mse = F.mse_loss(pred_hv, target_hv)

        fg = fg_mask.unsqueeze(1).float()  # (B, 1, H, W), broadcasts over 2*C
        pred_grad = self._sobel_gradients(pred_hv) * fg
        target_grad = self._sobel_gradients(target_hv) * fg

        if self.cross_terms_only:
            c = pred_hv.shape[1]
            if c != 2:
                raise ValueError(
                    "cross_terms_only=True requires a 2-channel (H, V) "
                    f"input, got {c} channels."
                )
            # Keep dx(H), dy(V): indices 0 and 3 in [dx(H), dx(V), dy(H), dy(V)].
            cross_idx = torch.tensor([0, 2 * c - 1], device=pred_grad.device)
            pred_grad = pred_grad.index_select(1, cross_idx)
            target_grad = target_grad.index_select(1, cross_idx)

        grad_loss = F.mse_loss(pred_grad, target_grad)

        return mse + self.lambda_grad * grad_loss
