import torch


def extract_slide_features(
    model: torch.nn.Module,
    slides: torch.Tensor,  # (B, N, C, H, W)
    masks: None | torch.Tensor = None,
    is_training: bool = False,
) -> torch.Tensor:  # (B, N, D)
    """
    Per-tile features of a batch of bags, `(B, N, D)`.

    `model` maps `(K, C, H, W)` tiles to `(K, D)` vectors, any spatial
    pooling inside it; another output rank raises `ValueError`. Only the
    tiles `masks` marks non-zero are encoded (all of them when `masks` is
    None); padded positions come back as zeros, in the model output's dtype
    and on `slides`' device.

    Leaves `model` in train mode, with gradients, when `is_training`, and
    otherwise in eval mode, run without gradients. A batch with no valid
    tile runs the model once, in eval mode, on its first position to learn
    D.
    """
    batch_size, nb_patches, C, H, W = slides.shape

    if masks is None:
        masks = torch.ones(batch_size, nb_patches, device=slides.device)

    patches_flat = slides.view(batch_size * nb_patches, C, H, W)
    masks_flat = masks.view(-1)
    valid_indices = torch.nonzero(masks_flat).squeeze(-1)

    if len(valid_indices) > 0:
        valid_patches = patches_flat[valid_indices]

        if is_training:
            model.train()
            valid_features = model(valid_patches)

        else:
            model.eval()
            with torch.no_grad():
                valid_features = model(valid_patches)

        if valid_features.dim() != 2:
            raise ValueError(
                f"Model should return 2D features (N, D), got {valid_features.shape}. "
                "Foundation models should handle spatial aggregation internally."
            )

        feature_dim = valid_features.shape[1]
        features_flat = torch.zeros(
            batch_size * nb_patches,
            feature_dim,
            device=slides.device,
            dtype=valid_features.dtype,
        )
        features_flat[valid_indices] = valid_features

    else:
        # No valid tile: one forward pass on a padding tile gives D.
        dummy = patches_flat[0:1]
        with torch.no_grad():
            model.eval()
            dummy_features = model(dummy)

        feature_dim = dummy_features.shape[1]
        features_flat = torch.zeros(
            batch_size * nb_patches,
            feature_dim,
            device=slides.device,
            dtype=dummy_features.dtype,
        )

    return features_flat.view(batch_size, nb_patches, feature_dim)
