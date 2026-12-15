import torch

from sepia.heads.attention_based_mil import ABMILHead


def test_deep_mil_head():
    """
    Test Deep MIL Head for WSI classification.
    """
    # Create fake bag of instances (WSI with multiple tiles).
    batch_size = 2
    nb_tiles = 10
    feature_dim = 8

    # Create head.
    head = ABMILHead(
        in_features=feature_dim,
        hidden_features=32,
        nb_classes=2,
    )

    # Fake features from tiles: (B, N, D).
    features = torch.randn(batch_size, nb_tiles, feature_dim)

    # Optional mask (e.g., some bags have fewer tiles).
    mask = torch.ones(batch_size, nb_tiles, dtype=torch.bool)
    mask[0, 8:] = False  # First bag has only 8 valid tiles.
    mask[1, 9:] = False  # Second bag has only 9 valid tiles.

    # Forward pass.
    with torch.no_grad():
        output = head(features, mask)

    assert output.shape == (batch_size, 2)


def test_forward_handles_entirely_empty_bag_without_nan():
    """
    A bag whose mask is entirely zero would otherwise mask every
    attention score to -inf, making the softmax denominator 0 (NaN) and
    poisoning the rest of the forward pass. Forward must stay finite for
    that bag (falling back to uniform attention) while a well-formed bag
    in the same batch is unaffected.
    """
    torch.manual_seed(0)
    batch_size, nb_tiles, feature_dim = 2, 5, 8
    head = ABMILHead(in_features=feature_dim, hidden_features=16, nb_classes=2)
    features = torch.randn(batch_size, nb_tiles, feature_dim)
    mask = torch.ones(batch_size, nb_tiles, dtype=torch.bool)
    mask[0, :] = False  # first bag is entirely padding

    with torch.no_grad():
        logits = head(features, mask)
        uniform = head.classifier(features[0].mean(dim=0))
        alone = head(features[1:], mask[1:])[0]

    assert torch.isfinite(logits).all()
    # Uniform attention for the degenerate bag: it pools its tile mean.
    assert torch.allclose(logits[0], uniform, atol=1e-6)
    # The well-formed second bag is unaffected: it scores as it would alone.
    assert torch.allclose(logits[1], alone, atol=1e-6)


def test_forward_gradient_flows_for_empty_bag_without_nan():
    """
    Backward through a batch containing an entirely-empty bag must not
    poison any parameter's gradient with NaN.
    """
    torch.manual_seed(0)
    batch_size, nb_tiles, feature_dim = 2, 5, 8
    head = ABMILHead(in_features=feature_dim, hidden_features=16, nb_classes=2)
    features = torch.randn(
        batch_size, nb_tiles, feature_dim, requires_grad=True
    )
    mask = torch.ones(batch_size, nb_tiles, dtype=torch.bool)
    mask[0, :] = False  # first bag is entirely padding

    logits = head(features, mask)
    logits.sum().backward()

    assert features.grad is not None
    assert torch.isfinite(features.grad).all()
    for param in head.parameters():
        assert param.grad is not None
        assert torch.isfinite(param.grad).all()
