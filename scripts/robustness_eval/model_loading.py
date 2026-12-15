"""Load a registered model and its tile preprocessing pipeline."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

from dotenv import load_dotenv

# huggingface_hub freezes cache paths at import time.
load_dotenv()

import torch  # noqa: E402

from leaderboard.models.backbone import tile_encoder  # noqa: E402
from sepia.transforms.structural import Scale  # noqa: E402
from sepia.utils import GenericBuilder  # noqa: E402


def load_model_and_transform(
    model_name: str,
    model_config_path: str,
    config_model: dict | None = None,
) -> tuple[torch.nn.Module, str, Scale, Callable]:
    """Return model, device, image scale and configured transform."""
    if config_model is None:
        config_model = resolve_her2_model_config(model_name, model_config_path)
    model, device = tile_encoder(model_name, config_model)
    model_transform: Callable = GenericBuilder().build(
        config_model["dataset"]["model_transform"]
    )
    return model, device, Scale(), model_transform


def resolve_her2_model_config(model_name: str, model_config_path: str) -> dict:
    """Resolve the model config against the HER2 test's effective 224px setup."""
    from leaderboard.benchmark import (
        _build_extraction_config,
        _load_leaderboard_config,
    )

    config_path = Path(model_config_path).resolve()
    master_path = (
        Path(__file__).resolve().parents[2] / "leaderboard/configs/master.yaml"
    )
    config = _load_leaderboard_config(master_path)
    if model_name not in config:
        raise KeyError(
            f"Model {model_name!r} is not in the current master config"
        )
    config[model_name] = dict(config[model_name])
    config[model_name]["configs"] = [config_path]
    return _build_extraction_config(
        "her2_scanner_gt450",
        model_name,
        config,
        force_all_samples_test=True,
    )
