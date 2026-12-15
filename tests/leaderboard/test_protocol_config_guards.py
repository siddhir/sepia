"""Config guards for keys that can silently change the protocol.

- The smoke-test subsample anchor (`SubsampleSplitUniform`, 1000/100/200)
  sits in five real client configs, one edit away from live, which would
  train a real entry on a subsample. The live split transform must be null.
- Model client YAMLs merge last, so one of them could override epochs,
  learning rate, batch size, patience or augmentation for a single
  backbone and the whole column would look comparable. None may.
"""

from pathlib import Path

import pytest
import yaml

from leaderboard.registry import DATASETS
from tests.leaderboard.test_hp_search_uniform import CONFIG_DIR, _merged

MODEL_CONFIGS = sorted(
    p
    for p in (CONFIG_DIR.parent / "models").glob("*_client.yaml")
    if not p.name.startswith("_")
)

#: Blocks and keys that belong to the protocol, set per dataset for every
#: model alike. A model client config may still set device, worker count,
#: pin_memory, extraction settings and the head's shape keys.
PROTOCOL_BLOCKS = ("optimizer", "scheduler", "hp_search")
PROTOCOL_KEYS = {
    "runner": {
        "max_epochs",
        "nb_steps",
        "early_stopping_patience",
        "monitor_metric",
        "monitor_mode",
        "n_models_per_split",
    },
    "dataloader": {"batch_size", "patient_aware_sampling"},
    "task": {"use_augmentations", "conf_threshold"},
}


def _protocol_overrides(model_config: dict) -> list[str]:
    found = [block for block in PROTOCOL_BLOCKS if block in model_config]
    for block, keys in PROTOCOL_KEYS.items():
        found += [
            f"{block}.{key}"
            for key in keys & set(model_config.get(block) or {})
        ]
    return found


@pytest.mark.parametrize("entry", sorted(DATASETS))
def test_live_datasets_run_their_full_splits(entry):
    transform = (_merged(entry).get("dataset_benchmark") or {}).get("transform")

    assert transform is None, (
        f"{entry} trains on a split transform ({transform}); the smoke "
        "subsample belongs in the synthetic fake/_dataset.yaml layer only."
    )


@pytest.mark.parametrize("path", MODEL_CONFIGS, ids=lambda p: p.stem)
def test_model_configs_do_not_touch_the_protocol(path):
    config = yaml.safe_load(Path(path).read_text()) or {}

    assert _protocol_overrides(config) == [], (
        f"{path.name} overrides protocol keys for one backbone: "
        f"{_protocol_overrides(config)}"
    )
