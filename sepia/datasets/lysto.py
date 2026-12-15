"""
LysTo: IHC tiles labelled with their lymphocyte count, one sample per tile.

The module is named for the format; the registered key is `lysto_256`. The
whole file is hashed into the feature-cache fingerprint
(`extraction_code_digest` in `leaderboard/models/extract_features.py`): a
code change anywhere in it, not a comment or a docstring, refuses the caches
extracted before it. Provenance, counts and the read size:
`leaderboard/configs/datasets/lysto_256_1_reference.yaml` and the Hugging
Face dataset card, https://huggingface.co/datasets/wearewaiv/lysto_256.
"""

import numpy as np
import pandas as pd
from PIL import Image

from sepia.datasets.base import BaseDataset
from sepia.splits import Split
from sepia.transforms.base import TaskTransform, Transform
from sepia.utils import Path


class Lysto256Dataset(BaseDataset):
    """
    One 256 px IHC tile per sample, labelled with its lymphocyte count.

    `metadata_path` is the `metadata.csv` beside the images, as
    `enrich_lysto_256_config`
    (`leaderboard/datasets/lysto_256/generate_lysto_256.py`) sets it:
    columns `id`, `count`, `organ` (organ and slide, e.g. `colon_5`),
    `split` and `image_path` (relative to `data_dir`), as the
    `wearewaiv/lysto_256` Hub mirror ships them, its 299 px source tiles
    resized to 256 px. The split is the `split` column; the label is
    the count as a float, a regression target with no label encoding.
    """

    DATA_KEY = "image"

    def __init__(
        self,
        data_dir: Path,
        metadata_path: Path,
        initial_transform: Transform | None = None,
        model_transform: Transform | None = None,
        final_transform: TaskTransform | None = None,
    ):
        self.data_dir = Path(data_dir)
        metadata_path = Path(metadata_path)

        if not metadata_path.exists():
            raise FileNotFoundError(
                f"Metadata file not found: {metadata_path}."
            )

        self._metadata_df = pd.read_csv(metadata_path)

        # Index -> image path, filled by `list_samples`; kept out of the
        # sample dicts, which `__getitem__` merges into every sample.
        self._image_paths: list[Path] = []

        super().__init__(
            initial_transform=initial_transform,
            model_transform=model_transform,
            final_transform=final_transform,
        )

    def get_splits(self) -> dict[str, Split]:
        """
        Sample ids per split, from the `split` column; a row whose value is
        not train, val or test is in no split.
        """
        self._ensure_samples_loaded()
        assert self._samples_info is not None

        splits: dict = {"train": [], "val": [], "test": []}
        for info in self._samples_info:
            split_name = info.get("split")
            if split_name in splits:
                splits[split_name].append(info["sample_id"])

        return splits

    def list_samples(self) -> list[dict]:
        """
        One dict per tile (`sample_id`, `label` as a float count, `split`),
        in a seeded shuffled order that `_image_paths` follows.
        """
        # Seeded: every run lists the samples, the split lists and
        # `_image_paths` in the same order.
        shuffled_df = self._metadata_df.sample(
            frac=1, random_state=42
        ).reset_index(drop=True)

        self._image_paths = shuffled_df["image_path"].tolist()

        return [
            {
                "sample_id": sid,
                "label": float(count),
                "split": split,
            }
            for sid, count, split in zip(
                shuffled_df["id"].astype(str),
                shuffled_df["count"],
                shuffled_df["split"].astype(str),
                strict=False,
            )
        ]

    def load_data(self, idx: int) -> dict:
        """The tile at `idx` under `image`, an (H, W, 3) uint8 RGB array."""
        image_path = self.data_dir / self._image_paths[idx]

        image = Image.open(image_path).convert("RGB")
        image = np.array(image)

        return {"image": image}
