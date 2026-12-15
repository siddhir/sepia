"""
MIHIC: IHC tiles of lung TMA sections, one sample per tile, seven tissue
classes.

The whole file is hashed into the feature-cache fingerprint
(`extraction_code_digest` in `leaderboard/models/extract_features.py`): a
code change anywhere in it, not a comment or a docstring, refuses the caches
extracted before it. Provenance, counts and the read size:
`leaderboard/configs/datasets/mihic_1_reference.yaml` and
`docs/datasets.md`.
"""

import numpy as np
import pandas as pd
from PIL import Image

from sepia.datasets.base import BaseDataset
from sepia.splits import Split
from sepia.transforms.base import TaskTransform, Transform
from sepia.utils import Path


class MIHICDataset(BaseDataset):
    """
    One 128 px IHC tile per sample, labelled with its tissue class.

    `metadata_path` is the `metadata.csv` beside the images, as
    `enrich_mihic_config` (`leaderboard/datasets/mihic/generate_mihic.py`)
    sets it: columns `id`, `stain`, `split`, `class` and `image_path`
    (relative to `data_dir`). `id` is the image path without its extension,
    since the cohort files one stem under several class folders. The split
    is the `split` column, the authors' folders; the label is the `class`
    string, encoded by the config's `label_to_idx`.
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
        One dict per tile (`sample_id`, `label`, `stain`, `split`), in a
        seeded shuffled order that `_image_paths` follows.
        """
        # Seeded: every run lists the samples, the split lists and
        # `_image_paths` in the same order.
        shuffled_df = self._metadata_df.sample(
            frac=1, random_state=42
        ).reset_index(drop=True)

        self._image_paths = shuffled_df["image_path"].tolist()

        sample_ids = shuffled_df["id"].astype(str)

        # zip rather than iterrows: about 310,000 rows.
        samples = [
            {
                "sample_id": sid,
                "label": label,
                "stain": stain,
                "split": split,
            }
            for sid, label, stain, split in zip(
                sample_ids,
                shuffled_df["class"].astype(str),
                shuffled_df["stain"].astype(str),
                shuffled_df["split"].astype(str),
                strict=False,
            )
        ]

        return samples

    def load_data(self, idx: int) -> dict:
        """The tile at `idx` under `image`, an (H, W, 3) uint8 RGB array."""
        image_path = self.data_dir / self._image_paths[idx]

        image = Image.open(image_path).convert("RGB")
        image = np.array(image)

        return {"image": image}
