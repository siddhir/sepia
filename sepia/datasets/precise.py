"""
PRECISE: prostate biopsy tissue segmentation, HMWCK-AMACR IHC slides only.

One 256×256 tile at 0.5 µm/px (image and mask) per sample. Provenance,
source resolution and counts: the Hugging Face dataset card,
https://huggingface.co/datasets/wearewaiv/precise_256_20X; splits:
`data/in/precise_256_20X/splits.json`.
"""

import io
from collections.abc import Mapping

import numpy as np
import pyarrow.parquet as pq
from PIL import Image

from sepia.datasets.base import BaseDataset
from sepia.datasets.parquet_cache import CACHE_MAX_BYTES, ParquetColumnCache
from sepia.transforms.base import TaskTransform, Transform
from sepia.utils import Path

#: Source labels as stored in the masks (`label_descriptions.json`).
RAW_LABELS: dict[int, str] = {
    0: "background",
    1: "tumor",
    2: "benign_gland",
    3: "artifact",
    4: "hgpin",
    5: "intraductal_carcinoma",
    6: "atypical_intraductal_proliferation",
    7: "stroma",
}

#: The benchmark's 4-class merge; the reference config repeats it and
#: `tests/datasets/test_precise.py` holds the two equal.
#: `SegmentationTask` has no ignore index, so every raw label lands in a
#: scored class. Artifact (0.53% of tissue) goes to background. HGPIN, IDC
#: and AIP each cover ~0.1% of tissue in 2-3 patients, too few to score
#: alone, and all three are AMACR-positive glands, so they join tumour as
#: `malignant`. HGPIN is not itself malignant (0.13% of tissue): the class
#: name is not a diagnosis.
DEFAULT_CLASS_MAP: dict[int, int] = {
    0: 0,  # background
    3: 0,  # artifact -> background
    1: 1,  # tumor -> malignant
    4: 1,  # HGPIN -> malignant
    5: 1,  # intraductal carcinoma -> malignant
    6: 1,  # atypical intraductal proliferation -> malignant
    2: 2,  # benign gland
    7: 3,  # stroma
}
CLASS_NAMES: tuple[str, ...] = (
    "background",
    "malignant",
    "benign_gland",
    "stroma",
)


def build_label_lut(class_map: Mapping) -> np.ndarray:
    """
    Turn a raw-label -> class mapping into a 256-entry lookup table.

    Every raw label in `RAW_LABELS` must be mapped, raw 0 must map to class 0
    (rotation augmentation fills corners with 0, and the multi-class Dice
    drops class 0 from its mean), and the target classes must be contiguous
    from 0 so they match `head.nb_classes`. Any mask value outside
    `RAW_LABELS` maps to 255, which `load_data` refuses.
    """
    mapping = {int(raw): int(cls) for raw, cls in class_map.items()}
    missing = sorted(set(RAW_LABELS) - set(mapping))
    if missing:
        raise ValueError(f"class_map leaves raw labels {missing} unmapped.")
    unknown = sorted(set(mapping) - set(RAW_LABELS))
    if unknown:
        raise ValueError(f"class_map names unknown raw labels {unknown}.")
    if mapping[0] != 0:
        raise ValueError("class_map must send raw background (0) to class 0.")
    targets = sorted(set(mapping.values()))
    if targets != list(range(len(targets))):
        raise ValueError(
            f"class_map targets must be contiguous from 0, got {targets}."
        )
    lut = np.full(256, 255, dtype=np.uint8)
    for raw, cls in mapping.items():
        lut[raw] = cls
    return lut


class PreciseDataset(BaseDataset):
    """
    PRECISE tile-level multi-class tissue segmentation.

    `data_dir` holds `{patient_id}.parquet` files from the
    `wearewaiv/precise_256_20X` Hub mirror. Masks store the raw labels 0-7
    (`RAW_LABELS`) and `class_map` (raw label to class, None for
    `DEFAULT_CLASS_MAP`) merges them at load time, so a different merge is
    a config change, not a new download. `sample_id` is the stored
    `{slide_id}_{tile_x:06d}_{tile_y:06d}` (level-0 tile origin), unique by
    construction. Memory strategy as `FTUDataset`'s: metadata-only
    `list_samples`, one tile decoded per call from the per-process
    `ParquetColumnCache` bounded by `cache_max_bytes`.
    """

    DATA_KEY = "image"
    MASK_KEY = "mask"
    MASK_SEMANTIC = True

    def __init__(
        self,
        data_dir: Path,
        initial_transform: Transform | None = None,
        model_transform: Transform | None = None,
        final_transform: TaskTransform | None = None,
        class_map: Mapping | None = None,
        cache_max_bytes: int = CACHE_MAX_BYTES,
    ):
        self.data_dir = Path(data_dir)

        if not self.data_dir.exists():
            raise FileNotFoundError(
                f"Data directory not found: {self.data_dir}."
            )

        self.class_map = dict(
            DEFAULT_CLASS_MAP if class_map is None else class_map
        )
        self._label_lut = build_label_lut(self.class_map)

        # (parquet path, row within the file) per tile.
        self._tile_refs: list[tuple[str, int]] = []

        self.cache_max_bytes = int(cache_max_bytes)
        self._parquet_cache = ParquetColumnCache(
            columns=("image", "mask"),
            max_bytes=self.cache_max_bytes,
            owner=type(self).__name__,
        )

        super().__init__(
            initial_transform=initial_transform,
            model_transform=model_transform,
            final_transform=final_transform,
        )

    def list_samples(self) -> list[dict]:
        """
        Every tile, parquets in name order and rows in storage order.

        Metadata columns only. Keys: `sample_id`, `patient_id`, `slide_id`,
        `scanner`, `slide_diagnosis` and `label` (= `slide_diagnosis`),
        `tile_x`/`tile_y`.
        """
        self._tile_refs = []
        samples = []

        for parquet_path in sorted(self.data_dir.glob("*.parquet")):
            path_str = str(parquet_path)
            table = pq.read_table(
                parquet_path,
                columns=[
                    "sample_id",
                    "patient_id",
                    "slide_id",
                    "scanner",
                    "slide_diagnosis",
                    "tile_x",
                    "tile_y",
                ],
            )
            for row_idx, row in enumerate(table.to_pylist()):
                self._tile_refs.append((path_str, row_idx))
                samples.append({
                    "sample_id": row["sample_id"],
                    "patient_id": row["patient_id"],
                    "slide_id": row["slide_id"],
                    "scanner": row["scanner"],
                    "slide_diagnosis": row["slide_diagnosis"],
                    "label": row["slide_diagnosis"],
                    "tile_x": row["tile_x"],
                    "tile_y": row["tile_y"],
                })

        return samples

    def load_data(self, idx: int) -> dict:
        """
        `image` (H, W, 3) uint8 and the class-mapped `mask` (H, W) uint8 of
        tile `idx`; a mask value outside `RAW_LABELS` raises.
        """
        path_str, row_idx = self._tile_refs[idx]
        images, masks = self._parquet_cache.get(path_str)
        img_bytes = images[row_idx].as_py()
        mask_bytes = masks[row_idx].as_py()
        image = np.array(Image.open(io.BytesIO(img_bytes)).convert("RGB"))
        raw_mask = np.array(Image.open(io.BytesIO(mask_bytes)).convert("L"))
        mask = self._label_lut[raw_mask]
        if (mask == 255).any():
            bad = sorted(set(np.unique(raw_mask[mask == 255]).tolist()))
            raise ValueError(
                f"Tile {idx} ({path_str}, row {row_idx}) has mask values "
                f"{bad} outside the PRECISE labels 0-7."
            )
        return {"image": image, "mask": mask}
