"""
EndoNuke: 3-class nuclei point detection on endometrium ER/PR IHC.

One parquet per case (`source_id`, the slide's case number, EndoNuke's
nearest equivalent of a patient), in the `wearewaiv/endonuke` Hub
mirror, one row per 200x200 tile
(100x100 um at 0.5 um/px):

- `image`: HF image struct `{"bytes", "path"}`, JPEG RGB tile.
- `points_x`, `points_y`: `list<float32>`, nucleus centres in the tile's
  pixel frame.
- `points_class`: `list<int32>`, 0 stroma, 1 epithelium, 2 other.
- `sample_id`, `source_id`, `usage`.

The ground truth is a click per nucleus with a class, with no traced
boundary; the masks the authors build from the clicks are a watershed
instrument for DAB intensity, not segmentation ground truth, so the task is
point detection with a hit radius (`sepia/tasks/point_detection.py`; the
Hugging Face dataset card gives the evidence). The heatmap target is
rendered from the points at load time by `gaussian_heatmap`; the target
layout and its transform path are `RumcPointDetectionDataset`'s
(`sepia/datasets/rumc_pdl1.py`), and so is the memory strategy (metadata-only
`list_samples`, per-process `ParquetColumnCache`, safe under fork and spawn
workers).

Provenance and counts: the Hugging Face dataset card,
https://huggingface.co/datasets/wearewaiv/endonuke.
"""

import io

import numpy as np
import pyarrow.parquet as pq
from PIL import Image

from sepia.datasets.base import BaseDataset
from sepia.datasets.parquet_cache import CACHE_MAX_BYTES, ParquetColumnCache
from sepia.tasks.point_detection import gaussian_heatmap, pad_points
from sepia.transforms.base import TaskTransform, Transform
from sepia.utils import Path

#: Heatmap channels: stroma (0) and epithelium (1), 0-indexed because a
#: heatmap has no background channel. "other" (2, 0.8% of points) is an
#: ignore region (`ignore_class_indices: [2]` in the reference config,
#: which records the measurement): `gaussian_heatmap` renders no target for
#: it, it is never matched as ground truth, and a prediction on it is
#: suppressed rather than penalised.
NB_CLASSES = 2

#: Peak width in pixels, `hit_radius_px / 3`: the 2.8 um hit radius (the
#: authors' mean nucleus radius) at 0.5 um/px is 5.6 px. Equal to the
#: reference config's `gaussian_sigma_px`; see `rumc_pdl1.GAUSSIAN_SIGMA_PX`.
GAUSSIAN_SIGMA_PX = 1.87

#: Width of the padded GT point arrays; the measured maximum is 329 points
#: per tile, so nothing is truncated.
MAX_POINTS = 512


class EndonukeDataset(BaseDataset):
    """
    EndoNuke nuclei point detection: 3 annotated classes, 2 scored.

    `data_dir` holds one or more `*.parquet` files, one per case.
    `nb_classes`, `gaussian_sigma_px` and `max_points` default (None) to
    the class constants of the same name; `nb_classes` must equal the
    head's. `cache_max_bytes` bounds the per-process `ParquetColumnCache`.
    """

    DATA_KEY = "image"
    MASK_KEY = None
    MASK_SEMANTIC = False
    # Moved with the image by `DenseAugmentation` (see `BaseDataset`).
    HEATMAP_KEY = "heatmap"
    POINTS_KEY = "points_xy"

    NB_CLASSES: int = NB_CLASSES
    GAUSSIAN_SIGMA_PX: float = GAUSSIAN_SIGMA_PX
    MAX_POINTS: int = MAX_POINTS

    def __init__(
        self,
        data_dir: Path,
        nb_classes: int | None = None,
        gaussian_sigma_px: float | None = None,
        max_points: int | None = None,
        initial_transform: Transform | None = None,
        model_transform: Transform | None = None,
        final_transform: TaskTransform | None = None,
        cache_max_bytes: int = CACHE_MAX_BYTES,
    ):
        self.data_dir = Path(data_dir)

        if not self.data_dir.exists():
            raise FileNotFoundError(
                f"Data directory not found: {self.data_dir}."
            )

        if not sorted(self.data_dir.glob("*.parquet")):
            raise FileNotFoundError(
                f"No parquet files found in {self.data_dir}."
            )

        self.nb_classes = (
            self.NB_CLASSES if nb_classes is None else int(nb_classes)
        )
        self.gaussian_sigma_px = (
            self.GAUSSIAN_SIGMA_PX
            if gaussian_sigma_px is None
            else float(gaussian_sigma_px)
        )
        self.max_points = (
            self.MAX_POINTS if max_points is None else int(max_points)
        )

        # (parquet path, row within the file) per tile.
        self._tile_refs: list[tuple[str, int]] = []

        # Per-process LRU of payload columns.
        self._parquet_cache = ParquetColumnCache(
            columns=("image", "points_x", "points_y", "points_class"),
            max_bytes=cache_max_bytes,
            owner=type(self).__name__,
        )

        super().__init__(
            initial_transform=initial_transform,
            model_transform=model_transform,
            final_transform=final_transform,
        )

    def list_samples(self) -> list[dict]:
        """
        Every tile, parquets in file-name order and rows in storage order.

        Metadata columns only. Keys: `sample_id` (the source
        `images/{id}.png` stem), `source_id`, `usage` and `label`
        (= `source_id`). `usage` is EndoNuke's manual case-level split and
        informational: splits come from the manifest, which
        `generate-manifest` re-derives from `source_id`. `PointDetectionTask`
        computes no label statistics, so `label` is a placeholder.
        """
        self._tile_refs = []
        samples = []

        for parquet_path in sorted(self.data_dir.glob("*.parquet")):
            path_str = str(parquet_path)
            table = pq.read_table(
                parquet_path,
                columns=["sample_id", "source_id", "usage"],
            )
            for row_idx, row in enumerate(table.to_pylist()):
                self._tile_refs.append((path_str, row_idx))
                samples.append({
                    "sample_id": row["sample_id"],
                    "source_id": row["source_id"],
                    "usage": row["usage"],
                    "label": row["source_id"],
                })

        return samples

    def load_data(self, idx: int) -> dict:
        """
        Decode tile `idx` and render its point-detection target.

        The tile's parquet is read whole into the LRU cache on its first
        access in the process. Returns `image` (H, W, 3) uint8, `heatmap`
        (nb_classes, H, W) float32 in [0, 1], `points_xy` (max_points, 2)
        float32 and `points_class` (max_points,) int64, both padded with -1,
        and `n_points`, the unpadded rows.
        """
        # `_tile_refs` is filled lazily, and `load_data` can be called
        # without `__getitem__`.
        self._ensure_samples_loaded()

        path_str, row_idx = self._tile_refs[idx]
        images, xs, ys, classes = self._parquet_cache.get(path_str)
        img_bytes = images[row_idx].as_py()
        points_x = xs[row_idx].as_py()
        points_y = ys[row_idx].as_py()
        points_class = classes[row_idx].as_py()
        image = np.array(Image.open(io.BytesIO(img_bytes)).convert("RGB"))

        points_xy = (
            np.stack(
                [
                    np.asarray(points_x, dtype=np.float32),
                    np.asarray(points_y, dtype=np.float32),
                ],
                axis=1,
            )
            if len(points_x)
            else np.zeros((0, 2), dtype=np.float32)
        )
        classes = np.asarray(points_class, dtype=np.int64)

        heatmap = gaussian_heatmap(
            points_xy,
            classes,
            shape=image.shape[:2],
            nb_classes=self.nb_classes,
            sigma=self.gaussian_sigma_px,
        )
        padded_xy, padded_class, n_points = pad_points(
            points_xy, classes, self.max_points
        )

        return {
            "image": image,
            "heatmap": heatmap,
            "points_xy": padded_xy,
            "points_class": padded_class,
            "n_points": n_points,
        }
