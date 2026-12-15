"""
Pan-tumour CD3+ T-lymphocyte point detection on IHC (Wilm et al. 2023).

One parquet per ROI in the `wearewaiv/pan_tumor_tlymph` Hub mirror, one
row per 256x256 tile at the native 0.23 um/px (64 per ROI):

- `image`: HF image struct `{"bytes", "path"}`, JPEG RGB tile.
- `points_x`, `points_y`: `list<float32>`, cell centres in the tile's pixel
  frame (the release's ~25 px boxes reduced to their centres).
- `points_class`: `list<int32>`, 0 CD3+ immune cell, 1 tumour cell,
  2 other cell, 3 `diverse` (consensus ROIs only; stored, never scored,
  see `CLASS_NAMES`).
- `sample_id` (`{source_id}_{tile_x:05d}_{tile_y:05d}`), `source_id` (the
  ROI, e.g. `HNSCC_02`), `indication` (`HNSCC`, `NSCLC`, `TNBC`, `GC`),
  `annotation_source` (`"consensus"` or `"single"`).
- `usage`: resolved at preprocessing from annotation provenance (the 20
  consensus ROIs are test; the 72 single-annotated ROIs are split into
  train and val by indication, at ROI level), so label quality rises from
  train to test; `generate-manifest` aggregates it into the manifest the
  run reads.

Target layout, transform path and memory strategy:
`RumcPointDetectionDataset` (`sepia/datasets/rumc_pdl1.py`).

Provenance, counts and the split rationale: the Hugging Face dataset card,
https://huggingface.co/datasets/wearewaiv/pan_tumor_tlymph.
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

#: The scored classes, in `points_class` order; they mirror the config's
#: `task.class_names`, which names the metric keys. The parquet also
#: stores `diverse` (3, consensus ROIs only, the preprocessing script's
#: fourth `CLASS_NAMES` entry): never scored and never a head channel
#: (`ignore_class_indices: [3]` in the reference config).
CLASS_NAMES = ["cd3_immune_cell", "tumor_cell", "other_cell"]

#: The three annotated cell types; `diverse` gets no channel.
NB_CLASSES = 3

#: Peak width in pixels, `hit_radius_px / 3`: a 4 um radius at 0.23 um/px
#: is 17.4 px. See `rumc_pdl1.GAUSSIAN_SIGMA_PX` for the consistency rule.
GAUSSIAN_SIGMA_PX = 5.8

#: Width of the padded GT point arrays; the measured maximum is 53 points
#: per tile, so nothing is truncated.
MAX_POINTS = 128


class PanTumorTlymphDataset(BaseDataset):
    """
    Pan-tumour CD3+ T-lymphocyte point detection: 92 ROIs, 3 classes.

    `data_dir` holds one or more `*.parquet` files, one per ROI.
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

        Metadata columns only. Keys: `sample_id`, `source_id`,
        `indication`, `annotation_source`, `usage` (the preprocessing
        script's `_resolve_usage_by_roi`) and `label` (= `source_id`, a
        placeholder: `PointDetectionTask` computes no label statistics).
        """
        self._tile_refs = []
        samples = []

        for parquet_path in sorted(self.data_dir.glob("*.parquet")):
            path_str = str(parquet_path)
            table = pq.read_table(
                parquet_path,
                columns=[
                    "sample_id",
                    "source_id",
                    "indication",
                    "usage",
                    "annotation_source",
                ],
            )
            for row_idx, row in enumerate(table.to_pylist()):
                self._tile_refs.append((path_str, row_idx))
                samples.append({
                    "sample_id": row["sample_id"],
                    "source_id": row["source_id"],
                    "indication": row["indication"],
                    "annotation_source": row["annotation_source"],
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
        and `n_points`, the unpadded rows. `diverse` points render no
        heatmap target but stay in `points_class`.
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
