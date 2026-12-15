"""
RUMC point detection: PD-L1 tumour cells (3 classes) and, through
`rumc_nuclei`, nuclei (1 class), from the IGNITE release.

One parquet per patient in the `wearewaiv/rumc_pdl1` Hub mirror, one row
per 256x256 tile of PD-L1 IHC:

- `image`: HF image struct `{"bytes", "path"}`, JPEG RGB tile.
- `points_x`, `points_y`: `list<float32>`, cell centres in the tile's pixel
  frame (RUMC's 16x16 marker boxes reduced to their centres).
- `points_class`: `list<int32>`, 0-indexed (`NB_CLASSES` below; all 0 in
  `rumc_nuclei`).
- `sample_id`, `source_id` (the ROI), `usage`, `patient_id`.

The point-detection target layout, shared by `EndonukeDataset`,
`PanTumorTlymphDataset` and `PathereaDataset`:

- The heatmap is rendered from the points at load time by
  `gaussian_heatmap`, so `gaussian_sigma_px` stays a config value.
- `MASK_KEY` is None: `Scale`, in every segmentation-style final
  transform, casts the mask slot to int64 and would truncate the float
  heatmap. The initial, model and final transforms touch the image only;
  the heatmap and the points stay at native tile resolution under
  `HEATMAP_KEY`/`POINTS_KEY`, which the augmentation moves with the image
  (`sepia/tasks/point_detection.py`).
- The points are emitted twice, as the heatmap (the training target) and
  as `-1`-padded coordinate arrays (what `postprocess` matches against):
  peak decoding cannot recover annotations closer than the NMS window.
- Memory: sample indexing is metadata only (`list_samples` reads the
  metadata columns, no tile bytes for the ~19k tiles here); `load_data`
  reads a tile's parquet whole into a per-process `ParquetColumnCache`.
  Spawned (pickled) workers receive an empty cache; forked workers clear
  inherited entries on their first read (the PID check in
  `ParquetColumnCache.get`).

Provenance and counts: the Hugging Face dataset card,
https://huggingface.co/datasets/wearewaiv/rumc_pdl1.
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

#: 0 = PD-L1-negative tumour cell, 1 = PD-L1-positive tumour cell,
#: 2 = non-tumour cell. All three are kept: RUMC's own detector is trained
#: and scored on all three, so dropping the non-tumour class would make
#: results incomparable to their published baselines.
NB_CLASSES = 3

#: Peak width in pixels, `hit_radius_px / 3`, so the Gaussian's ~3-sigma
#: support matches the task's matching tolerance: a 10 um radius at the
#: measured 0.478 um/px is 20.9 px. Every point-detection entry follows
#: this rule, and its dataset config keeps `gaussian_sigma_px` consistent
#: with the task's `hit_radius_um`/`mpp`; nothing checks it at run time,
#: since the dataset and the task are built independently.
GAUSSIAN_SIGMA_PX = 7.0

#: Width of the padded GT point arrays; the measured maximum is 296 points
#: per tile. `pad_points` drops points past the width without a warning.
MAX_POINTS = 512


class RumcPointDetectionDataset(BaseDataset):
    """
    The parquet reader of RUMC's two point-detection cohorts.

    `rumc_pdl1` and `rumc_nuclei` share the schema, the preprocessing
    script and the task, and differ in class count, Gaussian width and ROI
    set, so each subclass only sets the class constants. `data_dir` holds
    one or more `*.parquet` files, one per patient. `nb_classes`,
    `gaussian_sigma_px` and `max_points` default (None) to the subclass's
    constants; `nb_classes` must equal the head's. `cache_max_bytes` bounds
    the per-process `ParquetColumnCache`.
    """

    DATA_KEY = "image"
    MASK_KEY = None
    MASK_SEMANTIC = False
    # Moved with the image by `DenseAugmentation` (see `BaseDataset`).
    HEATMAP_KEY = "heatmap"
    POINTS_KEY = "points_xy"

    #: Overridden by each cohort's subclass.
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

        Metadata columns only. Keys: `sample_id`
        (`{roi_name}_{tile_x:05d}_{tile_y:05d}`), `source_id`, `patient_id`,
        `usage` (the preprocessing script's `_resolve_usage_by_patient`,
        which `generate-manifest` aggregates into the manifest) and `label`
        (= `patient_id`, a placeholder: `PointDetectionTask` computes no
        label statistics).
        """
        self._tile_refs = []
        samples = []

        for parquet_path in sorted(self.data_dir.glob("*.parquet")):
            path_str = str(parquet_path)
            table = pq.read_table(
                parquet_path,
                columns=["sample_id", "source_id", "usage", "patient_id"],
            )
            for row_idx, row in enumerate(table.to_pylist()):
                self._tile_refs.append((path_str, row_idx))
                samples.append({
                    "sample_id": row["sample_id"],
                    "source_id": row["source_id"],
                    "patient_id": row["patient_id"],
                    "usage": row["usage"],
                    "label": row["patient_id"],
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


class RumcPdl1Dataset(RumcPointDetectionDataset):
    """
    RUMC PD-L1 tumour-cell detection: 344 ROIs, 75 patients, 3 classes.

    0 PD-L1-negative tumour cell, 1 PD-L1-positive tumour cell,
    2 non-tumour cell.
    """

    NB_CLASSES = NB_CLASSES
    GAUSSIAN_SIGMA_PX = GAUSSIAN_SIGMA_PX
    MAX_POINTS = MAX_POINTS
