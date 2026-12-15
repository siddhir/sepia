"""
Patherea: Ki-67 IHC cell detection and classification (Štepec et al.).

One parquet per (subset, case) in the `wearewaiv/patherea` Hub mirror,
one row per 224x224 patch at native resolution (nominally 0.23 um/px):

- `image`: HF image struct `{"bytes", "path"}`, the release's PNG.
- `points_x`, `points_y`: `list<float32>`, cell centres in the patch's
  pixel frame.
- `points_class`: `list<int32>`, 0 Ki-67+ tumour cell, 1 Ki-67- tumour
  cell, 2 other cell (`CLASS_NAMES`).
- Not read here: `points_class_fine` (the release's five-way label) and
  `p2_points_*`/`has_p2` (a second pathologist's points on the breast
  patches, the human-agreement ceiling).
- `sample_id` (`{subset}__{patch stem}`), `source_id`
  (`{subset}_{case_id}`), `subset` (`Breast`, `LNET`, `GNET`), `case_id`,
  `annotator` (`"P1"` on breast, `"single"` on the NET subsets),
  `official_test_fold` (the release fold in which the patch is test).
- `usage`: resolved at preprocessing (the release's fold 1 is test,
  validation is carved per subset at case level).

Target layout, transform path and memory strategy:
`RumcPointDetectionDataset` (`sepia/datasets/rumc_pdl1.py`).

Provenance, licence and counts: the Hugging Face dataset card,
https://huggingface.co/datasets/wearewaiv/patherea.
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

#: Class index -> name, in `points_class` order; mirrors `task.class_names`
#: in the dataset config and `CLASS_NAMES` in the preprocessing script.
CLASS_NAMES = ["tumor_positive", "tumor_negative", "other"]

NB_CLASSES = 3

#: Peak width in pixels, `hit_radius_px / 3`: the authors' 16 px radius.
#: See `rumc_pdl1.GAUSSIAN_SIGMA_PX` for the consistency rule.
GAUSSIAN_SIGMA_PX = 16 / 3

#: Width of the padded GT point arrays. `preprocess` refuses a patch with
#: more points, so nothing is truncated.
MAX_POINTS = 256

_METADATA_COLUMNS = [
    "sample_id",
    "source_id",
    "subset",
    "case_id",
    "usage",
    "annotator",
    "official_test_fold",
]


class PathereaDataset(BaseDataset):
    """
    Patherea Ki-67 cell detection: 69 cases, 3 classes.

    `data_dir` holds one or more `*.parquet` files, one per case.
    `nb_classes`, `gaussian_sigma_px` and `max_points` default (None) to
    the class constants of the same name; `nb_classes` must equal the
    head's. `cache_max_bytes` bounds the per-process `ParquetColumnCache`.
    """

    DATA_KEY = "image"
    MASK_KEY = None
    MASK_SEMANTIC = False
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
        # (parquet path, row within the file) per patch.
        self._tile_refs: list[tuple[str, int]] = []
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
        Every patch, parquets in file-name order and rows in storage order.

        Metadata columns only: the `_METADATA_COLUMNS` and `label`
        (= `source_id`, a placeholder: there is no patch-level class).
        """
        self._tile_refs = []
        samples = []
        for parquet_path in sorted(self.data_dir.glob("*.parquet")):
            path_str = str(parquet_path)
            table = pq.read_table(parquet_path, columns=_METADATA_COLUMNS)
            for row_idx, row in enumerate(table.to_pylist()):
                self._tile_refs.append((path_str, row_idx))
                samples.append({**row, "label": row["source_id"]})
        return samples

    def load_data(self, idx: int) -> dict:
        """
        Decode patch `idx` and render its point-detection target.

        Returns `image` (H, W, 3) uint8, `heatmap` (nb_classes, H, W)
        float32, `points_xy` (max_points, 2) float32 and `points_class`
        (max_points,) int64, both padded with -1, and `n_points`.
        """
        self._ensure_samples_loaded()
        path_str, row_idx = self._tile_refs[idx]
        images, xs, ys, classes = self._parquet_cache.get(path_str)
        image = np.array(
            Image.open(io.BytesIO(images[row_idx].as_py())).convert("RGB")
        )
        points_x = xs[row_idx].as_py()
        points_y = ys[row_idx].as_py()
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
        point_classes = np.asarray(classes[row_idx].as_py(), dtype=np.int64)
        heatmap = gaussian_heatmap(
            points_xy,
            point_classes,
            shape=image.shape[:2],
            nb_classes=self.nb_classes,
            sigma=self.gaussian_sigma_px,
        )
        padded_xy, padded_class, n_points = pad_points(
            points_xy, point_classes, self.max_points
        )
        return {
            "image": image,
            "heatmap": heatmap,
            "points_xy": padded_xy,
            "points_class": padded_class,
            "n_points": n_points,
        }
