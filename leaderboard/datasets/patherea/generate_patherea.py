import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
from loguru import logger

from leaderboard.datasets.encoding import png_bytes
from leaderboard.datasets.synthetic import mark_synthetic, synthetic_mode
from sepia.utils import Path

#: The real patches' size: its config refuses a smaller one.
TILE_SIZE = 224

#: 0 = Ki-67+ tumour cell, 1 = Ki-67- tumour cell, 2 = other cell.
NB_CLASSES = 3

#: What the published parquets at `wearewaiv/patherea` carry.
_PARQUET_SCHEMA = pa.schema([
    pa.field(
        "image",
        pa.struct([
            pa.field("bytes", pa.binary()),
            pa.field("path", pa.string()),
        ]),
    ),
    pa.field("points_x", pa.list_(pa.float32())),
    pa.field("points_y", pa.list_(pa.float32())),
    pa.field("points_class", pa.list_(pa.int32())),
    pa.field("points_class_fine", pa.list_(pa.int32())),
    pa.field("p2_points_x", pa.list_(pa.float32())),
    pa.field("p2_points_y", pa.list_(pa.float32())),
    pa.field("p2_points_class", pa.list_(pa.int32())),
    pa.field("has_p2", pa.bool_()),
    pa.field("sample_id", pa.string()),
    pa.field("source_id", pa.string()),
    pa.field("subset", pa.string()),
    pa.field("case_id", pa.string()),
    pa.field("region", pa.int32()),
    pa.field("patch", pa.int32()),
    pa.field("image_name", pa.string()),
    pa.field("official_test_fold", pa.int32()),
    pa.field("usage", pa.string()),
    pa.field("annotator", pa.string()),
])

#: One parquet per synthetic case, matching the real sharding; the real
#: split axis in miniature (test = official fold 1, val carved by case)
#: and all three subsets, so a stratification check has something to see.
_CASE_SPEC = [
    # (subset, case_id, usage, official_test_fold, annotator)
    ("Breast", "case_0001", "train", 2, "P1"),
    ("Breast", "case_0002", "test", 1, "P1"),
    ("LNET", "case_0001", "val", 3, "single"),
    ("GNET", "case_0001", "train", 2, "single"),
]

_PATCHES_PER_CASE = 3


def _step_generate_fake_data(data_dir: Path) -> None:
    """
    Generate synthetic Patherea parquets for local testing.

    One parquet per synthetic case, `_PATCHES_PER_CASE` patches each.
    Every patch carries one point per class, far enough apart that
    peak-detection NMS cannot merge them, so a contract test can assert
    an exact round-trip. Breast patches also carry P2 points.
    """
    mark_synthetic(data_dir)
    rng = np.random.default_rng(42)
    for subset, case_id, usage, fold, annotator in _CASE_SPEC:
        records = []
        for patch_idx in range(_PATCHES_PER_CASE):
            image = rng.integers(
                0, 256, (TILE_SIZE, TILE_SIZE, 3), dtype=np.uint8
            )
            xs, ys, classes = [], [], []
            for k in range(NB_CLASSES):
                xs.append(float(8 + 16 * k))
                ys.append(float(8 + 16 * ((k + patch_idx) % 3)))
                classes.append(k)

            stem = f"{case_id}_region_0_patch_{patch_idx}_O"
            has_p2 = subset == "Breast"
            records.append({
                "image": {"bytes": png_bytes(image), "path": f"{stem}.png"},
                "points_x": xs,
                "points_y": ys,
                "points_class": classes,
                "points_class_fine": classes,
                "p2_points_x": xs if has_p2 else [],
                "p2_points_y": ys if has_p2 else [],
                "p2_points_class": classes if has_p2 else [],
                "has_p2": has_p2,
                "sample_id": f"{subset}__{stem}",
                "source_id": f"{subset}_{case_id}",
                "subset": subset,
                "case_id": case_id,
                "region": 0,
                "patch": patch_idx,
                "image_name": stem,
                "official_test_fold": fold,
                "usage": usage,
                "annotator": annotator,
            })
        pq.write_table(
            pa.Table.from_pylist(records, schema=_PARQUET_SCHEMA),
            data_dir / f"{subset}_{case_id}.parquet",
        )
    logger.info(
        f"Fake patherea data generated: {len(_CASE_SPEC)} cases x "
        f"{_PATCHES_PER_CASE} patches at {data_dir}."
    )


def generate_patherea(config: dict | None = None) -> None:
    r"""
    Entry point for generating the patherea dataset.

    * `use_fake=True` -- synthetic patches and points, one parquet per
      synthetic case; no network. Idempotent.
    * `use_fake=False` -- the real parquets must already be there:

          python -m scripts.download.patherea download \\
              --output-dir <data_dir> --repo-id wearewaiv/patherea

      otherwise a `FileNotFoundError` with that command is raised.
    """
    logger.info("Generating patherea dataset.")
    config = config or {}
    data_dir = config.get("dataset", {}).get("data_dir")
    if data_dir is None:
        root = Path(__file__).parent.parent.parent.parent
        data_dir = root / "data" / "out" / "datasets" / "patherea"
    data_dir = Path(data_dir)
    use_fake: bool = synthetic_mode(config, data_dir)
    logger.info(f"data_dir: {data_dir}, use_fake: {use_fake}.")
    if use_fake:
        if not any(data_dir.glob("*.parquet")):
            _step_generate_fake_data(data_dir)
    elif not any(data_dir.glob("*.parquet")):
        raise FileNotFoundError(
            f"Real patherea data not found in {data_dir}.\n"
            "Download it first with:\n"
            "  python -m scripts.download.patherea download "
            f"--output-dir {data_dir} --repo-id wearewaiv/patherea"
        )
    logger.info("patherea dataset generation finished.")


if __name__ == "__main__":
    generate_patherea()
