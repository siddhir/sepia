"""Generate EndoNuke's per-case point-detection parquets.

The seven-column schema matches the published Hub parquets.
Tiles are 200x200 at 100x100um; classes are 0=stroma, 1=epithelium,
2=other, with no background heatmap channel. See sepia/datasets/endonuke.py.
"""

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
from loguru import logger

from leaderboard.datasets.encoding import jpeg_bytes
from leaderboard.datasets.synthetic import mark_synthetic, synthetic_mode
from sepia.datasets.endonuke import NB_CLASSES
from sepia.utils import Path

TILE_SIZE = 200

# Keep cases in a single split, as the manual real partition requires.
# Eight-case fake cycle: five train, one val, two test.
_FAKE_USAGE_CYCLE = (
    "train",
    "train",
    "train",
    "train",
    "train",
    "val",
    "test",
    "test",
)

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
    pa.field("sample_id", pa.string()),
    pa.field("source_id", pa.string()),
    pa.field("usage", pa.string()),
])


def _step_generate_fake_data(
    data_dir: Path, nb_cases: int = 8, tiles_per_case: int = 3
) -> None:
    """Write 200px tiles with all three point classes in one parquet per case.

    Separate points so peak-NMS and per-class calibration retain real targets.
    """
    mark_synthetic(data_dir)
    rng = np.random.default_rng(42)

    for i in range(nb_cases):
        source_id = f"{i:03d}"
        usage = _FAKE_USAGE_CYCLE[i % len(_FAKE_USAGE_CYCLE)]

        rows = []
        for t in range(tiles_per_case):
            image = rng.integers(
                0, 256, (TILE_SIZE, TILE_SIZE, 3), dtype=np.uint8
            )

            # Keep all zero-indexed classes separated for peak-NMS/calibration.
            points_x, points_y, points_class = [], [], []
            for class_id in range(NB_CLASSES):
                points_x.append(float(30 + class_id * 50))
                points_y.append(float(30 + class_id * 50))
                points_class.append(class_id)

            rows.append({
                "image": {"bytes": jpeg_bytes(image, quality=95), "path": ""},
                "points_x": points_x,
                "points_y": points_y,
                "points_class": points_class,
                "sample_id": f"{source_id}_{t:05d}",
                "source_id": source_id,
                "usage": usage,
            })

        pq.write_table(
            pa.Table.from_pylist(rows, schema=_PARQUET_SCHEMA),
            data_dir / f"{source_id}.parquet",
        )

    logger.info(
        f"Fake EndoNuke data generated: {nb_cases} cases x {tiles_per_case} "
        f"tiles at {data_dir}."
    )


def generate_endonuke(config: dict | None = None) -> None:
    """Prepare EndoNuke under config["dataset"]["data_dir"].

    Only explicit top-level use_fake: true enables generation, skipped when
    *.parquet exists. Real mode rejects synthetic markers and requires
    parquets, otherwise raising FileNotFoundError with the preparation command.

    Downloaded or preprocessed per-case parquets work. Splits come from
    the splits_provider manifest, never metadata.csv.
    """
    logger.info("Generating EndoNuke dataset.")
    config = config or {}
    data_dir = config.get("dataset", {}).get("data_dir")

    if data_dir is None:
        root = Path(__file__).parent.parent.parent.parent
        data_dir = root / "data" / "out" / "datasets" / "endonuke"
    data_dir = Path(data_dir)

    use_fake: bool = synthetic_mode(config, data_dir)
    logger.info(f"data_dir: {data_dir}, use_fake: {use_fake}.")

    if use_fake:
        if not any(data_dir.glob("*.parquet")):
            _step_generate_fake_data(data_dir)
    elif not any(data_dir.glob("*.parquet")):
        raise FileNotFoundError(
            f"Real EndoNuke data not found in {data_dir}.\n"
            "Download it first with:\n"
            "  python -m scripts.download.endonuke download "
            f"--output-dir {data_dir} --repo-id wearewaiv/endonuke"
        )

    logger.info("EndoNuke dataset generation finished.")


if __name__ == "__main__":
    generate_endonuke()
