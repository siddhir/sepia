import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
from loguru import logger

from leaderboard.datasets.encoding import jpeg_bytes
from leaderboard.datasets.synthetic import mark_synthetic, synthetic_mode
from sepia.utils import Path

SCORES = ["0", "1+", "2+", "3+"]
SCANS = ["scan1", "scan2"]
TILE_SIZE = 224

_PARQUET_SCHEMA = pa.schema([
    pa.field(
        "image",
        pa.struct([
            pa.field("bytes", pa.binary()),
            pa.field("path", pa.string()),
        ]),
    ),
    pa.field("tile_id", pa.int64()),
    pa.field("scan", pa.string()),
    pa.field("slide_id", pa.string()),
    pa.field("her2_score", pa.string()),
])


def step_generate_fake_data(
    data_dir: Path, nb_slides: int = 8, tiles_per_slide: int = 9
) -> None:
    """Write seeded 224px tiles per slide and scanner, and metadata.csv."""
    mark_synthetic(data_dir)
    rng = np.random.default_rng(42)
    meta_rows = []
    for i in range(nb_slides):
        slide_id = f"a{i + 1:07x}"
        score = SCORES[i % len(SCORES)]
        rows = [
            {
                "image": {
                    "bytes": jpeg_bytes(
                        rng.integers(
                            0, 256, (TILE_SIZE, TILE_SIZE, 3), dtype=np.uint8
                        ),
                        quality=75,
                    ),
                    "path": "",
                },
                "tile_id": tile_id,
                "scan": scan,
                "slide_id": slide_id,
                "her2_score": score,
            }
            for scan in SCANS
            for tile_id in range(tiles_per_slide)
        ]
        pq.write_table(
            pa.Table.from_pylist(rows, schema=_PARQUET_SCHEMA),
            data_dir / f"{slide_id}.parquet",
        )
        meta_rows.append({
            "slide_id": slide_id,
            "her2_score": score,
            "image_dir": slide_id,
        })
    pd.DataFrame(meta_rows).to_csv(data_dir / "metadata.csv", index=False)
    logger.info(f"Fake TUM-HER2-TwoScans data generated at {data_dir}.")


def generate_her2_scanner(config: dict | None = None) -> None:
    """Prepare TUM-HER2-TwoScans under config["dataset"]["data_dir"].

    Only explicit top-level use_fake: true generates data, skipped when
    *.parquet exists. Real mode requires the downloaded parquets.
    """
    config = config or {}
    data_dir = Path(config["dataset"]["data_dir"])
    if synthetic_mode(config, data_dir):
        if not any(data_dir.glob("*.parquet")):
            step_generate_fake_data(data_dir)
    elif not any(data_dir.glob("*.parquet")):
        raise FileNotFoundError(
            f"Real TUM-HER2-TwoScans data not found in {data_dir}.\n"
            "Download it first with:\n"
            "  python -m scripts.download.her2_scanner_tiles download "
            f"--output-dir {data_dir}"
        )
