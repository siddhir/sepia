import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
from loguru import logger
from tqdm import tqdm

from leaderboard.datasets.encoding import png_bytes
from leaderboard.datasets.synthetic import mark_synthetic, synthetic_mode
from sepia.utils import Path

TILE_SIZE = 256

# Zero-inflated TPS values, mirroring the real cohort's shape (a large
# spike at 0, then a spread across 1-100). Length also fixes the default
# `nb_slides` below and the committed fake manifest in
# data/in/fake/msk_lung_pdl1/splits.json -- keep the three in step.
FAKE_TPS = [
    0.0,
    0.0,
    0.0,
    0.0,
    0.0,
    0.0,
    0.0,
    0.0,
    2.0,
    5.0,
    10.0,
    20.0,
    30.0,
    40.0,
    45.0,
    48.0,
    50.0,
    60.0,
    70.0,
    75.0,
    80.0,
    90.0,
    95.0,
    100.0,
]

# PyArrow schema matching the HuggingFace Image parquet format published
# at wearewaiv/msk_lung_pdl1.
_PARQUET_SCHEMA = pa.schema([
    pa.field(
        "image",
        pa.struct([
            pa.field("bytes", pa.binary()),
            pa.field("path", pa.string()),
        ]),
    ),
    pa.field("tps", pa.float32()),
    pa.field("slide_id", pa.string()),
    pa.field("tile_x", pa.int32()),
    pa.field("tile_y", pa.int32()),
])


def step_generate_fake_data(
    data_dir: Path,
    nb_slides: int = len(FAKE_TPS),
    tiles_per_slide: int = 20,
):
    """Write seeded 256px PNG tiles per slide with TPS metadata.csv.

    Cap nb_slides at len(FAKE_TPS); keep IDs and values aligned with the fake manifest.
    """
    mark_synthetic(data_dir)

    nb_slides = min(nb_slides, len(FAKE_TPS))
    rng = np.random.default_rng(42)

    meta_rows = []
    for i in tqdm(
        range(nb_slides), desc="Generating synthetic MSK Lung PD-L1 slides"
    ):
        slide_id = f"{i:03d}"
        tps = FAKE_TPS[i]

        tile_rows = []
        for t in range(tiles_per_slide):
            img_array = rng.integers(
                0, 256, (TILE_SIZE, TILE_SIZE, 3), dtype=np.uint8
            )
            # Tint by TPS to avoid degenerate synthetic ranking targets.
            img_array[:, :, 0] = (
                img_array[:, :, 0] * 0.5 + (tps / 100.0) * 255 * 0.5
            ).astype(np.uint8)

            tile_rows.append({
                "image": {"bytes": png_bytes(img_array), "path": ""},
                "tps": tps,
                "slide_id": slide_id,
                "tile_x": t % 5,
                "tile_y": t // 5,
            })

        table = pa.Table.from_pylist(tile_rows, schema=_PARQUET_SCHEMA)
        pq.write_table(table, data_dir / f"{slide_id}.parquet")

        meta_rows.append({
            "slide_id": slide_id,
            "image_dir": slide_id,
            "tps": tps,
        })

    df = pd.DataFrame(meta_rows)
    df.to_csv(data_dir / "metadata.csv", index=False)
    logger.info(
        "Fake MSK Lung PD-L1 data generated: "
        f"{nb_slides} slides x {tiles_per_slide} tiles at {data_dir}."
    )


def generate_msk_lung_pdl1(config: dict | None = None):
    """Prepare MSK Lung PD-L1 under config["dataset"]["data_dir"].

    Only explicit top-level use_fake: true enables generation, skipped when
    *.parquet exists. Real mode rejects synthetic markers and requires
    parquets, otherwise raising FileNotFoundError with the preparation command.

    Warn if real parquets lack metadata.csv.
    """
    logger.info("Generating MSK Lung PD-L1 dataset.")

    config = config or {}
    data_dir = config.get("dataset", {}).get("data_dir")

    if data_dir is None:
        root = Path(__file__).parent.parent.parent.parent
        data_dir = root / "data" / "out" / "msk_lung_pdl1" / "dataset"
        data_dir.mkdir(parents=True, exist_ok=True)
    else:
        data_dir = Path(data_dir)

    use_fake: bool = synthetic_mode(config, data_dir)
    logger.info(f"data_dir: {data_dir}, use_fake: {use_fake}.")

    if use_fake:
        if not any(data_dir.glob("*.parquet")):
            step_generate_fake_data(data_dir)
    else:
        if not any(data_dir.glob("*.parquet")):
            raise FileNotFoundError(
                f"Real MSK Lung PD-L1 data not found in {data_dir}.\n"
                "Download it first with:\n"
                "  python -m scripts.download.msk_lung_pdl1 download "
                f"--output-dir {data_dir}"
            )
        if not (data_dir / "metadata.csv").exists():
            logger.warning(
                f"Parquet files found in {data_dir} but no metadata.csv. "
                "Re-run the download command to regenerate it."
            )

    logger.info("MSK Lung PD-L1 dataset generation finished.")


if __name__ == "__main__":
    generate_msk_lung_pdl1()
