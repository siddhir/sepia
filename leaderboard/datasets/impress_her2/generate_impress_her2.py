"""Generation entry point for the IMPRESS HER2 dataset, read by the
`impress_her2_pcr` entry (pathologic complete response). Its `metadata.csv`
carries both label columns, `pcr` and `her2_score`.
"""

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
from loguru import logger
from tqdm import tqdm

from leaderboard.datasets.encoding import png_bytes
from leaderboard.datasets.synthetic import mark_synthetic, synthetic_mode
from sepia.utils import Path

IMPRESS_HER2_SCORES = [0, 1, 2, 3]
TILE_SIZE = 256

# PyArrow schema matching the HuggingFace Image parquet format used on the
# Hub (wearewaiv/impress_her2).
_PARQUET_SCHEMA = pa.schema([
    pa.field(
        "image",
        pa.struct([
            pa.field("bytes", pa.binary()),
            pa.field("path", pa.string()),
        ]),
    ),
    pa.field("her2_score", pa.int32()),
    pa.field("pcr", pa.int32()),
    pa.field("slide_id", pa.string()),
    pa.field("tile_x", pa.int32()),
    pa.field("tile_y", pa.int32()),
])


def step_generate_fake_data(
    data_dir: Path, nb_slides: int = 61, tiles_per_slide: int = 20
):
    """Write seeded 256px PNG tiles per slide, with both her2_score and pcr.

    Include both labels in metadata.csv and preserve three-digit slide IDs.
    """
    mark_synthetic(data_dir)
    rng = np.random.default_rng(42)

    meta_rows = []
    for i in tqdm(
        range(nb_slides), desc="Generating synthetic IMPRESS HER2 slides"
    ):
        slide_id = f"{i:03d}"
        her2_score = i % len(IMPRESS_HER2_SCORES)
        pcr = i % 2

        tile_rows = []
        for t in range(tiles_per_slide):
            img_array = rng.integers(
                0, 256, (TILE_SIZE, TILE_SIZE, 3), dtype=np.uint8
            )
            # Tint by HER2 score for visual differentiation.
            base_color = int(255 * her2_score / len(IMPRESS_HER2_SCORES))
            img_array[:, :, 0] = (
                img_array[:, :, 0] * 0.5 + base_color * 0.5
            ).astype(np.uint8)

            tile_rows.append({
                "image": {"bytes": png_bytes(img_array), "path": ""},
                "her2_score": her2_score,
                "pcr": pcr,
                "slide_id": slide_id,
                "tile_x": t * TILE_SIZE,
                "tile_y": 0,
            })

        table = pa.Table.from_pylist(tile_rows, schema=_PARQUET_SCHEMA)
        pq.write_table(table, data_dir / f"{slide_id}.parquet")

        meta_rows.append({
            "slide_id": slide_id,
            "her2_score": her2_score,
            "pcr": pcr,
            "image_dir": slide_id,
        })

    df = pd.DataFrame(meta_rows)
    df.to_csv(data_dir / "metadata.csv", index=False)
    logger.info(
        "Fake IMPRESS HER2 data generated: "
        f"{nb_slides} slides x {tiles_per_slide} tiles at {data_dir}."
    )


def generate_impress_her2(config: dict | None = None):
    """Prepare IMPRESS HER2 under config["dataset"]["data_dir"].

    Only explicit top-level use_fake: true enables generation, skipped when
    *.parquet exists. Real mode rejects synthetic markers and requires
    parquets, otherwise raising FileNotFoundError with the preparation command.

    Both tasks share the tiles and both metadata labels; warn if metadata.csv is absent.
    """
    logger.info("Generating IMPRESS HER2 dataset.")

    config = config or {}
    data_dir = config.get("dataset", {}).get("data_dir")

    if data_dir is None:
        root = Path(__file__).parent.parent.parent.parent
        data_dir = root / "data" / "out" / "impress_her2" / "dataset"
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
                f"Real IMPRESS HER2 data not found in {data_dir}.\n"
                "Download it first with:\n"
                "  python -m scripts.download.impress_her2 "
                f"download --output-dir {data_dir}"
            )
        if not (data_dir / "metadata.csv").exists():
            logger.warning(
                f"Parquet files found in {data_dir} but no metadata.csv. "
                "Re-run the download command to regenerate it."
            )

    logger.info("IMPRESS HER2 dataset generation finished.")


if __name__ == "__main__":
    generate_impress_her2()
