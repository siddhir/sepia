import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
from loguru import logger
from tqdm import tqdm

from leaderboard.datasets.encoding import png_bytes
from leaderboard.datasets.synthetic import mark_synthetic, synthetic_mode
from sepia.utils import Path

HER2MATCH_SCORES = [0, 1, 2, 3]
TILE_SIZE = 256

# PyArrow schema matching the HuggingFace Image parquet format used on the Hub.
_PARQUET_SCHEMA = pa.schema([
    pa.field(
        "image",
        pa.struct([
            pa.field("bytes", pa.binary()),
            pa.field("path", pa.string()),
        ]),
    ),
    pa.field("her2_score", pa.int32()),
    pa.field("slide_id", pa.string()),
    pa.field("tile_x", pa.int32()),
    pa.field("tile_y", pa.int32()),
])


def step_generate_fake_data(
    data_dir: Path, nb_slides: int = 17, tiles_per_slide: int = 50
):
    """Write seeded 256px PNG tiles per slide and HER2-score metadata.csv.

    Slide IDs are three-digit strings; parquet image structs match the Hub.
    """
    mark_synthetic(data_dir)
    rng = np.random.default_rng(42)

    meta_rows = []
    for i in tqdm(
        range(nb_slides), desc="Generating synthetic HER2Match slides"
    ):
        slide_id = f"{i:03d}"
        her2_score = i % len(HER2MATCH_SCORES)

        tile_rows = []
        for t in range(tiles_per_slide):
            img_array = rng.integers(
                0, 256, (TILE_SIZE, TILE_SIZE, 3), dtype=np.uint8
            )
            # Tint by HER2 score for visual differentiation.
            base_color = int(255 * her2_score / len(HER2MATCH_SCORES))
            img_array[:, :, 0] = (
                img_array[:, :, 0] * 0.5 + base_color * 0.5
            ).astype(np.uint8)

            tile_rows.append({
                "image": {"bytes": png_bytes(img_array), "path": ""},
                "her2_score": her2_score,
                "slide_id": slide_id,
                "tile_x": t * TILE_SIZE,
                "tile_y": 0,
            })

        table = pa.Table.from_pylist(tile_rows, schema=_PARQUET_SCHEMA)
        pq.write_table(table, data_dir / f"{slide_id}.parquet")

        meta_rows.append({
            "slide_id": slide_id,
            "her2_score": her2_score,
            "image_dir": slide_id,
        })

    df = pd.DataFrame(meta_rows)
    df.to_csv(data_dir / "metadata.csv", index=False)
    logger.info(
        "Fake HER2Match data generated: "
        f"{nb_slides} slides x {tiles_per_slide} tiles at {data_dir}."
    )


def generate_her2match(config: dict | None = None):
    """Prepare HER2Match under config["dataset"]["data_dir"].

    Only explicit top-level use_fake: true enables generation, skipped when
    *.parquet exists. Real mode rejects synthetic markers and requires
    parquets, otherwise raising FileNotFoundError with the preparation command.

    Warn if real parquets lack metadata.csv.
    """
    logger.info("Generating HER2Match dataset.")

    config = config or {}
    data_dir = config.get("dataset", {}).get("data_dir")

    if data_dir is None:
        root = Path(__file__).parent.parent.parent.parent
        data_dir = root / "data" / "out" / "her2match" / "dataset"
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
                f"Real HER2Match data not found in {data_dir}.\n"
                "Download it first with:\n"
                "  python -m scripts.download.her2match download "
                f"--output-dir {data_dir}"
            )
        if not (data_dir / "metadata.csv").exists():
            logger.warning(
                f"Parquet files found in {data_dir} but no metadata.csv. "
                "Re-run the download command to regenerate it."
            )

    logger.info("HER2Match dataset generation finished.")


if __name__ == "__main__":
    generate_her2match()
