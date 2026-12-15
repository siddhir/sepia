import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
from loguru import logger
from tqdm import tqdm

from leaderboard.datasets.encoding import png_bytes
from leaderboard.datasets.synthetic import mark_synthetic, synthetic_mode
from sepia.utils import Path

CISH_MARKERS = ["CD44", "ECAD", "VIMENTIN"]
CISH_TISSUE_TYPES = ["Cancer"]
TILE_SIZE = 256

# PyArrow schema matching the published Hub parquets (wearewaiv/cish).
_PARQUET_SCHEMA = pa.schema([
    pa.field(
        "image",
        pa.struct([
            pa.field("bytes", pa.binary()),
            pa.field("path", pa.string()),
        ]),
    ),
    pa.field(
        "mask",
        pa.struct([
            pa.field("bytes", pa.binary()),
            pa.field("path", pa.string()),
        ]),
    ),
    pa.field("image_id", pa.string()),
    pa.field("patient_id", pa.string()),
    pa.field("tma_id", pa.string()),
    pa.field("marker", pa.string()),
    pa.field("tissue_type", pa.string()),
    pa.field("tile_x", pa.int32()),
    pa.field("tile_y", pa.int32()),
])


def step_generate_fake_data(
    data_dir: Path,
    nb_patients: int = 94,
    tiles_per_patient: int = 10,
):
    """Write seeded 256px PNG image/binary-mask tiles per patient, plus metadata.

    Preserve patient/TMA/image IDs, marker, tissue and tile coordinates.
    """
    mark_synthetic(data_dir)
    rng = np.random.default_rng(42)

    metadata_rows = []
    for i in tqdm(
        range(nb_patients), desc="Generating synthetic CISH patients"
    ):
        patient_id = f"P{i:03d}"
        marker = CISH_MARKERS[i % len(CISH_MARKERS)]
        tissue_type = CISH_TISSUE_TYPES[0]
        tma_id = f"{patient_id}-{i % 4 + 1}"
        image_id = f"{marker}_{tma_id}"

        tile_rows = []
        for t in range(tiles_per_patient):
            img_array = rng.integers(
                0, 256, (TILE_SIZE, TILE_SIZE, 3), dtype=np.uint8
            )
            mask_array = (
                rng.integers(0, 2, (TILE_SIZE, TILE_SIZE), dtype=np.uint8) * 255
            )

            tile_x = (t % 5) * TILE_SIZE
            tile_y = (t // 5) * TILE_SIZE

            tile_rows.append({
                "image": {"bytes": png_bytes(img_array), "path": ""},
                "mask": {"bytes": png_bytes(mask_array), "path": ""},
                "image_id": image_id,
                "patient_id": patient_id,
                "tma_id": tma_id,
                "marker": marker,
                "tissue_type": tissue_type,
                "tile_x": tile_x,
                "tile_y": tile_y,
            })

        table = pa.Table.from_pylist(tile_rows, schema=_PARQUET_SCHEMA)
        pq.write_table(table, data_dir / f"{patient_id}.parquet")

        metadata_rows.append({
            "patient_id": patient_id,
            "marker": marker,
            "tissue_type": tissue_type,
            "image_id": image_id,
            "tma_id": tma_id,
        })

    pd.DataFrame(metadata_rows).to_csv(data_dir / "metadata.csv", index=False)
    logger.info(
        "Fake CISH data generated: "
        f"{nb_patients} patients × {tiles_per_patient} tiles at {data_dir}."
    )


def generate_cish(config: dict | None = None):
    """Prepare CISH under config["dataset"]["data_dir"].

    Only explicit top-level use_fake: true enables generation, skipped when
    *.parquet exists. Real mode rejects synthetic markers and requires
    parquets, otherwise raising FileNotFoundError with the preparation command.

    The split manifest ships with the repository (data/in/cish/).
    """
    logger.info("Generating CISH dataset.")

    config = config or {}
    data_dir = config.get("dataset", {}).get("data_dir")

    if data_dir is None:
        root = Path(__file__).parent.parent.parent.parent
        data_dir = root / "data" / "out" / "cish" / "dataset"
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
                f"Real CISH data not found in {data_dir}.\n"
                "Download it first with:\n"
                f"  python -m scripts.download.cish download "
                f"--output-dir {data_dir}"
            )

    logger.info("CISH dataset generation finished.")


if __name__ == "__main__":
    generate_cish()
