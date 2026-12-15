import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
from loguru import logger
from tqdm import tqdm

from leaderboard.datasets.encoding import png_bytes
from leaderboard.datasets.synthetic import mark_synthetic, synthetic_mode
from sepia.utils import Path

TILE_SIZE = 256
FTU_TISSUES = ["kidney", "largeintestine", "prostate", "spleen"]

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
    pa.field("tissue_name", pa.string()),
    pa.field("patient_id", pa.string()),
    pa.field("filename", pa.string()),
    pa.field("usage", pa.string()),
    pa.field("tile_x", pa.int32()),
    pa.field("tile_y", pa.int32()),
])


def _step_generate_fake_data(
    data_dir: Path, nb_patients: int = 10, tiles_per_patient: int = 5
):
    """
    Generate synthetic FTU patients for local testing.

    Seeded, so that the synthetic quickstart is reproducible.
    """
    mark_synthetic(data_dir)
    rng = np.random.default_rng(42)
    for i in tqdm(
        range(nb_patients),
        desc="Generating synthetic FTU patients",
    ):
        patient_id = f"P{i:03d}"
        tissue = FTU_TISSUES[i % len(FTU_TISSUES)]
        filename = f"fake_{patient_id}_{tissue}"
        rows = []
        for t in range(tiles_per_patient):
            image = rng.integers(
                0, 256, (TILE_SIZE, TILE_SIZE, 3), dtype=np.uint8
            )
            mask = (
                rng.integers(0, 2, (TILE_SIZE, TILE_SIZE), dtype=np.uint8) * 255
            )
            rows.append({
                "image": {"bytes": png_bytes(image), "path": ""},
                "mask": {"bytes": png_bytes(mask), "path": ""},
                "tissue_name": tissue,
                "patient_id": patient_id,
                "filename": filename,
                "usage": "public_train",
                "tile_x": (t % 3) * TILE_SIZE,
                "tile_y": (t // 3) * TILE_SIZE,
            })
        pq.write_table(
            pa.Table.from_pylist(rows, schema=_PARQUET_SCHEMA),
            data_dir / f"{patient_id}.parquet",
        )
    logger.info(
        f"Fake FTU data generated: {nb_patients} patients × {tiles_per_patient} tiles at {data_dir}."
    )


def generate_ftu_256_mpp1_hpa(config: dict | None = None):
    logger.info("Generating the FTU-256-MPP1-HPA dataset.")
    config = config or {}
    data_dir = config.get("dataset", {}).get("data_dir")
    if data_dir is None:
        root = Path(__file__).parent.parent.parent.parent
        data_dir = (
            root
            / "data"
            / "out"
            / "datasets"
            / "ftu_256_mpp1_nolung"
            / "parquet"
        )
    data_dir = Path(data_dir)

    use_fake: bool = synthetic_mode(config, data_dir)
    logger.info(f"data_dir: {data_dir}, use_fake: {use_fake}.")

    if use_fake:
        if not any(data_dir.glob("*.parquet")):
            _step_generate_fake_data(data_dir)
    else:
        if not any(data_dir.glob("*.parquet")):
            raise FileNotFoundError(
                f"FTU data not found in {data_dir}.\n"
                "Download it from HuggingFace first:\n"
                "  python -m scripts.download.ftu download "
                "--output-dir data/out/datasets/ftu_256_mpp1_nolung "
                "--repo-id wearewaiv/ftu_256_mpp1_nolung"
            )

    logger.info("FTU-256-MPP1-HPA dataset generation finished.")
