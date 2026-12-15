import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
from loguru import logger
from tqdm import tqdm

from leaderboard.datasets.encoding import jpeg_bytes, png_bytes
from leaderboard.datasets.synthetic import mark_synthetic, synthetic_mode
from sepia.utils import Path

TILE_SIZE = 256
NUM_RAW_LABELS = 8

_IMAGE_STRUCT = pa.struct([
    pa.field("bytes", pa.binary()),
    pa.field("path", pa.string()),
])

# The columns of `wearewaiv/precise_256_20X` that `PreciseDataset` reads,
# plus the per-label pixel counts. The Hub parquets carry a few more
# (`session`, `source_mpp`, `isup_grade`, ...) that nothing here needs.
_PARQUET_SCHEMA = pa.schema(
    [
        pa.field("image", _IMAGE_STRUCT),
        pa.field("mask", _IMAGE_STRUCT),
        pa.field("sample_id", pa.string()),
        pa.field("patient_id", pa.string()),
        pa.field("slide_id", pa.string()),
        pa.field("scanner", pa.string()),
        pa.field("slide_diagnosis", pa.string()),
        pa.field("tile_x", pa.int32()),
        pa.field("tile_y", pa.int32()),
    ]
    + [pa.field(f"px_{k}", pa.int32()) for k in range(NUM_RAW_LABELS)]
)


def _step_generate_fake_data(
    data_dir: Path, nb_patients: int = 10, tiles_per_patient: int = 5
):
    mark_synthetic(data_dir)
    rng = np.random.default_rng(0)
    for i in tqdm(
        range(nb_patients), desc="Generating synthetic PRECISE patients"
    ):
        patient_id = f"sub-{i + 1:02d}"
        slide_id = f"{patient_id}_ses-01"
        rows = []
        for t in range(tiles_per_patient):
            image = rng.integers(
                0, 256, (TILE_SIZE, TILE_SIZE, 3), dtype=np.uint8
            )
            mask = rng.integers(
                0, NUM_RAW_LABELS, (TILE_SIZE, TILE_SIZE), dtype=np.uint8
            )

            counts = np.bincount(mask.ravel(), minlength=NUM_RAW_LABELS)
            tile_x, tile_y = t * 725, 0
            rows.append({
                "image": {"bytes": jpeg_bytes(image, quality=95), "path": ""},
                "mask": {"bytes": png_bytes(mask), "path": ""},
                "sample_id": f"{slide_id}_{tile_x:06d}_{tile_y:06d}",
                "patient_id": patient_id,
                "slide_id": slide_id,
                "scanner": "Pannoramic_250",
                "slide_diagnosis": "Malignant" if i % 2 else "Benign",
                "tile_x": tile_x,
                "tile_y": tile_y,
                **{f"px_{k}": int(counts[k]) for k in range(NUM_RAW_LABELS)},
            })
        pq.write_table(
            pa.Table.from_pylist(rows, schema=_PARQUET_SCHEMA),
            data_dir / f"{patient_id}.parquet",
        )
    logger.info(
        f"Fake PRECISE data generated: {nb_patients} patients × "
        f"{tiles_per_patient} tiles at {data_dir}."
    )


def generate_precise_256_20x(config: dict | None = None):
    logger.info("Generating PRECISE-256-20X dataset.")
    config = config or {}
    data_dir = config.get("dataset", {}).get("data_dir")
    if data_dir is None:
        root = Path(__file__).parent.parent.parent.parent
        data_dir = root / "data" / "out" / "datasets" / "precise_256_20X"
    data_dir = Path(data_dir)

    use_fake: bool = synthetic_mode(config, data_dir)
    logger.info(f"data_dir: {data_dir}, use_fake: {use_fake}.")

    if use_fake:
        if not any(data_dir.glob("*.parquet")):
            _step_generate_fake_data(data_dir)
    else:
        if not any(data_dir.glob("*.parquet")):
            raise FileNotFoundError(
                f"PRECISE-256-20X data not found in {data_dir}.\n"
                "Download it from HuggingFace:\n"
                "  python -m scripts.download.precise download-hf "
                "--output-dir data/out/datasets/precise_256_20X"
            )

    logger.info("PRECISE-256-20X dataset generation finished.")
