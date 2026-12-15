import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
from loguru import logger

from leaderboard.datasets.encoding import jpeg_bytes
from leaderboard.datasets.synthetic import mark_synthetic, synthetic_mode
from sepia.utils import Path

#: The real cohort's size: its config refuses a smaller tile.
TILE_SIZE = 256

#: 0 = PD-L1-negative tumour cell, 1 = PD-L1-positive tumour cell,
#: 2 = non-tumour cell.
NB_CLASSES = 3

#: What the published parquets at `wearewaiv/rumc_pdl1` carry. Points,
#: not dense arrays -- the Gaussian heatmap target is rendered at load
#: time by `RumcPdl1Dataset`.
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
    pa.field("patient_id", pa.string()),
])

#: One parquet per patient, matching the real sharding. Enough patients
#: per usage that a patient-aware split has something to work with.
_USAGE_BY_PATIENT = {
    "p000": "train",
    "p001": "train",
    "p002": "train",
    "p003": "val",
    "p004": "test",
}

_TILES_PER_PATIENT = 4


def _step_generate_fake_data(
    data_dir: Path,
    nb_classes: int = NB_CLASSES,
    prefix: str = "rumc_pdl1",
) -> None:
    """Write separated (x, y, class) points per tile in one parquet per patient.

    Include metadata.csv in the download layout; preprocessing uses a
    different directory layout. Shared with RUMC nuclei via nb_classes/prefix.
    """
    mark_synthetic(data_dir)
    rng = np.random.default_rng(42)

    metadata_rows = []
    for patient_id, usage in _USAGE_BY_PATIENT.items():
        records = []
        for tile_idx in range(_TILES_PER_PATIENT):
            roi_name = f"{prefix}_{patient_id}_roi0"
            image = rng.integers(
                0, 256, (TILE_SIZE, TILE_SIZE, 3), dtype=np.uint8
            )

            # Points on a coarse grid: >= 16px apart, well beyond any
            # sane nms_kernel_size, and never within 2px of the border.
            xs, ys, classes = [], [], []
            for k in range(nb_classes):
                xs.append(float(8 + 16 * k))
                ys.append(float(8 + 16 * ((k + tile_idx) % 3)))
                classes.append(k % nb_classes)

            records.append({
                "image": {"bytes": jpeg_bytes(image, quality=95), "path": ""},
                "points_x": xs,
                "points_y": ys,
                "points_class": classes,
                "sample_id": f"{roi_name}_{tile_idx:05d}",
                "source_id": roi_name,
                "usage": usage,
                "patient_id": patient_id,
            })

        pq.write_table(
            pa.Table.from_pylist(records, schema=_PARQUET_SCHEMA),
            data_dir / f"{patient_id}.parquet",
        )
        metadata_rows.append(f"{prefix}_{patient_id}_roi0,{patient_id},{usage}")

    (data_dir / "metadata.csv").write_text(
        "roi_name,patient_id,usage\n" + "\n".join(metadata_rows) + "\n"
    )

    logger.info(
        f"Fake {prefix} data generated: {len(_USAGE_BY_PATIENT)} patients "
        f"x {_TILES_PER_PATIENT} tiles at {data_dir}."
    )


def generate_rumc_pdl1(config: dict | None = None) -> None:
    """Prepare RUMC PD-L1 under config["dataset"]["data_dir"].

    Only explicit top-level use_fake: true enables generation, skipped when
    *.parquet exists. Real mode rejects synthetic markers and requires
    parquets, otherwise raising FileNotFoundError with the preparation command.
    """
    logger.info("Generating RUMC PD-L1 dataset.")
    config = config or {}
    data_dir = config.get("dataset", {}).get("data_dir")

    if data_dir is None:
        root = Path(__file__).parent.parent.parent.parent
        data_dir = root / "data" / "out" / "datasets" / "rumc_pdl1"
    data_dir = Path(data_dir)

    use_fake: bool = synthetic_mode(config, data_dir)
    logger.info(f"data_dir: {data_dir}, use_fake: {use_fake}.")

    if use_fake:
        if not any(data_dir.glob("*.parquet")):
            _step_generate_fake_data(data_dir)
    elif not any(data_dir.glob("*.parquet")):
        raise FileNotFoundError(
            f"Real RUMC PD-L1 data not found in {data_dir}.\n"
            "Download it first with:\n"
            "  python -m scripts.download.rumc_pdl1 download "
            f"--output-dir {data_dir} --repo-id wearewaiv/rumc_pdl1"
        )

    logger.info("RUMC PD-L1 dataset generation finished.")


if __name__ == "__main__":
    generate_rumc_pdl1()
