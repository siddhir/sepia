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

# Fake cohort shape. Kept in step with the committed fake manifest in
# data/in/fake/hancock/splits.json -- the patient ids there are
# f"{i:03d}" for i in 1..NB_FAKE_PATIENTS.
NB_FAKE_PATIENTS = 24
CORES_PER_PATIENT = 2
TILES_PER_CORE = 5

# Every sixth fake patient has a NaN 3-year endpoint, exercising exclusion.
# HancockDataset silently changes the cohort through this endpoint exclusion.
# Continuous recurrence endpoints remain available.
_EXCLUDED_FROM_3Y = {i for i in range(NB_FAKE_PATIENTS) if i % 6 == 5}

# PyArrow schema matching the HuggingFace Image parquet format published
# at wearewaiv/hancock: one row per tile, all of a patient's TMA cores
# pooled into a single file, `core_id` recording provenance.
_PARQUET_SCHEMA = pa.schema([
    pa.field(
        "image",
        pa.struct([
            pa.field("bytes", pa.binary()),
            pa.field("path", pa.string()),
        ]),
    ),
    pa.field("patient_id", pa.string()),
    pa.field("core_id", pa.string()),
    pa.field("tile_x", pa.int32()),
    pa.field("tile_y", pa.int32()),
])


def _fake_patient_labels(index: int) -> dict:
    """Return all patient labels; excluded recurrence_3y_label values are NaN.

    Continuous recurrence labels remain defined for every patient.
    """
    recurred = index % 3 == 0
    time_to_event = 200.0 + 100.0 * (index % 7)

    return {
        "recurrence": "yes" if recurred else "no",
        "days_to_recurrence": time_to_event if recurred else None,
        "days_to_last_information": time_to_event,
        "survival_status": "deceased" if index % 5 == 0 else "living",
        "survival_status_with_cause": (
            "deceased" if index % 5 == 0 else "living"
        ),
        "adjuvant_radiochemotherapy": "yes" if index % 2 else "no",
        "recurrence_3y_label": (
            float("nan") if index in _EXCLUDED_FROM_3Y else float(int(recurred))
        ),
        "survival_paper_label": float(index % 5 == 0),
        "survival_3y_strict_label": float(index % 5 == 0),
        "survival_3y_landmark_label": float(index % 5 == 0),
        "recurrence_time": time_to_event,
        "recurrence_event": int(recurred),
        "survival_time": time_to_event,
        "survival_event": int(index % 5 == 0),
    }


def step_generate_fake_data(
    data_dir: Path,
    nb_patients: int = NB_FAKE_PATIENTS,
    cores_per_patient: int = CORES_PER_PATIENT,
    tiles_per_core: int = TILES_PER_CORE,
):
    """Write seeded PNG tiles, pooling all TMA cores in one parquet per patient.

    metadata.csv carries every label column, including endpoint exclusions.
    """
    mark_synthetic(data_dir)

    rng = np.random.default_rng(42)
    meta_rows = []

    for index in tqdm(
        range(nb_patients), desc="Generating synthetic HANCOCK patients"
    ):
        patient_id = f"{index + 1:03d}"
        labels = _fake_patient_labels(index)

        tile_rows = []
        for core in range(cores_per_patient):
            for tile in range(tiles_per_core):
                image = rng.integers(
                    0, 256, (TILE_SIZE, TILE_SIZE, 3), dtype=np.uint8
                )
                # Tint by time-to-event to make synthetic survival ranking learnable.
                intensity = labels["recurrence_time"] / 800.0
                image[:, :, 0] = (
                    image[:, :, 0] * 0.5 + intensity * 255 * 0.5
                ).astype(np.uint8)

                tile_rows.append({
                    "image": {"bytes": png_bytes(image), "path": ""},
                    "patient_id": patient_id,
                    "core_id": f"{patient_id}_block{core}",
                    "tile_x": tile,
                    "tile_y": core,
                })

        pq.write_table(
            pa.Table.from_pylist(tile_rows, schema=_PARQUET_SCHEMA),
            data_dir / f"{patient_id}.parquet",
        )
        meta_rows.append({
            "patient_id": patient_id,
            "image_dir": patient_id,
            **labels,
        })

    pd.DataFrame(meta_rows).to_csv(data_dir / "metadata.csv", index=False)
    logger.info(
        "Fake HANCOCK data generated: "
        f"{nb_patients} patients x {cores_per_patient * tiles_per_core} "
        f"tiles at {data_dir}."
    )


def generate_hancock(config: dict | None = None):
    """Prepare HANCOCK under config["dataset"]["data_dir"].

    Only explicit top-level use_fake: true enables generation, skipped when
    *.parquet exists. Real mode rejects synthetic markers and requires
    parquets, otherwise raising FileNotFoundError with the preparation command.

    Both benchmark entries share these tiles and metadata label columns.
    Real mode also requires metadata.csv. Use the download layout: patient
    parquets plus metadata, rather than preprocessing's JPEG directories.
    """
    logger.info("Generating HANCOCK dataset.")

    config = config or {}
    data_dir = config.get("dataset", {}).get("data_dir")

    if data_dir is None:
        root = Path(__file__).parent.parent.parent.parent
        data_dir = root / "data" / "out" / "datasets" / "hancock_fake"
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
                f"Real HANCOCK data not found in {data_dir}.\n"
                "Download it first with:\n"
                "  python -m scripts.download.hancock download "
                f"--output-dir {data_dir}"
            )
        if not (data_dir / "metadata.csv").exists():
            raise FileNotFoundError(
                f"Parquet files found in {data_dir} but no metadata.csv. "
                "HancockDataset reads every label column from it. Re-run:\n"
                "  python -m scripts.download.hancock download "
                f"--output-dir {data_dir}"
            )

    logger.info("HANCOCK dataset generation finished.")


if __name__ == "__main__":
    generate_hancock()
