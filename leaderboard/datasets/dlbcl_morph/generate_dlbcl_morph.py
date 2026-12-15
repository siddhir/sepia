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

# Keep defaults in step with data/in/fake/dlbcl_morph_tma/ manifests.
# Patient IDs are f"{i + 1:03d}"; preprocessing tests rebuild the manifests.
NB_FAKE_PATIENTS = 30
TILES_PER_STAIN = 4

# The real cohort's gaps, in miniature: patients with no BCL2 value, with
# BCL2 cores but no MYC tile, the reverse, and one with no tile at all --
# the exclusions DlbclMorphDataset applies per entry.
_NO_BCL2_VALUE = {9, 19}
_NO_BCL2_TILE = {7, 22}
_NO_MYC_TILE = {11, 26}
_NO_TILE = {29}
_BCL2_VALUES = (0.0, 0.0, 0.0, 10.0, 30.0, 50.0, 70.0, 80.0, 90.0, 100.0, 100.0)

# PyArrow schema matching the parquets published at wearewaiv/dlbcl_morph_tma.
_PARQUET_SCHEMA = pa.schema([
    pa.field(
        "image",
        pa.struct([
            pa.field("bytes", pa.binary()),
            pa.field("path", pa.string()),
        ]),
    ),
    pa.field("patient_id", pa.string()),
    pa.field("stain", pa.string()),
    pa.field("tma_id", pa.string()),
    pa.field("roi_index", pa.int16()),
    pa.field("tile_x", pa.int32()),
    pa.field("tile_y", pa.int32()),
    pa.field("x_level0", pa.int32()),
    pa.field("y_level0", pa.int32()),
])


def _fake_patient(index: int) -> dict:
    """Every column the real `metadata.csv` carries, for one patient."""
    has_bcl2_tiles = index not in _NO_BCL2_TILE | _NO_TILE
    has_myc_tiles = index not in _NO_MYC_TILE | _NO_TILE
    return {
        "patient_id": f"{index + 1:03d}",
        "myc_ihc": float(10 * (index % 5)),
        "bcl2_ihc": (
            float("nan")
            if index in _NO_BCL2_VALUE
            else _BCL2_VALUES[index % len(_BCL2_VALUES)]
        ),
        "bcl6_ihc": float(10 * (index % 4)),
        "cd10_ihc": float(index % 2),
        "mum1_ihc": float((index + 1) % 2),
        "hans": float(index % 2),
        "bcl6_fish": 0.0,
        "myc_fish": float(index % 7 == 0),
        "bcl2_fish": float(index % 6 == 0),
        "age": 40.0 + index,
        "ecog_ps": index % 3,
        "ldh": float(index % 2),
        "en": float(index % 3),
        "stage": float(1 + index % 4),
        "ipi_score": index % 5,
        "ipi_risk_group": float(index % 4),
        "ripi_risk_group": index % 3,
        "os_years": 1.0 + 0.4 * (index % 13),
        "pfs_years": 0.5 + 0.4 * (index % 13),
        "follow_up_status": int(index % 3 == 0),
        "image_dir": f"{index + 1:03d}",
        "n_tiles_bcl2": TILES_PER_STAIN if has_bcl2_tiles else 0,
        "n_tiles_myc": TILES_PER_STAIN if has_myc_tiles else 0,
    }


def step_generate_fake_data(
    data_dir: Path, nb_patients: int = NB_FAKE_PATIENTS
):
    """Write seeded patient/stain parquets and complete clinical metadata.csv.

    Omit files for stains without tiles. The default cohort matches the
    committed fake manifests; custom counts need matching manifests.
    """
    mark_synthetic(data_dir)

    rng = np.random.default_rng(42)
    rows = []
    for index in tqdm(
        range(nb_patients), desc="Generating synthetic DLBCL-Morph patients"
    ):
        patient = _fake_patient(index)
        for stain, column, target in (
            ("BCL2", "n_tiles_bcl2", patient["bcl2_ihc"]),
            ("MYC", "n_tiles_myc", patient["os_years"]),
        ):
            # Tint by endpoint to avoid degenerate synthetic ranking targets.
            tint = 0.0 if np.isnan(target) else min(target / 100.0, 1.0)
            if stain == "MYC":
                tint = target / 6.0
            tile_rows = []
            for t in range(patient[column]):
                image = rng.integers(
                    0, 256, (TILE_SIZE, TILE_SIZE, 3), dtype=np.uint8
                )
                image[:, :, 0] = (
                    image[:, :, 0] * 0.5 + tint * 255 * 0.5
                ).astype(np.uint8)

                tile_rows.append({
                    "image": {"bytes": png_bytes(image), "path": ""},
                    "patient_id": patient["patient_id"],
                    "stain": stain,
                    "tma_id": "TA000",
                    "roi_index": t // 2,
                    "tile_x": TILE_SIZE * (t % 2),
                    "tile_y": 0,
                    "x_level0": 512 * (t % 2),
                    "y_level0": 0,
                })
            if tile_rows:
                pq.write_table(
                    pa.Table.from_pylist(tile_rows, schema=_PARQUET_SCHEMA),
                    data_dir / f"{patient['patient_id']}_{stain}.parquet",
                )
        rows.append(patient)

    pd.DataFrame(rows).to_csv(data_dir / "metadata.csv", index=False)
    logger.info(
        f"Fake DLBCL-Morph data generated: {nb_patients} patients at "
        f"{data_dir}."
    )


def generate_dlbcl_morph(config: dict | None = None):
    """Prepare DLBCL-Morph under config["dataset"]["data_dir"].

    Only explicit top-level use_fake: true enables generation, skipped when
    *.parquet exists. Real mode rejects synthetic markers and requires
    parquets, otherwise raising FileNotFoundError with the preparation command.

    Real mode also requires metadata.csv for labels and stain tile counts.
    Bags retain MYC cores and survival columns; dataset config selects stains
    and endpoints.
    """
    logger.info("Generating DLBCL-Morph dataset.")

    config = config or {}
    data_dir = config.get("dataset", {}).get("data_dir")

    if data_dir is None:
        root = Path(__file__).parent.parent.parent.parent
        data_dir = root / "data" / "out" / "datasets" / "dlbcl_morph_tma_fake"
        data_dir.mkdir(parents=True, exist_ok=True)
    else:
        data_dir = Path(data_dir)

    use_fake: bool = synthetic_mode(config, data_dir)
    logger.info(f"data_dir: {data_dir}, use_fake: {use_fake}.")

    if use_fake:
        if not any(data_dir.glob("*.parquet")):
            step_generate_fake_data(data_dir)
    else:
        command = (
            "  python -m scripts.download.dlbcl_morph download "
            f"--output-dir {data_dir}"
        )
        if not any(data_dir.glob("*.parquet")):
            raise FileNotFoundError(
                f"Real DLBCL-Morph data not found in {data_dir}.\n"
                f"Download it first with:\n{command}"
            )
        if not (data_dir / "metadata.csv").exists():
            raise FileNotFoundError(
                f"Parquet files found in {data_dir} but no metadata.csv, "
                "which holds every label and tile count. Re-run:\n"
                f"{command}"
            )

    logger.info("DLBCL-Morph dataset generation finished.")


if __name__ == "__main__":
    generate_dlbcl_morph()
