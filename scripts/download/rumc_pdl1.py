"""Download the published RUMC-PDL1 and RUMC-Nuclei dataset: its Hugging Face mirror, at
the revision pinned in `scripts/hub_revisions.py`, into `--output-dir`.

`make setup` runs it through `scripts/setup/datasets.py`:

    uv run python -m scripts.download.rumc_pdl1 download --output-dir <dir>

The command and what it uses are those of the cohort's preparation
package, which built the mirror from the original release and is not part
of this repository; `docs/datasets.md` describes each cohort.
"""

import enum
import io
from collections import defaultdict
from typing import Annotated

import pandas as pd
import pyarrow.parquet as pq
import typer
from huggingface_hub import HfApi, hf_hub_download
from loguru import logger
from PIL import Image
from tqdm import tqdm

from scripts.hub_revisions import (
    fetch_flat,
    record_revision,
    start_pinned_download,
)
from sepia.utils import Path

app = typer.Typer(pretty_exceptions_enable=False)


class StorageFormat(str, enum.Enum):
    patient = "patient"
    tile = "tile"


_DONE_MARKER = ".done"


_TILES_CSV = "tiles.csv"


def _roi_output_dir(output_dir: Path, patient_id: str, roi_name: str) -> Path:
    return output_dir / patient_id / roi_name


@app.command()
def download(
    output_dir: Annotated[
        str,
        typer.Option(help="Directory where downloaded data will be saved."),
    ],
    repo_id: Annotated[
        str,
        typer.Option(help="HuggingFace repository id to download from."),
    ] = "wearewaiv/rumc_pdl1",
    storage: Annotated[
        StorageFormat,
        typer.Option(
            help=(
                "Storage format. 'patient' (default) keeps one parquet "
                "per patient. 'tile' materialises each tile as JPEG + "
                "points CSV pairs mirroring the preprocess output "
                "structure -- useful for visualisation and debugging."
            )
        ),
    ] = StorageFormat.patient,
    revision: Annotated[
        str | None,
        typer.Option(
            help="Hub commit to fetch (40-hex). Default: the repo's pin in "
            "scripts/hub_revisions.py."
        ),
    ] = None,
):
    """
    Download the preprocessed RUMC PDL1 dataset from HuggingFace Hub.

    Both modes are resumable: already-present files are skipped on
    restart. A metadata.csv (one row per ROI) is written in both modes.
    """
    output_dir_path = Path(output_dir)
    output_dir_path.mkdir(parents=True, exist_ok=True)

    api = HfApi()
    revision, all_files = start_pinned_download(
        api, output_dir_path, repo_id, revision
    )
    parquet_files = sorted(f for f in all_files if f.endswith(".parquet"))
    logger.info(
        f"Found {len(parquet_files)} parquet files in {repo_id}. "
        f"Downloading (storage={storage.value}) ..."
    )

    metadata_rows: list[dict] = []

    for parquet_file in tqdm(parquet_files, desc="Downloading patients"):
        if storage == StorageFormat.patient:
            dest = fetch_flat(repo_id, parquet_file, revision, output_dir_path)

            table = pq.read_table(
                dest,
                columns=["patient_id", "source_id", "usage"],
            )
            seen: set[str] = set()
            for row in table.to_pylist():
                if row["source_id"] not in seen:
                    seen.add(row["source_id"])
                    metadata_rows.append({
                        "roi_name": row["source_id"],
                        "patient_id": row["patient_id"],
                        "usage": row["usage"],
                    })

        else:  # tile mode
            local_path = hf_hub_download(
                repo_id=repo_id,
                filename=parquet_file,
                repo_type="dataset",
                revision=revision,
            )
            table = pq.read_table(local_path)
            rows = table.to_pylist()

            roi_groups: dict[str, list[dict]] = defaultdict(list)
            for row in rows:
                roi_groups[row["source_id"]].append(row)

            for roi_name, roi_rows in roi_groups.items():
                first = roi_rows[0]
                roi_dir = _roi_output_dir(
                    output_dir_path, first["patient_id"], roi_name
                )

                if (roi_dir / _DONE_MARKER).exists():
                    metadata_rows.append({
                        "roi_name": roi_name,
                        "patient_id": first["patient_id"],
                        "usage": first["usage"],
                    })
                    continue

                roi_dir.mkdir(parents=True, exist_ok=True)
                tile_rows_for_csv = []
                for i, row in enumerate(roi_rows):
                    stem = f"{roi_name}_{i:05d}"
                    img_filename = f"{stem}.jpg"
                    points_filename = f"{stem}_points.csv"

                    Image.open(io.BytesIO(row["image"]["bytes"])).save(
                        roi_dir / img_filename, format="JPEG", quality=95
                    )
                    pd.DataFrame({
                        "x": row["points_x"],
                        "y": row["points_y"],
                        "class": row["points_class"],
                    }).to_csv(roi_dir / points_filename, index=False)

                    tile_rows_for_csv.append({
                        "roi_name": roi_name,
                        "patient_id": first["patient_id"],
                        "usage": first["usage"],
                        "sample_id": row["sample_id"],
                        "img_filename": img_filename,
                        "points_filename": points_filename,
                    })

                pd.DataFrame(tile_rows_for_csv).to_csv(
                    roi_dir / _TILES_CSV, index=False
                )
                (roi_dir / _DONE_MARKER).touch()

                metadata_rows.append({
                    "roi_name": roi_name,
                    "patient_id": first["patient_id"],
                    "usage": first["usage"],
                })

    if metadata_rows:
        df = (
            pd.DataFrame(metadata_rows)
            .drop_duplicates(subset=["roi_name"])
            .sort_values(["patient_id", "roi_name"])
        )
        df.to_csv(output_dir_path / "metadata.csv", index=False)

    record_revision(output_dir_path, revision)
    logger.info(
        f"RUMC PDL1 dataset downloaded: {len(parquet_files)} patients, "
        f"{len(metadata_rows)} ROIs at {output_dir_path}."
    )


@app.callback()
def main() -> None:
    """Fetch the published dataset (`download`)."""


if __name__ == "__main__":
    app()
