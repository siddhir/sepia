"""Download the published CISH dataset: its Hugging Face mirror, at
the revision pinned in `scripts/hub_revisions.py`, into `--output-dir`.

`make setup` runs it through `scripts/setup/datasets.py`:

    uv run python -m scripts.download.cish download --output-dir <dir>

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


def _image_output_dir(
    output_dir: Path,
    marker: str,
    tissue_type: str,
    image_id: str,
) -> Path:
    return output_dir / marker / tissue_type / image_id


@app.command()
def download(
    output_dir: Annotated[
        str,
        typer.Option(help="Directory where downloaded data will be saved."),
    ],
    repo_id: Annotated[
        str,
        typer.Option(help="HuggingFace repository id to download from."),
    ] = "wearewaiv/cish",
    storage: Annotated[
        StorageFormat,
        typer.Option(
            help=(
                "Storage format. "
                "'patient' (default) keeps one parquet per patient — efficient for "
                "training with CishDataset. "
                "'tile' materialises each tile as JPEG/PNG pairs mirroring the "
                "preprocess output structure — useful for visualisation and debugging."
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
    Download the preprocessed CISH dataset from HuggingFace Hub.

    Two storage modes:
    - patient (default): one {patient_id}.parquet per patient, read by
      CishDataset at training time. Faster to download, smaller on disk.
    - tile: tiles materialised as JPEG/PNG pairs under
      {output_dir}/{marker}/{tissue_type}/{image_id}/ — mirrors the `preprocess`
      output structure exactly (tiles.csv + .done per image).

    Both modes are resumable: already-present files are skipped on restart.
    A metadata.csv (one row per TMA core) is written in both modes.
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
        f"Downloading (storage={storage.value})…"
    )

    # Accumulate image-level metadata rows (one per TMA core).
    metadata_rows: list[dict] = []

    for parquet_file in tqdm(parquet_files, desc="Downloading patients"):
        if storage == StorageFormat.patient:
            dest = fetch_flat(repo_id, parquet_file, revision, output_dir_path)

            # Read unique (patient_id, marker, tissue_type, image_id, tma_id)
            # rows from the parquet for the final metadata.csv.
            table = pq.read_table(
                dest,
                columns=[
                    "patient_id",
                    "marker",
                    "tissue_type",
                    "image_id",
                    "tma_id",
                ],
            )
            seen: set[str] = set()
            for row in table.to_pylist():
                if row["image_id"] not in seen:
                    seen.add(row["image_id"])
                    metadata_rows.append(row)

        else:  # tile mode
            local_path = hf_hub_download(
                repo_id=repo_id,
                filename=parquet_file,
                repo_type="dataset",
                revision=revision,
            )
            table = pq.read_table(local_path)
            rows = table.to_pylist()

            # Group tiles by image_id for .done-based resume.
            image_groups: dict[str, list[dict]] = defaultdict(list)
            for row in rows:
                image_groups[row["image_id"]].append(row)

            for image_id, image_rows in image_groups.items():
                first = image_rows[0]
                image_dir = _image_output_dir(
                    output_dir_path,
                    first["marker"],
                    first["tissue_type"],
                    image_id,
                )

                if (image_dir / _DONE_MARKER).exists():
                    # Already materialised — collect metadata only.
                    metadata_rows.append({
                        "patient_id": first["patient_id"],
                        "marker": first["marker"],
                        "tissue_type": first["tissue_type"],
                        "image_id": image_id,
                        "tma_id": first["tma_id"],
                    })
                    continue

                image_dir.mkdir(parents=True, exist_ok=True)
                tile_rows_for_csv = []
                for row in image_rows:
                    stem = f"{row['tile_x']:05d}_{row['tile_y']:05d}"
                    img_filename = f"{stem}.jpg"
                    mask_filename = f"{stem}_mask.png"
                    Image.open(io.BytesIO(row["image"]["bytes"])).save(
                        image_dir / img_filename, format="JPEG", quality=95
                    )
                    Image.open(io.BytesIO(row["mask"]["bytes"])).save(
                        image_dir / mask_filename, format="PNG"
                    )
                    tile_rows_for_csv.append({
                        "image_id": image_id,
                        "marker": first["marker"],
                        "tissue_type": first["tissue_type"],
                        "patient_id": first["patient_id"],
                        "tma_id": first["tma_id"],
                        "tile_x": row["tile_x"],
                        "tile_y": row["tile_y"],
                        "img_filename": img_filename,
                        "mask_filename": mask_filename,
                    })

                pd.DataFrame(tile_rows_for_csv).to_csv(
                    image_dir / _TILES_CSV, index=False
                )
                (image_dir / _DONE_MARKER).touch()

                metadata_rows.append({
                    "patient_id": first["patient_id"],
                    "marker": first["marker"],
                    "tissue_type": first["tissue_type"],
                    "image_id": image_id,
                    "tma_id": first["tma_id"],
                })

    # Write image-level metadata.csv (one row per TMA core).
    if metadata_rows:
        df = (
            pd.DataFrame(metadata_rows)
            .drop_duplicates(subset=["image_id"])
            .sort_values(["patient_id", "marker", "tissue_type", "image_id"])
        )
        df.to_csv(output_dir_path / "metadata.csv", index=False)

    record_revision(output_dir_path, revision)
    logger.info(
        f"CISH dataset downloaded: {len(parquet_files)} patients, "
        f"{len(metadata_rows)} TMA cores at {output_dir_path}."
    )


@app.callback()
def main() -> None:
    """Fetch the published dataset (`download`)."""


if __name__ == "__main__":
    app()
