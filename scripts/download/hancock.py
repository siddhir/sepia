"""Download the published HANCOCK dataset: its Hugging Face mirror, at
the revision pinned in `scripts/hub_revisions.py`, into `--output-dir`.

`make setup` runs it through `scripts/setup/datasets.py`:

    uv run python -m scripts.download.hancock download --output-dir <dir>

The command and what it uses are those of the cohort's preparation
package, which built the mirror from the original release and is not part
of this repository; `docs/datasets.md` describes each cohort.
"""

from typing import Annotated

import pandas as pd
import pyarrow.parquet as pq
import typer
from huggingface_hub import HfApi
from loguru import logger
from tqdm import tqdm

from scripts.hub_revisions import (
    fetch_flat,
    record_revision,
    start_pinned_download,
)
from sepia.utils import Path

app = typer.Typer(pretty_exceptions_enable=False)


_LABEL_COLUMNS = [
    "recurrence",
    "days_to_recurrence",
    "days_to_last_information",
    "survival_status",
    "survival_status_with_cause",
    "adjuvant_radiochemotherapy",
    "recurrence_3y_label",
    "survival_paper_label",
    "survival_3y_strict_label",
    "survival_3y_landmark_label",
    "recurrence_time",
    "recurrence_event",
    "survival_time",
    "survival_event",
]


_METADATA_COLUMNS = [*_LABEL_COLUMNS, "patient_id"]


@app.command()
def download(
    output_dir: Annotated[
        str, typer.Option(help="Directory where downloaded data will be saved.")
    ],
    repo_id: Annotated[
        str, typer.Option(help="HuggingFace repository id to download from.")
    ] = "wearewaiv/hancock",
    revision: Annotated[
        str | None,
        typer.Option(
            help="Hub commit to fetch (40-hex). Default: the repo's pin in "
            "scripts/hub_revisions.py."
        ),
    ] = None,
):
    """
    Download the preprocessed HANCOCK PD-L1 dataset from HuggingFace Hub.

    Resumable. Writes metadata.csv (one row per patient, every label
    column). Run generate-manifest separately to (re)create splits.json.
    """
    output_dir_path = Path(output_dir)
    output_dir_path.mkdir(parents=True, exist_ok=True)

    api = HfApi()
    revision, all_files = start_pinned_download(
        api, output_dir_path, repo_id, revision
    )
    parquet_files = sorted(f for f in all_files if f.endswith(".parquet"))
    logger.info(f"Found {len(parquet_files)} parquet files in {repo_id}.")

    patient_rows: dict[str, dict] = {}

    for parquet_file in tqdm(parquet_files, desc="Downloading patients"):
        patient_id = Path(parquet_file).stem
        dest = fetch_flat(repo_id, parquet_file, revision, output_dir_path)
        first = (
            pq.read_table(dest, columns=_METADATA_COLUMNS)
            .slice(0, 1)
            .to_pydict()
        )
        patient_rows[patient_id] = {
            col: first[col][0] for col in _METADATA_COLUMNS
        }

    rows_meta = [
        {**row, "image_dir": pid} for pid, row in sorted(patient_rows.items())
    ]
    pd.DataFrame(rows_meta).to_csv(
        output_dir_path / "metadata.csv", index=False
    )
    record_revision(output_dir_path, revision)
    logger.info(
        f"HANCOCK PD-L1 downloaded: {len(rows_meta)} patients at "
        f"{output_dir_path}."
    )


@app.callback()
def main() -> None:
    """Fetch the published dataset (`download`)."""


if __name__ == "__main__":
    app()
