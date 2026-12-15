"""Download the published Pan-Tumor T-Lymphocyte dataset: its Hugging Face mirror, at
the revision pinned in `scripts/hub_revisions.py`, into `--output-dir`.

`make setup` runs it through `scripts/setup/datasets.py`:

    uv run python -m scripts.download.pan_tumor_tlymph download --output-dir <dir>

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


@app.command()
def download(
    output_dir: Annotated[
        str,
        typer.Option(
            help="Directory where the downloaded parquets will be saved."
        ),
    ],
    repo_id: Annotated[
        str, typer.Option(help="HuggingFace repository id to download from.")
    ] = "wearewaiv/pan_tumor_tlymph",
    revision: Annotated[
        str | None,
        typer.Option(
            help="Hub commit to fetch (40-hex). Default: the repo's pin in "
            "scripts/hub_revisions.py."
        ),
    ] = None,
) -> None:
    """
    Download all per-source-ROI parquets from HuggingFace Hub.
    """
    output_dir_path = Path(output_dir)
    output_dir_path.mkdir(parents=True, exist_ok=True)

    api = HfApi()
    revision, all_files = start_pinned_download(
        api, output_dir_path, repo_id, revision
    )
    parquet_files = sorted(f for f in all_files if f.endswith(".parquet"))
    logger.info(
        f"Found {len(parquet_files)} parquet files in {repo_id}. Downloading…"
    )

    metadata_rows: list = []
    for parquet_file in tqdm(parquet_files, desc="Downloading source ROIs"):
        dest = fetch_flat(repo_id, parquet_file, revision, output_dir_path)
        table = pq.read_table(
            dest,
            columns=[
                "sample_id",
                "source_id",
                "indication",
                "usage",
                "annotation_source",
            ],
        )
        metadata_rows.extend(table.to_pylist())

    metadata = pd.DataFrame(metadata_rows)
    metadata.to_csv(output_dir_path / "metadata.csv", index=False)
    record_revision(output_dir_path, revision)
    logger.info(
        f"Downloaded {len(metadata)} tiles ({metadata['source_id'].nunique()} ROIs) to {output_dir_path}."
    )


@app.callback()
def main() -> None:
    """Fetch the published dataset (`download`)."""


if __name__ == "__main__":
    app()
