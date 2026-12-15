"""Download the TUM-HER2-TwoScans tile set at the revision pinned in
`scripts/hub_revisions.py` into `--output-dir`, and write the metadata.csv
`Her2ScannerDataset` reads (adel's external HER2 tests). The own-slide
robustness eval reads the same directory.

    uv run python -m scripts.download.her2_scanner_tiles download --output-dir <dir>
"""

from typing import Annotated

import pandas as pd
import pyarrow.parquet as pq
import typer
from huggingface_hub import HfApi
from loguru import logger
from tqdm import tqdm

from scripts.hub_revisions import (
    HER2_TILES_REPO_ID,
    fetch_flat,
    record_revision,
    start_pinned_download,
)
from sepia.utils import Path

app = typer.Typer(pretty_exceptions_enable=False)


def write_metadata(output_dir: Path) -> int:
    """Write metadata.csv, one row per slide parquet; return the slide count."""
    rows = []
    for path in sorted(output_dir.glob("*.parquet")):
        first = (
            pq.read_table(path, columns=["slide_id", "her2_score"])
            .slice(0, 1)
            .to_pylist()[0]
        )
        rows.append({**first, "image_dir": path.stem})
    pd.DataFrame(rows).to_csv(output_dir / "metadata.csv", index=False)
    return len(rows)


@app.command()
def download(
    output_dir: Annotated[
        str, typer.Option(help="Directory where downloaded data will be saved.")
    ],
    repo_id: Annotated[
        str, typer.Option(help="HuggingFace repository id to download from.")
    ] = HER2_TILES_REPO_ID,
    revision: Annotated[
        str | None,
        typer.Option(
            help="Hub commit to fetch (40-hex). Default: the repo's pin in "
            "scripts/hub_revisions.py."
        ),
    ] = None,
):
    """Download the slide parquets (resumable) and write metadata.csv."""
    output_dir_path = Path(output_dir)
    output_dir_path.mkdir(parents=True, exist_ok=True)
    revision, all_files = start_pinned_download(
        HfApi(), output_dir_path, repo_id, revision
    )
    parquets = sorted(f for f in all_files if f.endswith(".parquet"))
    for parquet_file in tqdm(parquets, desc="Downloading slides"):
        fetch_flat(repo_id, parquet_file, revision, output_dir_path)
    n_slides = write_metadata(output_dir_path)
    record_revision(output_dir_path, revision)
    logger.info(f"{n_slides} slides downloaded to {output_dir_path}.")


@app.callback()
def main() -> None:
    """Fetch the published dataset (`download`)."""


if __name__ == "__main__":
    app()
