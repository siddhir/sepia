"""Download the published MSK-Lung-PDL1 dataset: its Hugging Face mirror, at
the revision pinned in `scripts/hub_revisions.py`, into `--output-dir`.

`make setup` runs it through `scripts/setup/datasets.py`:

    uv run python -m scripts.download.msk_lung_pdl1 download --output-dir <dir>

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
        str, typer.Option(help="Directory where downloaded data will be saved.")
    ],
    repo_id: Annotated[
        str, typer.Option(help="HuggingFace repository id to download from.")
    ] = "wearewaiv/msk_lung_pdl1",
    revision: Annotated[
        str | None,
        typer.Option(
            help="Hub commit to fetch (40-hex). Default: the repo's pin in "
            "scripts/hub_revisions.py."
        ),
    ] = None,
):
    """
    Download the preprocessed MSK Lung PDL1 dataset from HuggingFace Hub.

    Resumable. Writes metadata.csv (slide_id, image_dir, tps) expected
    by `MskLungPdl1Dataset`. No `split` column --
    splits/folds live entirely in the manifest JSON produced by
    `generate-manifest`, as for `adel`, rather
    than `her2match`'s CSV-embedded `set` column. Run `generate-manifest`
    separately to (re)create that manifest.
    """
    output_dir_path = Path(output_dir)
    output_dir_path.mkdir(parents=True, exist_ok=True)

    api = HfApi()
    revision, all_files = start_pinned_download(
        api, output_dir_path, repo_id, revision
    )
    parquet_files = sorted(f for f in all_files if f.endswith(".parquet"))
    logger.info(f"Found {len(parquet_files)} parquet files in {repo_id}.")

    slide_meta: dict[str, float] = {}

    for parquet_file in tqdm(parquet_files, desc="Downloading slides"):
        dest = fetch_flat(repo_id, parquet_file, revision, output_dir_path)
        first = (
            pq.read_table(dest, columns=["slide_id", "tps"])
            .slice(0, 1)
            .to_pydict()
        )
        slide_meta[first["slide_id"][0]] = first["tps"][0]

    rows_meta = [
        {"slide_id": sid, "image_dir": sid, "tps": tps}
        for sid, tps in sorted(slide_meta.items())
    ]
    pd.DataFrame(rows_meta).to_csv(
        output_dir_path / "metadata.csv", index=False
    )
    record_revision(output_dir_path, revision)
    logger.info(
        f"MSK Lung PDL1 downloaded: {len(rows_meta)} slides at {output_dir_path}."
    )


@app.callback()
def main() -> None:
    """Fetch the published dataset (`download`)."""


if __name__ == "__main__":
    app()
