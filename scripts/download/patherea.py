"""Download the published Patherea dataset: its Hugging Face mirror, at
the revision pinned in `scripts/hub_revisions.py`, into `--output-dir`.

`make setup` runs it through `scripts/setup/datasets.py`:

    uv run python -m scripts.download.patherea download --output-dir <dir>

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


#: The columns `download` and `generate-manifest` read back.
_METADATA_COLUMNS = [
    "sample_id",
    "source_id",
    "subset",
    "case_id",
    "usage",
    "annotator",
    "official_test_fold",
]


@app.command()
def download(
    output_dir: Annotated[
        str, typer.Option(help="Directory where the parquets are saved.")
    ],
    repo_id: Annotated[
        str, typer.Option(help="HuggingFace dataset repository to pull.")
    ] = "wearewaiv/patherea",
    revision: Annotated[
        str | None,
        typer.Option(
            help="Hub commit to fetch (40-hex). Default: the repo's pin in "
            "scripts/hub_revisions.py."
        ),
    ] = None,
) -> None:
    """Download the per-case parquets from the Hub mirror at its pin."""
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    api = HfApi()
    revision, all_files = start_pinned_download(api, out, repo_id, revision)
    files = sorted(f for f in all_files if f.endswith(".parquet"))
    logger.info(f"Found {len(files)} parquet files in {repo_id}. Downloading…")
    rows: list = []
    for remote in tqdm(files, desc="Downloading cases"):
        dest = fetch_flat(repo_id, remote, revision, out)
        rows.extend(pq.read_table(dest, columns=_METADATA_COLUMNS).to_pylist())
    metadata = pd.DataFrame(rows)
    metadata.to_csv(out / "metadata.csv", index=False)
    record_revision(out, revision)
    logger.info(
        f"Downloaded {len(metadata)} patches "
        f"({metadata['source_id'].nunique()} cases) to {out}."
    )


@app.callback()
def main() -> None:
    """Fetch the published dataset (`download`)."""


if __name__ == "__main__":
    app()
