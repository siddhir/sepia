"""Download the published PRECISE dataset: its Hugging Face mirror, at
the revision pinned in `scripts/hub_revisions.py`, into `--output-dir`.

`make setup` runs it through `scripts/setup/datasets.py`:

    uv run python -m scripts.download.precise download-hf --output-dir <dir>

The command and what it uses are those of the cohort's preparation
package, which built the mirror from the original release and is not part
of this repository; `docs/datasets.md` describes each cohort.
"""

from typing import Annotated

import typer
from loguru import logger

from scripts.hub_revisions import (
    HUB_DATASET_REVISIONS,
    fetch_flat,
    record_revision,
    start_pinned_download,
)
from sepia.utils import Path

app = typer.Typer(pretty_exceptions_enable=False)


#: The published Hub repository `download-hf` fetches, at a pinned commit
#: rather than HEAD: a re-push would keep the tile ids and silently change
#: the pixels between models. The pin lives with every other mirror's in
#: scripts/hub_revisions.py.
HF_REPO_ID = "wearewaiv/precise_256_20X"


HF_REVISION = HUB_DATASET_REVISIONS[HF_REPO_ID]


@app.command("download-hf")
def download_hf(
    output_dir: Annotated[
        str, typer.Option(help="Where the {patient_id}.parquet files go.")
    ],
    repo_id: Annotated[
        str, typer.Option(help="HuggingFace dataset repository.")
    ] = HF_REPO_ID,
    revision: Annotated[
        str,
        typer.Option(help="Hub commit to fetch (40-hex). Default: the pin."),
    ] = HF_REVISION,
):
    """
    Fetch the tiled Hub mirror as flat `{output_dir}/{patient_id}.parquet`.

    What `scripts.setup_repo datasets` runs -- the training-ready tiles,
    not the raw Zenodo release (`download`). Resumable: present files are
    skipped. Fetches the pinned commit `HF_REVISION`, not HEAD, refuses to
    resume a directory recorded at another one or
    holding unrecorded files that differ from it, and records it in
    `_hf_revision.txt`.
    """
    from huggingface_hub import HfApi

    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    revision, repo_files = start_pinned_download(
        HfApi(), out, repo_id, revision
    )
    parquet_files = sorted(
        f
        for f in repo_files
        if f.startswith("data/") and f.endswith(".parquet")
    )
    logger.info(f"{repo_id}@{revision}: {len(parquet_files)} patient parquets.")
    for parquet_file in parquet_files:
        fetch_flat(repo_id, parquet_file, revision, out)
    nested = out / "data"
    if nested.is_dir() and not any(nested.iterdir()):
        nested.rmdir()
    record_revision(out, revision)
    logger.info(f"Done: {len(list(out.glob('*.parquet')))} parquets in {out}.")


@app.callback()
def main() -> None:
    """Fetch the published dataset (`download-hf`)."""


if __name__ == "__main__":
    app()
