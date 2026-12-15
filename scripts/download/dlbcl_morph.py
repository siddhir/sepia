"""Download the published DLBCL-Morph dataset: its Hugging Face mirror, at
the revision pinned in `scripts/hub_revisions.py`, into `--output-dir`.

`make setup` runs it through `scripts/setup/datasets.py`:

    uv run python -m scripts.download.dlbcl_morph download --output-dir <dir>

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

from scripts.hub_revisions import (
    fetch_flat,
    record_revision,
    start_pinned_download,
)
from sepia.utils import Path

app = typer.Typer(pretty_exceptions_enable=False)


REPO_ID = "wearewaiv/dlbcl_morph_tma"


#: The stains this pipeline tiles, in the order a bag lists them.
STAINS = ("BCL2", "MYC")


def tile_count_column(stain: str) -> str:
    """`metadata.csv`'s column holding a stain's tiles per patient."""
    return f"n_tiles_{stain.lower()}"


def build_metadata(
    clinical: pd.DataFrame, counts: pd.DataFrame
) -> pd.DataFrame:
    """`clinical` with `image_dir` and the tiles per stain of each patient.

    `counts` has one row per (patient_id, stain) with `n_tiles`; a patient
    or stain absent from it has 0 tiles.
    """
    metadata = clinical.copy()
    metadata["image_dir"] = metadata["patient_id"]
    for stain in STAINS:
        per = counts[counts["stain"] == stain].set_index("patient_id")
        metadata[tile_count_column(stain)] = (
            metadata["patient_id"].map(per["n_tiles"]).fillna(0).astype(int)
        )
    return metadata


@app.command()
def download(
    output_dir: Annotated[
        str, typer.Option(help="Directory the bags are saved to.")
    ],
    repo_id: Annotated[str, typer.Option(help="Hub dataset repo.")] = REPO_ID,
    revision: Annotated[
        str | None,
        typer.Option(
            help="Hub commit to fetch (40-hex). Default: the repo's pin in "
            "scripts/hub_revisions.py."
        ),
    ] = None,
):
    """Download the bags at the pinned commit and write metadata.csv."""
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    api = HfApi()
    revision, files = start_pinned_download(api, out, repo_id, revision)
    bags = sorted(f for f in files if f.endswith(".parquet"))
    logger.info(f"Found {len(bags)} bags in {repo_id}@{revision[:8]}.")
    for remote in [*bags, "clinical.csv"]:
        fetch_flat(repo_id, remote, revision, out)
    counts = pd.DataFrame([
        {
            "patient_id": Path(name).stem.rsplit("_", 1)[0],
            "stain": Path(name).stem.rsplit("_", 1)[1],
            "n_tiles": pq.read_metadata(out / Path(name).name).num_rows,
        }
        for name in bags
    ])
    clinical = pd.read_csv(out / "clinical.csv", dtype={"patient_id": str})
    metadata = build_metadata(clinical, counts)
    metadata.to_csv(out / "metadata.csv", index=False)
    record_revision(out, revision)
    logger.info(
        f"DLBCL-Morph downloaded: {len(bags)} bags, {len(metadata)} patients "
        f"at {out}."
    )


@app.callback()
def main() -> None:
    """Fetch the published dataset (`download`)."""


if __name__ == "__main__":
    app()
