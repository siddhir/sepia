"""Download the published LYSTO dataset: its Hugging Face mirror, at
the revision pinned in `scripts/hub_revisions.py`, into `--output-dir`.

`make setup` runs it through `scripts/setup/datasets.py`:

    uv run python -m scripts.download.lysto download --output-dir <dir>

The command and what it uses are those of the cohort's preparation
package, which built the mirror from the original release and is not part
of this repository; `docs/datasets.md` describes each cohort.
"""

import io
from typing import Annotated

import pandas as pd
import pyarrow.parquet as pq
import typer
from huggingface_hub import HfApi, hf_hub_download
from loguru import logger
from tqdm import tqdm

from scripts.hub_revisions import (
    record_revision,
    recorded_revision,
    start_pinned_download,
)
from sepia.utils import Path

app = typer.Typer(pretty_exceptions_enable=False)


def _pinned_shard_rows(repo_id: str, revision: str, parquet_files: list[str]):
    """Yield (JPEG bytes, metadata row) for every tile in the shards."""
    for parquet_file in tqdm(parquet_files, desc="LysTo shards"):
        # hf_hub_download caches locally -- re-running `download` only
        # re-fetches shards that changed or are missing.
        local_path = hf_hub_download(
            repo_id=repo_id,
            filename=parquet_file,
            repo_type="dataset",
            revision=revision,
        )
        for row in pq.read_table(local_path).to_pylist():
            sample_id = row["id"]
            yield (
                row["image"]["bytes"],
                {
                    "id": sample_id,
                    "count": row["count"],
                    "organ": row["organ"],
                    "split": row["split"],
                    "image_path": f"{sample_id}.jpg",
                },
            )


def _metadata_frame(rows_meta: list[dict]) -> pd.DataFrame:
    return pd.DataFrame(rows_meta).sort_values("id").reset_index(drop=True)


def compare_extracted(
    output_dir: Path, api, repo_id: str, revision: str
) -> list[str]:
    """What differs between an unpacked download and the shards at `revision`.

    `download` keeps no parquet, only one JPEG per tile (the shard's bytes,
    unchanged) and `metadata.csv`, so a download is verified against the
    pinned shards themselves, fetched into the HF cache (0.55 GB) if absent:
    every JPEG byte for byte, no extra JPEG, and the labels in
    `metadata.csv` (`scripts.setup_repo verify-datasets`).
    """
    output_dir = Path(output_dir)
    parquet_files = sorted(
        f
        for f in api.list_repo_files(
            repo_id, repo_type="dataset", revision=revision
        )
        if f.endswith(".parquet")
    )
    problems, expected, rows_meta = [], set(), []
    for image_bytes, meta in _pinned_shard_rows(
        repo_id, revision, parquet_files
    ):
        dest = output_dir / meta["image_path"]
        expected.add(dest.name)
        if not dest.exists():
            problems.append(f"missing {dest.name}")
        elif dest.read_bytes() != image_bytes:
            problems.append(f"{dest.name} differs from its shard")
        rows_meta.append(meta)
    problems += [
        f"{p.name} is not on the Hub at this revision"
        for p in sorted(output_dir.glob("*.jpg"))
        if p.name not in expected
    ]
    metadata_path = output_dir / "metadata.csv"
    if not metadata_path.exists():
        problems.append("missing metadata.csv")
    else:
        buffer = io.StringIO()
        _metadata_frame(rows_meta).to_csv(buffer, index=False)
        buffer.seek(0)
        if not pd.read_csv(metadata_path).equals(pd.read_csv(buffer)):
            problems.append("metadata.csv differs from the shards")
    return problems


@app.command()
def download(
    output_dir: Annotated[
        str,
        typer.Option(
            help="Directory where the downloaded files will be saved."
        ),
    ],
    repo_id: Annotated[
        str, typer.Option(help="HuggingFace repository id to download from.")
    ] = "wearewaiv/lysto_256",
    revision: Annotated[
        str | None,
        typer.Option(
            help="Hub commit to fetch (40-hex). Default: the repo's pin in "
            "scripts/hub_revisions.py."
        ),
    ] = None,
) -> None:
    """
    Download the organ-shard parquets and unpack them into the
    flat JPEGs + metadata.csv layout `preprocess` produces.
    """
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)

    api = HfApi()
    revision, all_files = start_pinned_download(
        api, output_path, repo_id, revision
    )
    parquet_files = sorted(f for f in all_files if f.endswith(".parquet"))
    logger.info(f"Found {len(parquet_files)} organ shards in {repo_id}.")

    # A directory unpacked before the pin has no record; its JPEGs would be
    # kept as already present and then recorded as the pin, so each one is
    # compared with the pinned shard's bytes instead.
    unrecorded = recorded_revision(output_path) is None
    rows_meta = []
    for image_bytes, meta in _pinned_shard_rows(
        repo_id, revision, parquet_files
    ):
        dest = output_path / meta["image_path"]
        if not dest.exists():
            dest.write_bytes(image_bytes)
        elif unrecorded and dest.read_bytes() != image_bytes:
            raise RuntimeError(
                f"{dest} differs from {repo_id}@{revision}. Delete "
                f"{output_path} and download again."
            )
        rows_meta.append(meta)

    metadata = _metadata_frame(rows_meta)
    metadata.to_csv(output_path / "metadata.csv", index=False)
    record_revision(output_path, revision)
    logger.info(
        f"Downloaded {len(metadata)} tiles ({metadata['organ'].nunique()} "
        f"slides) to {output_path}."
    )


@app.callback()
def main() -> None:
    """Fetch the published dataset (`download`)."""


if __name__ == "__main__":
    app()
