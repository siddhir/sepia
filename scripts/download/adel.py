"""Download the published ADEL dataset: its Hugging Face mirror, at
the revision pinned in `scripts/hub_revisions.py`, into `--output-dir`.

`make setup` runs it through `scripts/setup/datasets.py`:

    uv run python -m scripts.download.adel download --output-dir <dir>

The command and what it uses are those of the cohort's preparation
package, which built the mirror from the original release and is not part
of this repository; `docs/datasets.md` describes each cohort.
"""

import enum
import io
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


_SLIDE_INFO_CSV = "slide_info.csv"


def _read_her2_score_from_slide_dir(slide_dir: Path) -> int:
    """
    Read her2_score from slide_info.csv written during tile-mode download.
    """
    return int(pd.read_csv(slide_dir / _SLIDE_INFO_CSV).iloc[0]["her2_score"])


class StorageFormat(str, enum.Enum):
    slide = "slide"
    tile = "tile"


@app.command()
def download(
    output_dir: Annotated[
        str,
        typer.Option(help="Directory where downloaded data will be saved."),
    ],
    repo_id: Annotated[
        str,
        typer.Option(help="HuggingFace repository id to download from."),
    ] = "wearewaiv/adel-her2",
    storage: Annotated[
        StorageFormat,
        typer.Option(
            help=(
                "Storage format. "
                "'slide' (default) keeps one parquet per slide — efficient for "
                "training. "
                "'tile' materialises each tile as a PNG — useful for "
                "visualisation and debugging."
            )
        ),
    ] = StorageFormat.slide,
    revision: Annotated[
        str | None,
        typer.Option(
            help="Hub commit to fetch (40-hex). Default: the repo's pin in "
            "scripts/hub_revisions.py."
        ),
    ] = None,
):
    """
    Download the preprocessed ADEL dataset from HuggingFace Hub.

    Two storage modes:
    - slide (default): one {slide_id}.parquet per slide. Read by AdelDataset
      at training time. Faster to download, smaller on disk.
    - tile: one PNG per tile under {slide_id}/. Useful for visual inspection.

    Both modes are resumable: already-present files are skipped on restart.

    The splits manifest ships with the repository (data/in/adel/).

    Parameters
    ----------
    output_dir: Path
        Directory where downloaded data will be saved.
    repo_id: str
        HuggingFace repository ID.
    storage: str
        'slide' or 'tile'.
    """
    output_dir_path = Path(output_dir)
    output_dir_path.mkdir(parents=True, exist_ok=True)

    # List all parquet files in the repo (one per slide, stored under data/).
    api = HfApi()
    revision, all_files = start_pinned_download(
        api, output_dir_path, repo_id, revision
    )
    parquet_files = sorted(f for f in all_files if f.endswith(".parquet"))
    logger.info(
        f"Found {len(parquet_files)} parquet files in {repo_id}. "
        f"Downloading (storage={storage.value})..."
    )

    # Accumulate slide-level metadata (slide_id → her2_score).
    slide_meta: dict[str, int] = {}

    for parquet_file in tqdm(parquet_files, desc="Downloading slides"):
        slide_id = Path(parquet_file).stem  # data/{slide_id}.parquet

        if storage == StorageFormat.slide:
            dest = fetch_flat(repo_id, parquet_file, revision, output_dir_path)
            first = (
                pq.read_table(dest, columns=["slide_id", "her2_score"])
                .slice(0, 1)
                .to_pydict()
            )
            slide_meta[first["slide_id"][0]] = first["her2_score"][0]

        else:  # tile mode
            slide_dir = output_dir_path / slide_id
            if slide_dir.exists():
                slide_meta[slide_id] = _read_her2_score_from_slide_dir(
                    slide_dir
                )
                continue

            local_path = hf_hub_download(
                repo_id=repo_id,
                filename=parquet_file,
                repo_type="dataset",
                revision=revision,
            )
            table = pq.read_table(local_path)
            rows = table.to_pylist()

            slide_dir.mkdir(parents=True, exist_ok=True)
            her2_score: int = 0
            for row in rows:
                region_id = row["region_id"]
                tile_x = row["tile_x"]
                tile_y = row["tile_y"]
                her2_score = row["her2_score"]

                tile_id = f"{slide_id}_{region_id}_{tile_x}_{tile_y}"
                image_bytes = row["image"]["bytes"]
                image = Image.open(io.BytesIO(image_bytes)).convert("RGB")
                image.save(slide_dir / f"{tile_id}.png")

            # Persist her2_score for resume support (mirrors preprocess pattern).
            pd.DataFrame([
                {"slide_id": slide_id, "her2_score": her2_score}
            ]).to_csv(slide_dir / _SLIDE_INFO_CSV, index=False)
            slide_meta[slide_id] = her2_score

    rows_meta = [
        {"slide_id": sid, "her2_score": score, "image_dir": sid}
        for sid, score in sorted(slide_meta.items())
    ]
    pd.DataFrame(rows_meta).to_csv(
        output_dir_path / "metadata.csv", index=False
    )
    record_revision(output_dir_path, revision)
    logger.info(
        f"ADEL dataset downloaded: {len(rows_meta)} slides at {output_dir_path}."
    )


@app.callback()
def main() -> None:
    """Fetch the published dataset (`download`)."""


if __name__ == "__main__":
    app()
