r"""
Download the MIHIC dataset from Zenodo.

MIHIC — Multi-stain Histology Image Classification dataset
-----------------------------------------------------------
128×128 RGB patches from 7 tissue classes:
  Immune cells, Necrosis, Other, Stroma, Tumor, alveoli, background.

Source: https://zenodo.org/records/10065510  (MIHIC_dataset.zip, 7.6 GB)

Expected layout after extraction:

    {output_dir}/
    ├── train/
    │   ├── Tumor/
    │   │   └── *.png
    │   └── ...
    ├── val/
    └── test/

Usage
-----
    python -m scripts.download.mihic --output-dir data/out/datasets/mihic
"""

import hashlib
import os
import shutil
import subprocess
import zipfile
from typing import Annotated

import typer
from loguru import logger
from tqdm import tqdm

from sepia.utils import Path

ZENODO_URL = "https://zenodo.org/records/10065510/files/MIHIC_dataset.zip"
#: As https://zenodo.org/api/records/10065510 lists it.
ZENODO_MD5 = "bd718137f70427d530947862332f4cdd"

try:
    import requests
except ImportError:
    raise ImportError(
        "Install scripts group with: `make install-scripts`."
    ) from ImportError


app = typer.Typer(pretty_exceptions_enable=False)


def _check_md5(path: Path, expected: str) -> None:
    """Refuse an archive whose md5 is not the one Zenodo publishes.

    A Zenodo record's files are immutable (a new upload is a new record id),
    so the URL already pins the release; the checksum catches a corrupt or
    substituted file before ~7.6 GB of it is extracted.
    """
    digest = hashlib.md5()  # noqa: S324 -- Zenodo publishes md5
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 24), b""):
            digest.update(chunk)
    if digest.hexdigest() != expected:
        raise RuntimeError(
            f"{path} has md5 {digest.hexdigest()}, Zenodo publishes "
            f"{expected}. Delete it and download again."
        )


def _default_metadata_path() -> Path:
    """metadata.csv's conventional location (mirrors generate_mihic.py's
    `_default_metadata_path`) -- lives inside the repo checkout regardless
    of where `--output-dir` points, e.g. a separate bulk-data filesystem
    on an HPC cluster.
    """
    repo_root = Path(__file__).resolve().parents[2]
    return repo_root / "data" / "out" / "datasets" / "mihic" / "metadata.csv"


@app.command()
def download(
    output_dir: Annotated[
        str,
        typer.Option(help="Directory where the dataset will be extracted."),
    ],
    url: Annotated[
        str,
        typer.Option(help="URL of the MIHIC ZIP archive."),
    ] = ZENODO_URL,
    keep_zip: Annotated[
        bool,
        typer.Option(help="Keep the ZIP file after extraction."),
    ] = False,
    md5: Annotated[
        str,
        typer.Option(help="Expected md5 of the ZIP. Default: Zenodo's."),
    ] = ZENODO_MD5,
):
    """
    Download and extract the MIHIC dataset from Zenodo.

    Downloads MIHIC_dataset.zip (~7.6 GB) and extracts it into output_dir.
    """
    output_dir_path = Path(output_dir)
    output_dir_path.mkdir(parents=True, exist_ok=True)
    zip_path = output_dir_path / "MIHIC_dataset.zip"

    if zip_path.exists() and zipfile.is_zipfile(zip_path):
        # Lets a zip fetched elsewhere (e.g. scp'd in from a machine that
        # actually has internet access to zenodo.org -- some clusters' proxy
        # allowlists don't cover it even when pypi.org/huggingface.co are
        # fine) be extracted without re-downloading 7.6GB.
        logger.info(
            f"{zip_path} already present and valid -- skipping download."
        )
    else:
        # Download with streaming progress bar.
        logger.info(f"Downloading MIHIC dataset from {url}...")
        response = requests.get(url, stream=True, timeout=60)
        response.raise_for_status()

        total = int(response.headers.get("content-length", 0))
        written = 0
        with (
            open(zip_path, "wb") as f,
            tqdm(
                total=total,
                unit="B",
                unit_scale=True,
                desc="MIHIC_dataset.zip",
            ) as bar,
        ):
            for chunk in response.iter_content(chunk_size=1 << 20):
                f.write(chunk)
                written += len(chunk)
                bar.update(len(chunk))

        # A dropped connection mid-stream (e.g. an SSH session that got cut)
        # can end the loop above without raising -- `requests` doesn't
        # detect a truncated body on its own, so without this check the
        # corrupt zip is only discovered several commands later as a
        # confusing `zipfile.BadZipFile: File is not a zip file`.
        if total and written != total:
            zip_path.unlink()
            raise RuntimeError(
                f"Download incomplete: got {written} of {total} bytes "
                f"({zip_path} removed). Re-run the download, ideally inside "
                "screen/tmux or a batch job so a dropped connection doesn't "
                "truncate it again."
            )

        logger.info(f"Download complete: {zip_path}.")

        if not zipfile.is_zipfile(zip_path):
            raise RuntimeError(
                f"{zip_path} is not a valid ZIP file despite matching the "
                "expected size -- the download was corrupted in transit. "
                "Delete it and re-run the download."
            )

    _check_md5(zip_path, md5)

    # Extract via the system `unzip` binary instead of Python's `zipfile`
    # module -- much faster on this ~7.6GB archive, and it sidesteps a
    # duplicate `train` directory entry (missing its trailing slash, right
    # after the real `train/` entry) that made `zipfile` misclassify it as
    # a file and crash with `IsADirectoryError`. `unzip`'s own zip-bomb
    # heuristic flags that same duplicate entry as "overlapped components"
    # and refuses to extract by default -- a false positive for this
    # legitimate dataset, so it's disabled here.
    logger.info(f"Extracting to {output_dir_path}...")
    staging_dir = output_dir_path / "_extract_staging"
    staging_dir.mkdir(parents=True, exist_ok=True)
    # Not `check=True`: the duplicate `train` entry above is a phantom
    # bookkeeping artifact (no real data), but `unzip` still exits non-zero
    # when it can't "overwrite" it (already a directory from the proper
    # `train/` entry) even though every real file extracts fine around it.
    # The completeness check below -- not this exit code -- is what
    # actually decides whether the extraction succeeded.
    result = subprocess.run(
        ["unzip", "-q", "-o", str(zip_path), "-d", str(staging_dir)],
        env={**os.environ, "UNZIP_DISABLE_ZIPBOMB_DETECTION": "TRUE"},
    )
    if result.returncode != 0:
        logger.warning(
            f"unzip exited with code {result.returncode} -- verifying "
            "completeness below rather than treating this as fatal."
        )
    # Locate wherever `train/` actually ended up and treat its parent as
    # the true dataset root, rather than assuming a fixed nesting depth --
    # the archive wraps train/val/test in a top-level folder *and* a
    # `dataset/` subfolder (two levels), so hardcoding "strip exactly one
    # component" would silently leave every file one directory too deep.
    try:
        split_parent = next(
            p.parent for p in staging_dir.rglob("train") if p.is_dir()
        )
    except StopIteration:
        raise RuntimeError(
            f"No `train` directory found anywhere under {staging_dir} "
            "after extraction -- the archive's layout may have changed."
        ) from None
    for item in split_parent.iterdir():
        shutil.move(str(item), str(output_dir_path / item.name))
    shutil.rmtree(staging_dir)

    # Verify every expected image actually landed on disk. Extracting
    # ~310K small files onto a networked filesystem (e.g. Lustre on an
    # HPC cluster) is slow enough that an interrupted session (dropped
    # SSH, walltime limit) can leave it silently partial -- generate_mihic()
    # only checks that *some* images exist, and metadata.csv is often a
    # pre-generated file (committed to the repo) rather than rebuilt from
    # what's actually on disk, so a partial extraction otherwise surfaces
    # hours later as a cryptic `FileNotFoundError` deep in a DataLoader
    # worker instead of here, right after extraction.
    extracted_count = sum(1 for _ in output_dir_path.glob("*/*/*.png"))
    logger.info(f"Extraction complete: {extracted_count} images found.")

    metadata_path = _default_metadata_path()
    if metadata_path.exists():
        # -1 for the header row.
        expected_count = len(metadata_path.read_text().splitlines()) - 1
        if extracted_count != expected_count:
            raise RuntimeError(
                f"Extracted {extracted_count} images but {metadata_path} "
                f"lists {expected_count} -- the extraction is incomplete "
                "(interrupted unzip, or a disk quota hit partway through). "
                f"Delete {output_dir_path} and re-run the download, ideally "
                "inside screen/tmux or a batch job so it can't be cut off."
            )

    if not keep_zip:
        zip_path.unlink()
        logger.info("ZIP file removed.")


if __name__ == "__main__":
    app()
