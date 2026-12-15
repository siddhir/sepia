r"""
Download the HER2-IHC-40x dataset from Zenodo.

HER2-IHC-40x: A High-Resolution Histopathology Dataset for HER2 IHC Scoring in Breast Cancer
--------------------------------------------------------------------------------------------
Patch-level HER2 IHC scoring dataset (WSI-based split variant):
  107 WSIs, 9,940 patches (1024×1024 px) at 40× magnification.
  4 HER2 classes: 0, 1+, 2+, 3+.

Source: https://zenodo.org/records/15179608 (her2-ihc-40x-wsi.zip, 1.4 GB)

The WSI-based split ensures that all patches from a given WSI are
assigned to either train or test — no patch leakage between splits.

The outer ZIP contains two inner ZIPs that are extracted in a second
pass:
  her2-ihc-40x-wsi.zip
  └── WSI-based-dataset/
      ├── train_data_wsi.zip  →  train_data_wsi/{class_X}/*.png
      └── test_data_wsi.zip   →  test_data_wsi/{class_X}/*.png

Expected layout after extraction:

    {output_dir}/
    ├── train_data_wsi/
    │   ├── class_0/
    │   ├── class_1+/
    │   ├── class_2+/
    │   └── class_3+/
    └── test_data_wsi/
        ├── class_0/
        ├── class_1+/
        ├── class_2+/
        └── class_3+/

Usage
-----
    python -m scripts.download.her2_ihc_40x \
    --output-dir data/out/datasets/her2_ihc_40x
"""

import hashlib
import zipfile
from typing import Annotated

import typer
from loguru import logger
from tqdm import tqdm

from sepia.utils import Path

ZENODO_URL = "https://zenodo.org/records/15179608/files/her2-ihc-40x-wsi.zip"
#: As https://zenodo.org/api/records/15179608 lists it.
ZENODO_MD5 = "b34b004628283e41b6f2fc9df1f64f0c"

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
    substituted file before ~1.5 GB of it is extracted.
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


def _extract_inner_zip(zip_path: Path, dest_dir: Path, desc: str) -> None:
    """Extract a flat ZIP (class_X/ directly at root) into dest_dir."""
    dest_dir.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(str(zip_path)) as zf:
        for member in tqdm(zf.infolist(), desc=desc):
            dest = dest_dir / member.filename
            if member.is_dir():
                dest.mkdir(parents=True, exist_ok=True)
            else:
                dest.parent.mkdir(parents=True, exist_ok=True)
                dest.write_bytes(zf.read(member))


@app.command()
def download(
    output_dir: Annotated[
        str,
        typer.Option(help="Directory where the dataset will be extracted."),
    ],
    url: Annotated[
        str,
        typer.Option(help="URL of the HER2-IHC-40x ZIP archive."),
    ] = ZENODO_URL,
    keep_zip: Annotated[
        bool,
        typer.Option(help="Keep the ZIP files after extraction."),
    ] = False,
    md5: Annotated[
        str,
        typer.Option(help="Expected md5 of the ZIP. Default: Zenodo's."),
    ] = ZENODO_MD5,
):
    """
    Download and extract the HER2-IHC-40x dataset from Zenodo.

    Downloads her2-ihc-40x-wsi.zip (1.4 GB) and extracts the two nested
    ZIPs (train_data_wsi.zip / test_data_wsi.zip) into output_dir.
    """
    output_dir_path = Path(output_dir)
    output_dir_path.mkdir(parents=True, exist_ok=True)
    outer_zip_path = output_dir_path / "her2-ihc-40x-wsi.zip"

    logger.info(f"Downloading HER2-IHC-40x dataset from {url}...")
    response = requests.get(url, stream=True, timeout=60)
    response.raise_for_status()

    total = int(response.headers.get("content-length", 0))
    with (
        open(outer_zip_path, "wb") as f,
        tqdm(
            total=total,
            unit="B",
            unit_scale=True,
            desc="her2-ihc-40x-wsi.zip",
        ) as bar,
    ):
        for chunk in response.iter_content(chunk_size=1 << 20):
            f.write(chunk)
            bar.update(len(chunk))

    logger.info(f"Download complete: {outer_zip_path}.")
    _check_md5(outer_zip_path, md5)

    # Extract outer ZIP — yields WSI-based-dataset/{train,test}_data_wsi.zip.
    logger.info("Extracting outer ZIP...")
    inner_zip_dir = output_dir_path / "_inner_zips"
    with zipfile.ZipFile(outer_zip_path) as zf:
        for member in tqdm(zf.infolist(), desc="Outer ZIP"):
            parts = Path(member.filename).parts
            if len(parts) <= 1:
                continue  # skip root folder entry
            relative = Path(*parts[1:])
            dest = inner_zip_dir / relative
            if member.is_dir():
                dest.mkdir(parents=True, exist_ok=True)
            else:
                dest.parent.mkdir(parents=True, exist_ok=True)
                dest.write_bytes(zf.read(member))

    if not keep_zip:
        outer_zip_path.unlink()
        logger.info("Outer ZIP removed.")

    # Extract inner ZIPs into the final output directory.
    for split_name in ("train_data_wsi", "test_data_wsi"):
        inner_zip = inner_zip_dir / f"{split_name}.zip"
        if not inner_zip.exists():
            logger.warning(f"Inner ZIP not found: {inner_zip}")
            continue
        logger.info(f"Extracting {inner_zip.name}...")
        _extract_inner_zip(
            inner_zip,
            output_dir_path / split_name,
            desc=f"Extracting {split_name}",
        )
        if not keep_zip:
            inner_zip.unlink()

    # Remove the temporary inner-zips staging directory.
    if not keep_zip and inner_zip_dir.exists():
        # Not `f`: that name is already bound to the download's
        # `BufferedWriter` in this same function (`open(..., "wb") as f`).
        for stale_zip in inner_zip_dir.iterdir():
            stale_zip.unlink(missing_ok=True)
        inner_zip_dir.rmdir()
        logger.info("Inner ZIP removed.")

    logger.info("Extraction complete.")


if __name__ == "__main__":
    app()
