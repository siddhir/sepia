import numpy as np
import pandas as pd
from loguru import logger
from PIL import Image
from sklearn.model_selection import train_test_split
from tqdm import tqdm

from leaderboard.datasets.metadata_path import (
    default_metadata_path,
    enrich_metadata_path,
)
from leaderboard.datasets.synthetic import mark_synthetic, synthetic_mode
from sepia.utils import Path

HER2_CLASSES = ["0", "1+", "2+", "3+"]

# Class folder names on disk.
_CLASS_FOLDERS = {
    "0": "class_0",
    "1+": "class_1+",
    "2+": "class_2+",
    "3+": "class_3+",
}

_SPLIT_FOLDER_MAP = {
    "train_data_wsi": "train",
    "val_data_wsi": "val",
    "test_data_wsi": "test",
}
_CLASS_FOLDER_TO_LABEL = {v: k for k, v in _CLASS_FOLDERS.items()}

# Frozen validation split defaults; changing them changes the benchmark.
_DEFAULT_VAL_SIZE = 0.2
_DEFAULT_SEED = 42


def step1_generate_fake_data(data_dir: Path, nb_samples: int = 100):
    """Create seeded 1024x1024 HER2-IHC-40x PNGs for an explicit fake run.

    Marks the directory before writing images; leaves metadata to step 2.
    Uses a local RNG seeded at 42 without changing numpy's global state.
    """
    mark_synthetic(data_dir)
    rng = np.random.default_rng(42)

    train_end = int(nb_samples * 0.65)
    val_end = int(nb_samples * 0.81)

    for i in tqdm(
        range(nb_samples), desc="Generating fake HER2-IHC-40x images"
    ):
        if i < train_end:
            split_folder = "train_data_wsi"
        elif i < val_end:
            split_folder = "val_data_wsi"
        else:
            split_folder = "test_data_wsi"
        cls = HER2_CLASSES[i % len(HER2_CLASSES)]

        image_dir = data_dir / split_folder / _CLASS_FOLDERS[cls]
        image_dir.mkdir(parents=True, exist_ok=True)

        img_array = rng.integers(0, 256, (1024, 1024, 3), dtype=np.uint8)
        class_idx = HER2_CLASSES.index(cls)
        base_color = int(255 * class_idx / len(HER2_CLASSES))
        img_array[:, :, 0] = (
            img_array[:, :, 0] * 0.5 + base_color * 0.5
        ).astype(np.uint8)
        Image.fromarray(img_array).save(image_dir / f"her2_{i:04d}.png")

    logger.info(f"Fake images generated: {nb_samples} samples at {data_dir}.")


def _default_metadata_path(
    data_dir: Path | str | None = None,
    metadata_name: str = "metadata.csv",
) -> Path:
    """Resolve metadata beside configured images, or use the repo fallback."""
    return default_metadata_path("her2_ihc_40x", data_dir, metadata_name)


def enrich_her2_ihc_40x_config(config: dict) -> dict:
    """Supply dataset.metadata_path; see enrich_metadata_path."""
    return enrich_metadata_path(config, "her2_ihc_40x")


def step2_generate_metadata(
    data_dir: Path,
    image_paths: list[Path],
    metadata_path: Path,
    val_size: float = _DEFAULT_VAL_SIZE,
    seed: int = _DEFAULT_SEED,
):
    """Write relative-path IDs and image paths, with labels from class folders.

    Preserve existing splits when val_data_wsi/ images exist; otherwise reserve
    val_size of train with class stratification and seed. No patient/slide
    key is available, so related tiles can span train and validation.
    """
    has_val = any(Path(p).parts[-3] == "val_data_wsi" for p in image_paths)

    records = []
    for image_path in tqdm(image_paths, desc="Building metadata"):
        image_path = Path(image_path)
        split_folder = image_path.parts[-3]
        class_folder = image_path.parts[-2]
        rel_path = image_path.relative_to(data_dir)
        records.append({
            "id": rel_path.with_suffix("").as_posix(),
            "split": _SPLIT_FOLDER_MAP.get(split_folder, "train"),
            "class": _CLASS_FOLDER_TO_LABEL.get(class_folder, class_folder),
            "image_path": rel_path.as_posix(),
        })

    records.sort(key=lambda r: r["id"])  # noqa
    df = pd.DataFrame(records)

    if not has_val:
        # No patient/slide key: related tiles may span train and validation.
        train_df = df[df["split"] == "train"]
        _, val_idx = train_test_split(
            train_df.index,
            test_size=val_size,
            random_state=seed,
            stratify=train_df["class"],
        )
        df.loc[val_idx, "split"] = "val"

    n_train = (df["split"] == "train").sum()
    n_val = (df["split"] == "val").sum()
    n_test = (df["split"] == "test").sum()

    metadata_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(metadata_path, index=False)
    logger.info(
        f"metadata.csv generated: train={n_train}, val={n_val}, "
        f"test={n_test} at {metadata_path}."
    )


def generate_her2_ihc_40x(config: dict | None = None):
    """Prepare HER2-IHC-40x metadata, generating images only with use_fake: true.

    Paths are config["dataset"]["data_dir"] and ["metadata_path"]. Without
    them, defaults are <repo>/data/out/datasets/her2_ihc_40x/dataset and
    <repo>/data/out/datasets/her2_ihc_40x/metadata.csv. The benchmark's config
    enricher instead derives missing metadata_path beside configured images.

    Reject marked synthetic data in real mode before the metadata-exists
    short circuit. Otherwise existing metadata skips all work; existing
    images are reused without relabeling them as synthetic. Missing images
    require top-level use_fake: true or raise FileNotFoundError with download
    instructions. Missing metadata is built from {split}_data_wsi/{class_X}/*.png.
    """
    logger.info("Generating HER2-IHC-40x dataset.")

    config = config or {}
    data_dir = config.get("dataset", {}).get("data_dir")
    metadata_path = config.get("dataset", {}).get("metadata_path")

    if data_dir is None:
        root = Path(__file__).parent.parent.parent.parent
        data_dir = (
            root / "data" / "out" / "datasets" / "her2_ihc_40x" / "dataset"
        )
        data_dir.mkdir(parents=True, exist_ok=True)
        logger.warning(f"Data will be downloaded in {str(data_dir)}")
    else:
        data_dir = Path(data_dir)

    if metadata_path is None:
        metadata_path = _default_metadata_path()
        logger.warning(f"Metadata will be written at {str(metadata_path)}.")
    else:
        metadata_path = Path(metadata_path)

    use_fake: bool = synthetic_mode(config, data_dir)

    logger.info(f"data_dir: {data_dir}, use_fake: {use_fake}.")

    if metadata_path.exists():
        logger.info("HER2-IHC-40x metadata already exists, skipping.")
        return

    logger.info("Looking for images...")
    image_paths = list(data_dir.glob("*_data_wsi/*/*.png"))
    if use_fake:
        if not any(image_paths):
            step1_generate_fake_data(data_dir, nb_samples=50)
            image_paths = list(data_dir.glob("*_data_wsi/*/*.png"))
    else:
        if not any(image_paths):
            raise FileNotFoundError(
                f"Real HER2-IHC-40x data not found in {data_dir}.\n"
                "Download and extract the dataset first:\n"
                "  python -m scripts.download.her2_ihc_40x"
                f" --output-dir {data_dir}"
            )
    if not metadata_path.exists():
        step2_generate_metadata(
            data_dir=data_dir,
            image_paths=image_paths,
            metadata_path=metadata_path,
        )

    logger.info("HER2-IHC-40x dataset generation finished.")


if __name__ == "__main__":
    generate_her2_ihc_40x()
