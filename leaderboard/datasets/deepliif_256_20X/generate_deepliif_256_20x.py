import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
from loguru import logger

from leaderboard.datasets.encoding import jpeg_bytes, npy_bytes
from leaderboard.datasets.synthetic import mark_synthetic, synthetic_mode
from sepia.utils import Path

TILE_SIZE = 256

# Deterministic usage assignment across 8 synthetic source images:
# 5 train, 2 val, 1 test -- keeps all three splits non-empty.
_FAKE_USAGE_CYCLE = (
    "train",
    "train",
    "train",
    "train",
    "train",
    "val",
    "val",
    "test",
)

_PARQUET_SCHEMA = pa.schema([
    pa.field(
        "image",
        pa.struct([
            pa.field("bytes", pa.binary()),
            pa.field("path", pa.string()),
        ]),
    ),
    pa.field("instance_map", pa.binary()),
    pa.field("class_map", pa.binary()),
    pa.field("sample_id", pa.string()),
    pa.field("source_id", pa.string()),
    pa.field("usage", pa.string()),
    pa.field("organ", pa.string()),
])


def _step_generate_fake_data(data_dir: Path, nb_source_images: int = 8) -> None:
    """Write one 256px tile per source, with negative and positive cells.

    Match the Hub mirror's whole-frame 512-to-256, 0.5mpp tiling.
    JPEG images and NPY instance/class maps retain the real schema.
    """
    mark_synthetic(data_dir)
    rng = np.random.default_rng(42)

    for i in range(nb_source_images):
        source_id = f"FakeOrgan_{i:03d}"
        usage = _FAKE_USAGE_CYCLE[i % len(_FAKE_USAGE_CYCLE)]

        image = rng.integers(0, 256, (TILE_SIZE, TILE_SIZE, 3), dtype=np.uint8)

        instance_map = np.zeros((TILE_SIZE, TILE_SIZE), dtype=np.int32)
        class_map = np.zeros((TILE_SIZE, TILE_SIZE), dtype=np.uint8)
        instance_map[20:40, 20:40] = 1  # negative cell
        class_map[20:40, 20:40] = 1
        instance_map[100:120, 100:120] = 2  # positive cell
        class_map[100:120, 100:120] = 2

        row = {
            "image": {"bytes": jpeg_bytes(image, quality=95), "path": ""},
            "instance_map": npy_bytes(instance_map),
            "class_map": npy_bytes(class_map),
            "sample_id": f"{source_id}_00000_00000",
            "source_id": source_id,
            "usage": usage,
            "organ": "FakeOrgan",
        }
        pq.write_table(
            pa.Table.from_pylist([row], schema=_PARQUET_SCHEMA),
            data_dir / f"{source_id}.parquet",
        )

    logger.info(
        f"Fake DeepLIIF-256-20X data generated: {nb_source_images} source images "
        f"x 1 tile at {data_dir}."
    )


def generate_deepliif_256_20x(config: dict | None = None) -> None:
    """Prepare DeepLIIF-256-20X under config["dataset"]["data_dir"].

    Only explicit top-level use_fake: true enables generation, skipped when
    *.parquet exists. Real mode rejects synthetic markers and requires
    parquets, otherwise raising FileNotFoundError with the preparation command.
    """
    logger.info("Generating DeepLIIF-256-20X dataset.")
    config = config or {}
    data_dir = config.get("dataset", {}).get("data_dir")

    if data_dir is None:
        root = Path(__file__).parent.parent.parent.parent
        data_dir = (
            root / "data" / "out" / "datasets" / "deepliif_256_20X" / "parquet"
        )
    data_dir = Path(data_dir)

    use_fake: bool = synthetic_mode(config, data_dir)
    logger.info(f"data_dir: {data_dir}, use_fake: {use_fake}.")

    if use_fake:
        if not any(data_dir.glob("*.parquet")):
            _step_generate_fake_data(data_dir)
    elif not any(data_dir.glob("*.parquet")):
        raise FileNotFoundError(
            f"Real DeepLIIF-256-20X data not found in {data_dir}.\n"
            "Download it first with:\n"
            "  python -m scripts.download.deepliif download "
            f"--output-dir {data_dir} --repo-id wearewaiv/deepliif_256_20X"
        )

    logger.info("DeepLIIF-256-20X dataset generation finished.")


if __name__ == "__main__":
    generate_deepliif_256_20x()
