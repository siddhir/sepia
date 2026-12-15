import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
from loguru import logger

from leaderboard.datasets.encoding import jpeg_bytes
from leaderboard.datasets.synthetic import mark_synthetic, synthetic_mode
from sepia.utils import Path

#: The real cohort's size: its config refuses a smaller tile.
TILE_SIZE = 256

#: 0 = CD3+ immune cell, 1 = tumour cell, 2 = other cell.
NB_CLASSES = 3

#: Matches the published Hub parquets (wearewaiv/pan_tumor_tlymph).
#: Store points; PanTumorTlymphDataset renders Gaussian heatmaps at load time.
_PARQUET_SCHEMA = pa.schema([
    pa.field(
        "image",
        pa.struct([
            pa.field("bytes", pa.binary()),
            pa.field("path", pa.string()),
        ]),
    ),
    pa.field("points_x", pa.list_(pa.float32())),
    pa.field("points_y", pa.list_(pa.float32())),
    pa.field("points_class", pa.list_(pa.int32())),
    pa.field("sample_id", pa.string()),
    pa.field("source_id", pa.string()),
    pa.field("indication", pa.string()),
    pa.field("usage", pa.string()),
    pa.field("annotation_source", pa.string()),
])

#: One parquet per synthetic source ROI, matching the real sharding. The
#: real split axis is reproduced in miniature: the consensus-annotated ROI
#: is test, the single-annotator ones are train/val, and more than one
#: indication is present so a stratification check has something to see.
_ROI_SPEC = [
    # (source_id, indication, usage, annotation_source)
    ("HNSCC_01", "HNSCC", "train", "single"),
    ("HNSCC_02", "HNSCC", "val", "single"),
    ("GC_01", "GC", "train", "single"),
    ("GC_02", "GC", "test", "consensus"),
]

_TILES_PER_ROI = 4


def _step_generate_fake_data(data_dir: Path) -> None:
    """Write one parquet per source ROI; each tile has one point per class.

    Point spacing permits exact round-trip detection without NMS merging.
    """
    mark_synthetic(data_dir)
    rng = np.random.default_rng(42)

    for source_id, indication, usage, annotation_source in _ROI_SPEC:
        records = []
        for tile_idx in range(_TILES_PER_ROI):
            image = rng.integers(
                0, 256, (TILE_SIZE, TILE_SIZE, 3), dtype=np.uint8
            )

            # Points on a coarse grid: >= 16px apart, well beyond any sane
            # nms_kernel_size, and never within 2px of the border.
            xs, ys, classes = [], [], []
            for k in range(NB_CLASSES):
                xs.append(float(8 + 16 * k))
                ys.append(float(8 + 16 * ((k + tile_idx) % 3)))
                classes.append(k)

            records.append({
                "image": {"bytes": jpeg_bytes(image, quality=95), "path": ""},
                "points_x": xs,
                "points_y": ys,
                "points_class": classes,
                "sample_id": f"{source_id}_{tile_idx:05d}_00000",
                "source_id": source_id,
                "indication": indication,
                "usage": usage,
                "annotation_source": annotation_source,
            })

        pq.write_table(
            pa.Table.from_pylist(records, schema=_PARQUET_SCHEMA),
            data_dir / f"{source_id}.parquet",
        )

    logger.info(
        f"Fake pan_tumor_tlymph data generated: {len(_ROI_SPEC)} ROIs "
        f"x {_TILES_PER_ROI} tiles at {data_dir}."
    )


def generate_pan_tumor_tlymph(config: dict | None = None) -> None:
    """Prepare pan-tumour T-lymphocyte under config["dataset"]["data_dir"].

    Only explicit top-level use_fake: true enables generation, skipped when
    *.parquet exists. Real mode rejects synthetic markers and requires
    parquets, otherwise raising FileNotFoundError with the preparation command.
    """
    logger.info("Generating pan_tumor_tlymph dataset.")
    config = config or {}
    data_dir = config.get("dataset", {}).get("data_dir")

    if data_dir is None:
        root = Path(__file__).parent.parent.parent.parent
        data_dir = root / "data" / "out" / "datasets" / "pan_tumor_tlymph"
    data_dir = Path(data_dir)

    use_fake: bool = synthetic_mode(config, data_dir)
    logger.info(f"data_dir: {data_dir}, use_fake: {use_fake}.")

    if use_fake:
        if not any(data_dir.glob("*.parquet")):
            _step_generate_fake_data(data_dir)
    elif not any(data_dir.glob("*.parquet")):
        raise FileNotFoundError(
            f"Real pan_tumor_tlymph data not found in {data_dir}.\n"
            "Download it first with:\n"
            "  python -m scripts.download.pan_tumor_tlymph download "
            f"--output-dir {data_dir} --repo-id wearewaiv/pan_tumor_tlymph"
        )

    logger.info("pan_tumor_tlymph dataset generation finished.")


if __name__ == "__main__":
    generate_pan_tumor_tlymph()
