from loguru import logger

from leaderboard.datasets.rumc_pdl1.generate_rumc_pdl1 import (
    _step_generate_fake_data,
)
from leaderboard.datasets.synthetic import synthetic_mode
from sepia.utils import Path

#: Single class: `nucleus`.
NB_CLASSES = 1


def generate_rumc_nuclei(config: dict | None = None) -> None:
    """Prepare RUMC nuclei under config["dataset"]["data_dir"].

    Only explicit top-level use_fake: true enables generation, skipped when
    *.parquet exists. Real mode rejects synthetic markers and requires
    parquets, otherwise raising FileNotFoundError with the preparation command.

    Reuse the RUMC PD-L1 builder with nb_classes=1 and prefix="rumc_nuclei"
    so all stored points fit the single nucleus channel.
    """
    logger.info("Generating RUMC nuclei dataset.")
    config = config or {}
    data_dir = config.get("dataset", {}).get("data_dir")

    if data_dir is None:
        root = Path(__file__).parent.parent.parent.parent
        data_dir = root / "data" / "out" / "datasets" / "rumc_nuclei"
    data_dir = Path(data_dir)

    use_fake: bool = synthetic_mode(config, data_dir)
    logger.info(f"data_dir: {data_dir}, use_fake: {use_fake}.")

    if use_fake:
        if not any(data_dir.glob("*.parquet")):
            _step_generate_fake_data(
                data_dir, nb_classes=NB_CLASSES, prefix="rumc_nuclei"
            )
    elif not any(data_dir.glob("*.parquet")):
        raise FileNotFoundError(
            f"Real RUMC nuclei data not found in {data_dir}.\n"
            "Download it first with:\n"
            "  python -m scripts.download.rumc_pdl1 download "
            f"--output-dir {data_dir} --repo-id wearewaiv/rumc_nuclei"
        )

    logger.info("RUMC nuclei dataset generation finished.")


if __name__ == "__main__":
    generate_rumc_nuclei()
