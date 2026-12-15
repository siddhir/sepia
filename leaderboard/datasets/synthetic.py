"""Whether a dataset generator should produce synthetic data."""

from pathlib import Path


def wants_fake(config: dict) -> bool:
    """Return the explicit top-level use_fake boolean; missing/None means real.

    Reject non-booleans rather than treating a quoted "false" as true.
    """
    value = config.get("use_fake")
    if value is None:
        return False
    if not isinstance(value, bool):
        raise TypeError(
            f"use_fake must be true or false, got {value!r} "
            f"({type(value).__name__})."
        )
    return value


#: Distinguishes synthetic tiles from real data for every later reader.
SYNTHETIC_MARKER = ".sepia_synthetic"


def mark_synthetic(data_dir) -> None:
    """Mark data_dir immediately before a generator writes synthetic data.

    Create the directory if needed, including when cache/revision files
    already exist. Call from the fake-data step, not merely from fake mode.
    """
    data_dir = Path(data_dir)
    data_dir.mkdir(parents=True, exist_ok=True)
    (data_dir / SYNTHETIC_MARKER).write_text(
        "Synthetic data written by a use_fake run of Sepia. A real "
        "run (use_fake: false) refuses this directory.\n"
    )


def synthetic_mode(config: dict, data_dir) -> bool:
    """Resolve fake opt-in and refuse marked synthetic directories in real mode.

    Fake mode needs no network access.
    This check writes nothing. Generators mark only when writing fake data;
    reusing existing real images in fake mode must not relabel them.
    """
    use_fake = wants_fake(config)
    data_dir = Path(data_dir)
    marker = data_dir / SYNTHETIC_MARKER
    if not use_fake and marker.exists():
        raise RuntimeError(
            f"{data_dir} holds synthetic data: a use_fake run generated it "
            f"(marker {marker}). This run has use_fake: false and would "
            "score it as the real cohort. Point dataset.data_dir at the "
            "real data, or delete the directory and download the real data "
            "into it."
        )
    return use_fake
