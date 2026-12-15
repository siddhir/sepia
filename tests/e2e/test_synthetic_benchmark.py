"""The benchmark end to end: one dataset of every task family, on synthetic data.

`test_synthetic_benchmark` runs `leaderboard.benchmark.benchmark()`, the
function behind `python leaderboard/benchmark.py`, on `master_fake.yaml`
with `tiny_backbone`, one dataset per family, from an empty tree (no
dataset, no feature cache, no `.env`), on the CPU the fake master names:
the command `docs/quickstart.md` gives a newcomer. It checks that the run
wrote one `final_results.json`, in which the board's own reader
(`leaderboard.ranking.explode_pair_metrics`) finds the family's primary
metric, recorded as a run on synthetic data (`use_fake`) so that it can
never reach the leaderboard, within `CAP_SECONDS`.

It is marked `slow` and runs only under `-m slow` (`tests/e2e/conftest.py`),
as `.github/workflows/synthetic-benchmark.yml` runs it. The two quick tests
above it run everywhere.
"""

import json
import time

import pytest

import leaderboard.benchmark as lb
import sepia.utils
from docs.leaderboard.metadata import TASK_TYPE
from leaderboard.ranking import (
    MasterConfigHelper,
    explode_pair_metrics,
    result_exclusion_reason,
)
from sepia.utils import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
MASTER_FAKE = REPO_ROOT / "leaderboard" / "configs" / "master_fake.yaml"

#: One dataset per task family of `docs/leaderboard/metadata.py:TASK_TYPE`,
#: the quickest of the family's synthetic runs, and the metric the board
#: ranks it on (`leaderboard/ranking.py:_PRIMARY_METRIC_OVERRIDES`).
TASK_FAMILIES: dict[str, tuple[str, str]] = {
    "Tile classification": ("mihic", "balanced_accuracy"),
    "Tile regression": ("lysto_256", "qwk"),
    "WSI classification": ("hancock", "auroc"),
    "WSI regression": ("msk_lung_pdl1", "spearman"),
    "Segmentation": ("cish", "dice"),
    "Instance segmentation": ("lynsec_256_20X", "mpq"),
    "Point detection": ("endonuke", "mf1"),
}

#: Cap on one case's wall clock. The slowest, cish, takes about 80 s on a
#: laptop CPU; a CI runner has fewer and slower cores. the workflow caps
#: the whole job as well.
CAP_SECONDS = 15 * 60


def test_every_family_has_a_dataset():
    assert set(TASK_FAMILIES) == set(TASK_TYPE.values()) - {"Survival"}
    for family, (dataset, _) in TASK_FAMILIES.items():
        assert TASK_TYPE[dataset] == family, dataset


def test_every_family_reads_a_synthetic_split():
    """A split manifest of real sample ids stops a synthetic run at the
    split, so every manifest these runs read must be a fake one, under
    data/in/fake/ (`leaderboard/configs/build_master_fake.py`).
    """
    master = lb._load_leaderboard_config(MASTER_FAKE)
    fake_inputs = REPO_ROOT / "data" / "in" / "fake"
    for dataset, _ in TASK_FAMILIES.values():
        cfg = lb._build_dataset_config(dataset, master)
        for key, value in lb._manifest_paths(cfg):
            assert Path(str(value)).is_relative_to(fake_inputs), (
                dataset,
                key,
                value,
            )


@pytest.fixture
def fresh_clone(tmp_path, monkeypatch):
    """An empty tree for the datasets, the features and the run outputs.

    All three follow `sepia.utils.resolve_output_dir`: the datasets when a
    config is loaded (`!output`), the features and the run outputs through
    `leaderboard.benchmark.OUTPUT_DIR`, fixed at import. The exported
    OUTPUT_DIR, the module global and `sepia.utils.REPO_ROOT` (with no `.env`
    beside it) all name one empty directory: a fresh clone's
    `<repo>/data/out`.
    """
    out = tmp_path / "data" / "out"
    monkeypatch.setattr(sepia.utils, "REPO_ROOT", tmp_path)
    monkeypatch.setattr(lb, "OUTPUT_DIR", out)
    monkeypatch.setenv("OUTPUT_DIR", str(out))
    monkeypatch.delenv(lb.DEVICE_ENV, raising=False)
    return out


@pytest.mark.slow
@pytest.mark.parametrize("family", sorted(TASK_FAMILIES))
def test_synthetic_benchmark(family, fresh_clone):
    dataset, metric = TASK_FAMILIES[family]

    start = time.monotonic()
    lb.benchmark(
        dataset=dataset, model="tiny_backbone", config_path=MASTER_FAKE
    )
    elapsed = time.monotonic() - start

    config = lb._build_dataset_config(
        dataset, lb._load_leaderboard_config(MASTER_FAKE)
    )
    data_dir = Path(config["dataset"]["data_dir"])
    assert data_dir.is_relative_to(fresh_clone / "datasets")
    assert data_dir.name.endswith("_fake")
    assert any(data_dir.iterdir()), f"nothing generated in {data_dir}"

    results = sorted(
        (fresh_clone / "results_fake" / dataset / "tiny_backbone").rglob(
            "final_results.json"
        )
    )
    assert len(results) == 1, results
    # Read as the board reads a result (`docs/leaderboard/build_data.py`): a
    # single split writes bare metric keys, a k-fold run `test_*` ones.
    rows = explode_pair_metrics(
        "tiny_backbone",
        dataset,
        json.loads(results[0].read_text()),
        MasterConfigHelper(REPO_ROOT),
    )
    (row,) = [r for r in rows if r["dataset"] == dataset]
    assert row["primary_metric_name"] == metric
    # A number, NaN allowed: noise images and an untrained backbone can
    # leave a rank correlation undefined; a missing key is None here.
    assert isinstance(row["primary_metric_value"], (int, float)), row
    assert (
        result_exclusion_reason(json.loads(results[0].read_text()))
        == "use_fake: true (synthetic data)"
    )
    assert elapsed < CAP_SECONDS, f"{dataset} took {elapsed:.0f} s"
