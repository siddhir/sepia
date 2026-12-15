"""`runner.save_checkpoint: true` must produce a file per (fold, seed).

Two ways it could silently produce less than that are checked here:

* `_run_kfold` must call `save_checkpoint` itself, not only
  `_run_single_split`: the k-fold datasets that ask for checkpoints
  (`adel`, `msk_lung_pdl1`, `impress_her2_pcr`) would otherwise get no
  warning and no file.
* Every seed's state is saved under its own filename. Every dataset config
  sets `n_models_per_split: 3`, so writing `model_states[0]` under one
  name would discard two of every three seeds.

This module runs a REAL `Runner` end to end over a small k-fold dataset
(2 folds x 3 seeds) with a real `BenchmarkLogger` writing to `tmp_path`,
and inspects what is on disk afterwards. It is an integration test on
purpose: a call that is never made cannot be caught by a unit test of
the callee.
"""

import json

import pytest
import torch
from torch.utils.data import Dataset

from sepia.datasets.statistics import LabelStats
from sepia.logging import BenchmarkLogger
from sepia.model.offline import OfflineModel
from sepia.runner import (
    DataloaderConfig,
    OptimizerConfig,
    Runner,
    RunnerConfig,
)
from sepia.tasks.tile_classification import TileClassificationTask

NB_FOLDS = 2
NB_SEEDS = 3
FEATURE_DIM = 8
CLASS_NAMES = ["Tumor", "Stroma"]


class _FeatureDataset(Dataset):
    """Pre-extracted-feature samples carrying the `sample_id` join key,
    exactly as `FeaturesDataset.__getitem__` builds them.
    """

    def __init__(self, sample_ids: list[str], seed: int):
        self._ids = sample_ids
        generator = torch.Generator().manual_seed(seed)
        self._features = torch.randn(
            len(sample_ids), FEATURE_DIM, generator=generator
        )
        # A learnable signal, so training does something and early
        # stopping has a real best epoch to pick.
        self._labels = (self._features[:, 0] > 0).long()

    def __len__(self) -> int:
        return len(self._ids)

    def __getitem__(self, idx: int) -> dict:
        return {
            "sample_id": self._ids[idx],
            "sample_index": idx,
            "features": self._features[idx],
            "label": self._labels[idx],
        }


class _NoopRawDataset:
    """The `dataset.dataset` the Runner installs transforms on."""

    def set_initial_transform(self, transform):
        pass

    def suppress_model_transform(self):
        pass

    def set_final_transform(self, transform):
        pass

    def set_augmentations_transform(self, transform):
        pass


class _KFoldDataset:
    """A `BenchmarkBaseDataset`-shaped k-fold dataset: per-fold train/val
    plus one fixed test split, which is the `adel` / `msk_lung_pdl1` /
    `impress_her2_pcr` layout.
    """

    is_kfold = True
    nb_folds = NB_FOLDS
    available_splits = ["train", "val", "test"]
    outer_folds = None

    def __init__(self):
        self.dataset = _NoopRawDataset()
        self._splits = {
            ("train", 0): _FeatureDataset(
                [f"train_f0_{i}" for i in range(24)], seed=10
            ),
            ("val", 0): _FeatureDataset(
                [f"val_f0_{i}" for i in range(8)], seed=11
            ),
            ("train", 1): _FeatureDataset(
                [f"train_f1_{i}" for i in range(24)], seed=12
            ),
            ("val", 1): _FeatureDataset(
                [f"val_f1_{i}" for i in range(8)], seed=13
            ),
            ("test", None): _FeatureDataset(
                [f"test_{i}" for i in range(10)], seed=14
            ),
        }

    def get_split(self, split: str, fold: int | None = None):
        if split == "test":
            return self._splits[("test", None)]
        return self._splits[(split, fold or 0)]

    def get_stats(self, stats_computer=None, split="train", fold=None):
        return LabelStats(
            nb_classes=2,
            class_counts=torch.tensor([12, 12]),
            class_weights=torch.tensor([1.0, 1.0]),
            label_to_idx={name: i for i, name in enumerate(CLASS_NAMES)},
            idx_to_label=list(CLASS_NAMES),
        )


@pytest.fixture
def kfold_run(tmp_path):
    """One completed k-fold run; returns (final_metrics, run_dir)."""
    task = TileClassificationTask(
        head_config={
            "in_features": FEATURE_DIM,
            "hidden_dims": [4],
            "dropout": 0.0,
        },
        device="cpu",
    )
    model = OfflineModel(task=task)
    blogger = BenchmarkLogger(experiment_name="kfold_ckpt", output_dir=tmp_path)
    runner = Runner(
        dataset=_KFoldDataset(),
        task=task,
        model=model,
        logger=blogger,
        dataloader_config=DataloaderConfig(batch_size=8, num_workers=0),
        optimizer_config=OptimizerConfig(optimizer_class="Adam", lr=1e-2),
        runner_config=RunnerConfig(
            max_epochs=2,
            nb_steps=20,
            device="cpu",
            monitor_metric="loss",
            monitor_mode="min",
            n_models_per_split=NB_SEEDS,
            save_checkpoint=True,
        ),
    )
    final = runner.run()
    return final, blogger.run_dir


# ==============================================================================
# Checkpoints
# ==============================================================================


class TestCheckpointPerFoldSeed:
    def test_one_checkpoint_exists_for_every_fold_and_seed(self, kfold_run):
        _, run_dir = kfold_run

        files = sorted(p.name for p in (run_dir / "checkpoints").iterdir())

        # `_train_seeded_models` computes seed = fold * n_models +
        # model_idx, so fold 0 gets seeds 0-2 and fold 1 gets seeds 3-5.
        assert files == [
            "fold0_seed0.pt",
            "fold0_seed1.pt",
            "fold0_seed2.pt",
            "fold1_seed3.pt",
            "fold1_seed4.pt",
            "fold1_seed5.pt",
        ]
        assert len(files) == NB_FOLDS * NB_SEEDS

    def test_the_checkpoints_hold_genuinely_different_weights(self, kfold_run):
        """A file per (fold, seed) is only worth having if the seeds are
        actually distinct, not seed 0 saved three times.
        """
        _, run_dir = kfold_run

        heads = []
        for path in sorted((run_dir / "checkpoints").iterdir()):
            state = torch.load(path, weights_only=True)
            key = next(k for k in state if k.endswith("weight"))
            heads.append(state[key])

        for i in range(len(heads)):
            for j in range(i + 1, len(heads)):
                assert not torch.equal(heads[i], heads[j]), (
                    f"checkpoints {i} and {j} are identical"
                )

    def test_a_checkpoint_reloads_onto_a_fresh_model(self, kfold_run):
        """Trainable-only means `strict=False`; the head keys must all be
        there and must all be consumed.
        """
        _, run_dir = kfold_run
        state = torch.load(
            run_dir / "checkpoints" / "fold1_seed5.pt", weights_only=True
        )

        task = TileClassificationTask(
            head_config={
                "in_features": FEATURE_DIM,
                "hidden_dims": [4],
                "dropout": 0.0,
            },
            device="cpu",
        )
        task.setup(
            LabelStats(
                nb_classes=2,
                class_counts=torch.tensor([1, 1]),
                class_weights=torch.tensor([1.0, 1.0]),
                label_to_idx={n: i for i, n in enumerate(CLASS_NAMES)},
                idx_to_label=list(CLASS_NAMES),
            )
        )
        fresh = OfflineModel(task=task)
        _ = fresh.head

        missing, unexpected = fresh.load_state_dict(state, strict=False)

        assert unexpected == []
        assert missing == []

    def test_model_pt_is_still_written_at_the_run_root(self, kfold_run):
        """`_run_kfold` writes one too, so a checkpoint reader finds it on
        the k-fold datasets as on single-split ones.
        """
        _, run_dir = kfold_run

        assert (run_dir / "model.pt").exists()


# ==============================================================================
# Per-sample predictions
# ==============================================================================


class TestPredictionsPerFoldSeed:
    def test_train_val_and_test_are_all_stored(self, kfold_run):
        _, run_dir = kfold_run

        files = {p.name for p in (run_dir / "predictions").glob("*.parquet")}

        # train/val/test: one table per (fold, seed). No ensemble table:
        # there is no probability ensembling; the headline number is the
        # mean of the per-model scores.
        for fold, seeds in ((0, (0, 1, 2)), (1, (3, 4, 5))):
            for seed in seeds:
                for split in ("train", "val", "test"):
                    assert (
                        f"{split}__fold{fold}__seed{seed}.parquet" in files
                    ), f"missing {split} fold{fold} seed{seed}"
        assert "test__ensemble.parquet" not in files

    def test_rows_carry_the_sample_id_join_key(self, kfold_run):
        import pandas as pd

        _, run_dir = kfold_run
        frame = pd.read_parquet(
            run_dir / "predictions" / "test__fold0__seed0.parquet"
        )

        assert sorted(frame["sample_id"]) == sorted(
            f"test_{i}" for i in range(10)
        )
        assert set(frame.columns) >= {
            "sample_id",
            "split",
            "fold",
            "seed",
            "preds",
            "targets",
            "probs",
        }

    def test_train_predictions_cover_the_whole_split(self, kfold_run):
        """The reason train gets its own inference pass rather than reusing
        the last training epoch's accumulator: under a step budget that
        one covers only part of the split.
        """
        import pandas as pd

        _, run_dir = kfold_run
        frame = pd.read_parquet(
            run_dir / "predictions" / "train__fold1__seed3.parquet"
        )

        assert sorted(frame["sample_id"]) == sorted(
            f"train_f1_{i}" for i in range(24)
        )

    def test_two_seeds_predictions_join_on_sample_id(self, kfold_run):
        import pandas as pd

        _, run_dir = kfold_run
        base = run_dir / "predictions"
        seed0 = pd.read_parquet(base / "test__fold0__seed0.parquet")
        seed1 = pd.read_parquet(base / "test__fold0__seed1.parquet")

        merged = seed0.merge(seed1, on="sample_id", suffixes=("_0", "_1"))

        assert len(merged) == 10
        # Same ground truth on both sides -- the join is sound.
        assert (merged["targets_0"] == merged["targets_1"]).all()

    def test_the_label_map_is_stored_beside_them(self, kfold_run):
        """An integer `preds` column is uninterpretable without it, and
        the mapping is built at runtime from the split's label alphabet.
        """
        _, run_dir = kfold_run

        metadata = json.loads(
            (run_dir / "predictions" / "metadata.json").read_text()
        )
        assert metadata["idx_to_label"] == CLASS_NAMES
        assert metadata["task"] == "TileClassificationTask"


# ==============================================================================
# Per-fold / per-seed metric values
# ==============================================================================


class TestPerModelMetricsSurvive:
    def test_every_fold_seed_value_behind_the_aggregate_is_kept(
        self, kfold_run
    ):
        """`_aggregate_metrics` reduces 6 val dicts to one mean and one
        std. With only those you can run an unpaired comparison; a PAIRED
        per-seed ablation delta needs the 6 values, labelled.
        """
        final, run_dir = kfold_run

        stored = json.loads(
            (run_dir / "predictions" / "per_model_metrics.json").read_text()
        )
        by_scope = {block["scope"]: block["entries"] for block in stored}

        assert "val" in by_scope
        assert len(by_scope["val"]) == NB_FOLDS * NB_SEEDS
        assert [(e["fold"], e["seed"]) for e in by_scope["val"]] == [
            (0, 0),
            (0, 1),
            (0, 2),
            (1, 3),
            (1, 4),
            (1, 5),
        ]
        # And the aggregate the leaderboard reads is still there, unchanged.
        assert "val_accuracy_mean" in final
        assert "val_accuracy_std" in final

    def test_the_aggregate_is_reproducible_from_the_stored_values(
        self, kfold_run
    ):
        """The strongest form of "the summands survived": recomputing the
        mean from the stored list must land back on the reported number.
        """
        import numpy as np

        final, run_dir = kfold_run
        stored = json.loads(
            (run_dir / "predictions" / "per_model_metrics.json").read_text()
        )
        values = [
            entry["metrics"]["accuracy"]
            for block in stored
            if block["scope"] == "val"
            for entry in block["entries"]
        ]

        assert float(np.mean(values)) == pytest.approx(
            final["val_accuracy_mean"]
        )
        assert float(np.std(values, ddof=1)) == pytest.approx(
            final["val_accuracy_std"]
        )

    def test_test_side_per_seed_values_are_kept_too(self, kfold_run):
        final, run_dir = kfold_run
        stored = json.loads(
            (run_dir / "predictions" / "per_model_metrics.json").read_text()
        )
        scopes = {block["scope"] for block in stored}

        assert "test_seed" in scopes
        assert "test_accuracy_seed_mean" in final


# ==============================================================================
# Nothing above may change the numbers
# ==============================================================================


def test_final_metrics_stay_scalar_and_leaderboard_readable(kfold_run):
    """`leaderboard/ranking.py` walks `final_results.json`'s top level
    expecting every value to be a scalar metric. Storing predictions and
    per-seed values must not put a list up there. The one string is the
    label saying what an interval is over; a null is a
    metric that came out NaN.
    """
    final, run_dir = kfold_run

    def scalar(key, value):
        if key.endswith("_ci95_unit"):
            return isinstance(value, str)
        return value is None or isinstance(value, (int, float))

    for key, value in final.items():
        assert scalar(key, value), f"{key} -> {type(value)}"

    payload = json.loads((run_dir / "final_results.json").read_text())
    blocks = {"provenance", "per_model_metrics", "task_metadata", "predictions"}
    for key, value in payload.items():
        if key in blocks:
            continue
        assert scalar(key, value), f"{key} -> {type(value)}"


def test_every_stored_interval_recomputes_from_the_file(kfold_run):
    """Each `_ci95` in `final_results.json` names its unit
    and carries the n and std it was computed from, so a reader can check
    it. On plain k-fold the validation folds differ per fold, the test set
    does not.
    """
    from scipy.stats import t as student_t

    _, run_dir = kfold_run

    def reject(constant):
        raise ValueError(f"not JSON: {constant}")

    payload = json.loads(
        (run_dir / "final_results.json").read_text(), parse_constant=reject
    )
    intervals = [k for k in payload if k.endswith("_ci95")]
    assert intervals
    for key in intervals:
        unit = payload[f"{key}_unit"]
        n = payload[f"{key}_n"]
        std = payload[f"{key}_std"]
        assert unit == (
            "folds" if key.startswith("val_") else "folds_fixed_test"
        )
        assert n == NB_FOLDS and type(n) is int
        if payload[key] is None:
            # A metric this tiny run could not compute: null all the way.
            assert std is None
            continue
        assert payload[key] == pytest.approx(
            student_t.ppf(0.975, n - 1) * std / n**0.5, rel=1e-12
        )


def test_storing_can_be_switched_off_without_touching_the_metrics(tmp_path):
    """The budget levers: `store_predictions=False` must leave a run's
    metrics byte-identical, so turning it off is never a decision about
    the numbers.
    """

    def _run(**overrides):
        task = TileClassificationTask(
            head_config={
                "in_features": FEATURE_DIM,
                "hidden_dims": [4],
                "dropout": 0.0,
            },
            device="cpu",
        )
        blogger = BenchmarkLogger(
            experiment_name=f"toggle_{overrides.get('store_predictions')}",
            output_dir=tmp_path,
        )
        runner = Runner(
            dataset=_KFoldDataset(),
            task=task,
            model=OfflineModel(task=task),
            logger=blogger,
            dataloader_config=DataloaderConfig(batch_size=8, num_workers=0),
            optimizer_config=OptimizerConfig(optimizer_class="Adam", lr=1e-2),
            runner_config=RunnerConfig(
                max_epochs=2,
                nb_steps=20,
                device="cpu",
                monitor_metric="loss",
                monitor_mode="min",
                n_models_per_split=NB_SEEDS,
                save_checkpoint=False,
                **overrides,
            ),
        )
        return runner.run(), blogger.run_dir

    with_store, with_dir = _run(store_predictions=True)
    without_store, without_dir = _run(store_predictions=False)

    assert with_store == without_store
    assert list((with_dir / "predictions").glob("*.parquet"))
    assert not list((without_dir / "predictions").glob("*.parquet"))


def test_per_seed_metrics_are_kept_even_with_predictions_off(tmp_path):
    """The per-fold/per-seed metric values are ~1 KB and are the
    prerequisite for a paired ablation delta, so they are deliberately NOT
    gated on `store_predictions` -- only the parquet tables are. Same for
    the label map.
    """
    task = TileClassificationTask(
        head_config={
            "in_features": FEATURE_DIM,
            "hidden_dims": [4],
            "dropout": 0.0,
        },
        device="cpu",
    )
    blogger = BenchmarkLogger(experiment_name="nopred", output_dir=tmp_path)
    Runner(
        dataset=_KFoldDataset(),
        task=task,
        model=OfflineModel(task=task),
        logger=blogger,
        dataloader_config=DataloaderConfig(batch_size=8, num_workers=0),
        optimizer_config=OptimizerConfig(optimizer_class="Adam", lr=1e-2),
        runner_config=RunnerConfig(
            max_epochs=2,
            nb_steps=20,
            device="cpu",
            monitor_metric="loss",
            monitor_mode="min",
            n_models_per_split=NB_SEEDS,
            save_checkpoint=False,
            store_predictions=False,
        ),
    ).run()

    base = blogger.run_dir / "predictions"
    stored = json.loads((base / "per_model_metrics.json").read_text())
    values = [
        entry
        for block in stored
        if block["scope"] == "val"
        for entry in block["entries"]
    ]
    assert len(values) == NB_FOLDS * NB_SEEDS
    assert (
        json.loads((base / "metadata.json").read_text())["idx_to_label"]
        == CLASS_NAMES
    )
