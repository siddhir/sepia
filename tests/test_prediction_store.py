"""What a run keeps beyond its aggregate metrics, and where it lands.

`OutputAccumulator` concatenates every per-sample tensor `postprocess`
produces and computes metrics from them; `Runner._aggregate_metrics`
reduces a list of per-model metric dicts to a mean and a `std(ddof=1)`.
Without the store, both would drop what they reduce, and a job killed by
a scheduler's wall clock before `close()` would persist nothing at all.

The three artifacts pinned here:

* `predictions/<split>__fold<F>__seed<S>.parquet` -- one row per sample,
  joinable on `sample_id`;
* `predictions/per_model_metrics.json` -- the individual per-fold and
  per-seed metric values behind each mean/std, labelled by (fold, seed) so
  a PAIRED ablation delta is computable;
* `predictions/metadata.json` -- `idx_to_label` and friends, without which
  an integer `preds` column is uninterpretable.

Plus the incremental flush that makes any of it survive a timeout.
"""

import json

import pandas as pd
import pytest
import torch
import torch.nn as nn

from sepia.accumulator import OutputAccumulator
from sepia.logging import (
    MAX_PREDICTION_COLUMNS,
    BenchmarkLogger,
    _per_sample_frame,
)
from sepia.runner import trainable_state_dict


@pytest.fixture
def blogger(tmp_path):
    return BenchmarkLogger(experiment_name="pred_store", output_dir=tmp_path)


# ==============================================================================
# OutputAccumulator: retain the tensors, harvest the join key
# ==============================================================================


class _IdentityTask:
    """`compute_metrics` that just reports the row count it was given."""

    def compute_metrics(self, outputs):
        return {"rows": float(len(outputs["preds"]))}


class TestOutputAccumulatorRetention:
    def test_default_still_drops_the_tensors(self):
        accumulator = OutputAccumulator()
        accumulator.update(
            outputs={"preds": torch.zeros(2)},
            batch={"sample_id": ["a", "b"]},
        )
        accumulator.compute(_IdentityTask())

        assert accumulator.per_sample is None
        assert accumulator.sample_ids == []

    def test_retaining_keeps_the_concatenated_tensors(self):
        accumulator = OutputAccumulator(retain_per_sample=True)
        accumulator.update(
            outputs={"preds": torch.tensor([1.0, 2.0])},
            batch={"sample_id": ["a", "b"]},
        )
        accumulator.update(
            outputs={"preds": torch.tensor([3.0])},
            batch={"sample_id": ["c"]},
        )
        metrics = accumulator.compute(_IdentityTask())

        # Metrics are unaffected by retention.
        assert metrics == {"rows": 3.0}
        assert accumulator.per_sample is not None
        assert accumulator.per_sample["preds"].tolist() == [1.0, 2.0, 3.0]
        assert accumulator.sample_ids == ["a", "b", "c"]

    def test_reset_clears_the_retained_tensors(self):
        accumulator = OutputAccumulator(retain_per_sample=True)
        accumulator.update(
            outputs={"preds": torch.zeros(1)}, batch={"sample_id": ["a"]}
        )
        accumulator.compute(_IdentityTask())
        accumulator.reset()

        assert accumulator.per_sample is None
        assert accumulator.sample_ids == []

    def test_a_non_tensor_output_does_not_crash_update(self):
        """`update` detaches tensors only, so a task adding a non-tensor
        to its `postprocess` output does not take the whole metric
        computation down.
        """
        accumulator = OutputAccumulator(retain_per_sample=True)
        accumulator.update(
            outputs={"preds": torch.zeros(2), "notes": ["x", "y"]},
            batch={"sample_id": ["a", "b"]},
        )
        accumulator.compute(_IdentityTask())

        assert set(accumulator.per_sample) == {"preds"}

    def test_a_batch_without_sample_id_falls_back_quietly(self):
        accumulator = OutputAccumulator(retain_per_sample=True)
        accumulator.update(outputs={"preds": torch.zeros(2)}, batch={})
        accumulator.compute(_IdentityTask())

        assert accumulator.sample_ids == []
        assert accumulator.per_sample is not None

    def test_tensor_sample_ids_are_coerced_to_strings(self):
        """Some synthetic datasets carry an integer id; the column type has
        to stay stable across batches for parquet.
        """
        accumulator = OutputAccumulator(retain_per_sample=True)
        accumulator.update(
            outputs={"preds": torch.zeros(2)},
            batch={"sample_id": torch.tensor([7, 8])},
        )

        assert accumulator.sample_ids == ["7", "8"]


# ==============================================================================
# _per_sample_frame: the shape rules, including the mask guard
# ==============================================================================


class TestPerSampleFrameShapeRules:
    def test_one_dimensional_tensor_becomes_one_column(self):
        frame = _per_sample_frame(
            {"preds": torch.tensor([1.0, 2.0])}, ["a", "b"]
        )

        assert list(frame.columns) == ["sample_id", "preds"]
        assert frame["preds"].tolist() == [1.0, 2.0]

    def test_two_dimensional_tensor_fans_out_per_column(self):
        frame = _per_sample_frame(
            {"probs": torch.tensor([[0.1, 0.9], [0.8, 0.2]])}, ["a", "b"]
        )

        assert list(frame.columns) == ["sample_id", "probs_0", "probs_1"]
        assert frame["probs_1"].tolist() == pytest.approx([0.9, 0.2])

    def test_a_dense_map_is_refused(self):
        """The guard that stands between this and a ~92 TB mask dump. A
        task returning (N, H, W) must lose that column, not write it.
        """
        frame = _per_sample_frame(
            {"preds": torch.zeros(2), "mask": torch.zeros(2, 224, 224)},
            ["a", "b"],
        )

        assert list(frame.columns) == ["sample_id", "preds"]

    def test_a_wide_two_dimensional_tensor_is_refused(self):
        """A flattened mask would slip past the ndim rule; the column cap
        catches it.
        """
        frame = _per_sample_frame(
            {
                "preds": torch.zeros(2),
                "flat": torch.zeros(2, MAX_PREDICTION_COLUMNS + 1),
            },
            ["a", "b"],
        )

        assert list(frame.columns) == ["sample_id", "preds"]

    def test_a_mismatched_leading_dimension_is_dropped(self):
        frame = _per_sample_frame(
            {
                "preds": torch.zeros(3),
                "targets": torch.zeros(3),
                "scalar": torch.zeros(1),
            },
            ["a", "b", "c"],
        )

        assert set(frame.columns) == {"sample_id", "preds", "targets"}

    def test_missing_ids_fall_back_to_a_row_index(self):
        frame = _per_sample_frame({"preds": torch.zeros(2)}, None)

        assert list(frame.columns) == ["row", "preds"]
        assert frame["row"].tolist() == [0, 1]

    def test_wrong_length_ids_fall_back_to_a_row_index(self):
        frame = _per_sample_frame({"preds": torch.zeros(3)}, ["a"])

        assert list(frame.columns) == ["row", "preds"]

    def test_nothing_storable_returns_none(self):
        assert _per_sample_frame({"mask": torch.zeros(2, 8, 8)}, ["a"]) is None
        assert _per_sample_frame({}, ["a"]) is None


# ==============================================================================
# save_predictions: real parquet on disk, joinable
# ==============================================================================


class TestSavePredictions:
    def test_writes_one_readable_parquet_per_pass(self, blogger):
        path = blogger.save_predictions(
            tensors={
                "preds": torch.tensor([1.0, 0.0]),
                "targets": torch.tensor([1, 0]),
                "probs": torch.tensor([[0.2, 0.8], [0.7, 0.3]]),
            },
            sample_ids=["tile_a", "tile_b"],
            split="test",
            fold=2,
            seed=5,
        )

        assert path is not None
        assert path.name == "test__fold2__seed5.parquet"
        frame = pd.read_parquet(path)
        assert frame["sample_id"].tolist() == ["tile_a", "tile_b"]
        # split/fold/seed ride as columns, so a consumer can concatenate
        # the whole directory and still know which pass each row is from.
        assert frame["split"].tolist() == ["test", "test"]
        assert frame["fold"].tolist() == [2, 2]
        assert frame["seed"].tolist() == [5, 5]
        assert "probs_0" in frame.columns and "probs_1" in frame.columns

    def test_a_fold_less_pass_omits_the_fold_parts(self, blogger):
        path = blogger.save_predictions(
            tensors={"preds": torch.zeros(1)},
            sample_ids=["t"],
            split="val",
            seed=1,
        )

        assert path.name == "val__seed1.parquet"
        assert "fold" not in pd.read_parquet(path).columns

    def test_a_failed_write_returns_none_rather_than_raising(self, blogger):
        """A parquet problem must never cost a run its metrics."""
        assert (
            blogger.save_predictions(
                tensors={"preds": "not a tensor"},
                sample_ids=["t"],
                split="test",
            )
            is None
        )

    def test_written_files_are_listed_in_a_manifest(self, blogger):
        blogger.save_predictions(
            tensors={"preds": torch.zeros(2)},
            sample_ids=["a", "b"],
            split="test",
            fold=0,
            seed=0,
        )

        manifest = json.loads(
            (blogger.run_dir / "predictions" / "manifest.json").read_text()
        )
        assert len(manifest) == 1
        assert manifest[0]["split"] == "test"
        assert manifest[0]["rows"] == 2

    def test_manifest_records_each_tables_sha256_at_write_time(self, blogger):
        # The hash a copy is checked against must come from
        # the writer, not from the copy.
        import hashlib

        path = blogger.save_predictions(
            tensors={"preds": torch.zeros(3)},
            sample_ids=["a", "b", "c"],
            split="test",
            fold=0,
            seed=1,
        )

        manifest = json.loads(
            (blogger.run_dir / "predictions" / "manifest.json").read_text()
        )
        assert (
            manifest[0]["sha256"]
            == hashlib.sha256(path.read_bytes()).hexdigest()
        )
        assert manifest[0]["rows"] == 3

    def test_a_sidecar_failure_after_the_write_keeps_one_ok_entry(
        self, blogger, monkeypatch
    ):
        # The table was written and hashed; manifest.json then failed to
        # rewrite. That must not append a second, `failed` entry for the
        # same file, which would make push_results refuse a pair whose
        # table is fine.
        from sepia.logging import BenchmarkLogger

        real = BenchmarkLogger._write_sidecar
        calls = {"n": 0}

        def flaky(self):
            calls["n"] += 1
            if calls["n"] == 1:
                raise OSError(5, "Input/output error")
            return real(self)

        monkeypatch.setattr(BenchmarkLogger, "_write_sidecar", flaky)
        path = blogger.save_predictions(
            tensors={"preds": torch.zeros(2)},
            sample_ids=["a", "b"],
            split="test",
            fold=0,
            seed=0,
        )
        assert path is not None and path.exists()
        assert [e.get("failed", False) for e in blogger._prediction_files] == [
            False
        ]

        # The next successful sidecar write carries the first table too.
        blogger.save_predictions(
            tensors={"preds": torch.zeros(1)},
            sample_ids=["c"],
            split="test",
            fold=1,
            seed=0,
        )
        manifest = json.loads(
            (blogger.run_dir / "predictions" / "manifest.json").read_text()
        )
        assert [(e["file"], e.get("failed", False)) for e in manifest] == [
            ("test__fold0__seed0.parquet", False),
            ("test__fold1__seed0.parquet", False),
        ]

    def test_a_failure_replaces_an_earlier_entry_for_the_same_file(
        self, blogger, monkeypatch
    ):
        blogger.save_predictions(
            tensors={"preds": torch.zeros(1)},
            sample_ids=["t"],
            split="test",
            fold=0,
            seed=0,
        )

        def disk_full(*args, **kwargs):
            raise OSError(28, "No space left on device")

        monkeypatch.setattr(pd.DataFrame, "to_parquet", disk_full)
        blogger.save_predictions(
            tensors={"preds": torch.zeros(1)},
            sample_ids=["t"],
            split="test",
            fold=0,
            seed=0,
        )

        manifest = json.loads(
            (blogger.run_dir / "predictions" / "manifest.json").read_text()
        )
        assert [(e["file"], e.get("failed", False)) for e in manifest] == [
            ("test__fold0__seed0.parquet", True)
        ]

    def test_a_failed_write_is_recorded_in_the_manifest_and_logged(
        self, blogger, monkeypatch
    ):
        # A swallowed failure would leave a manifest that looks complete.
        # It must say which table is missing, and log an error.
        from loguru import logger

        messages = []
        sink = logger.add(messages.append, level="ERROR")
        try:
            blogger.save_predictions(
                tensors={"preds": torch.zeros(1)},
                sample_ids=["t"],
                split="test",
                fold=0,
                seed=0,
            )

            def disk_full(*args, **kwargs):
                raise OSError(28, "No space left on device")

            monkeypatch.setattr(pd.DataFrame, "to_parquet", disk_full)
            assert (
                blogger.save_predictions(
                    tensors={"preds": torch.zeros(1)},
                    sample_ids=["t"],
                    split="test",
                    fold=1,
                    seed=0,
                )
                is None
            )
        finally:
            logger.remove(sink)

        manifest = json.loads(
            (blogger.run_dir / "predictions" / "manifest.json").read_text()
        )
        assert [e.get("failed", False) for e in manifest] == [False, True]
        assert manifest[1]["file"] == "test__fold1__seed0.parquet"
        assert manifest[1]["error"]
        assert any("Could not store test predictions" in m for m in messages)


# ==============================================================================
# Per-fold / per-seed metric values, and the label map
# ==============================================================================


class TestMetricSamplesSurviveToDisk:
    def test_per_seed_values_are_written_before_close(self, blogger):
        """The individual values behind a mean/std are on disk, labelled
        by (fold, seed), without waiting for the run to finish.
        """
        blogger.log_metric_samples(
            scope="test_seed",
            entries=[
                {"fold": 0, "seed": 0, "index": 0, "metrics": {"mf1": 0.41}},
                {"fold": 0, "seed": 1, "index": 1, "metrics": {"mf1": 0.47}},
                {"fold": 1, "seed": 3, "index": 2, "metrics": {"mf1": 0.44}},
            ],
        )

        stored = json.loads(
            (
                blogger.run_dir / "predictions" / "per_model_metrics.json"
            ).read_text()
        )
        assert stored[0]["scope"] == "test_seed"
        assert [(e["fold"], e["seed"]) for e in stored[0]["entries"]] == [
            (0, 0),
            (0, 1),
            (1, 3),
        ]
        assert [e["metrics"]["mf1"] for e in stored[0]["entries"]] == [
            0.41,
            0.47,
            0.44,
        ]

    def test_an_empty_list_records_nothing(self, blogger):
        blogger.log_metric_samples(scope="val", entries=[])

        assert blogger.metric_samples == []

    def test_label_map_is_written_before_any_training(self, blogger):
        blogger.log_run_metadata({
            "task": "TileClassificationTask",
            "idx_to_label": ["Tumor", "Stroma", "Necrosis"],
        })

        stored = json.loads(
            (blogger.run_dir / "predictions" / "metadata.json").read_text()
        )
        assert stored["idx_to_label"] == ["Tumor", "Stroma", "Necrosis"]

    def test_final_results_carries_them_outside_the_metric_namespace(
        self, blogger
    ):
        """`leaderboard/ranking.py` and the readout builder walk
        final_results.json's top level expecting scalar metrics, so the
        per-model lists must sit beside `provenance`, never merged in.
        """
        blogger.log_metric_samples(
            scope="val",
            entries=[
                {"fold": 0, "seed": 0, "index": 0, "metrics": {"dice": 0.8}}
            ],
        )
        blogger.log_run_metadata({"idx_to_label": ["a", "b"]})
        blogger.log_final_results({"dice_mean": 0.8, "dice_std": 0.01})

        payload = json.loads(
            (blogger.run_dir / "final_results.json").read_text()
        )
        assert payload["per_model_metrics"][0]["scope"] == "val"
        assert payload["task_metadata"]["idx_to_label"] == ["a", "b"]
        # Every remaining top-level key is still a scalar or a known
        # non-metric block.
        blocks = {
            "provenance",
            "per_model_metrics",
            "task_metadata",
            "predictions",
        }
        for key, value in payload.items():
            if key in blocks:
                continue
            assert isinstance(value, (int, float)), f"{key} is not scalar"


# ==============================================================================
# Incremental flush: surviving the wall clock
# ==============================================================================


class TestIncrementalFlush:
    def test_log_epoch_persists_without_close(self, blogger):
        """A job that hits its wall-time limit never reaches `close()`, so
        `save_results()` runs on every epoch, not only from there.
        """
        blogger.log_epoch(phase="train", epoch=0, metrics={"loss": 1.0})

        assert (blogger.run_dir / "results.json").exists()
        assert (blogger.run_dir / "train_metrics.csv").exists()
        history = json.loads((blogger.run_dir / "results.json").read_text())
        assert history["train"][0]["loss"] == 1.0

    def test_later_epochs_are_appended_not_replaced(self, blogger):
        for epoch in range(3):
            blogger.log_epoch(
                phase="val", epoch=epoch, metrics={"loss": float(epoch)}
            )

        history = json.loads((blogger.run_dir / "results.json").read_text())
        assert [e["epoch"] for e in history["val"]] == [0, 1, 2]

    def test_a_flush_failure_does_not_break_the_epoch(self, blogger, capsys):
        def _boom():
            raise OSError("disk full")

        blogger.save_results = _boom
        # Must not raise -- the training loop calls this.
        blogger.log_epoch(phase="train", epoch=0, metrics={"loss": 1.0})

        assert blogger.history["train"][0]["loss"] == 1.0


# ==============================================================================
# Checkpoints: nested filenames, trainable-only filtering
# ==============================================================================


class _FrozenBackboneModel(nn.Module):
    """Shaped like `OnlineModel`: a wholesale-frozen encoder, a trainable
    adapter on the same backbone, and a trainable head. The head carries a
    BatchNorm so the buffer-retention property is exercised.
    """

    def __init__(self):
        super().__init__()
        self.backbone = nn.Module()
        self.backbone.model = nn.Linear(4, 4)  # the frozen encoder
        self.backbone.adapter = nn.Linear(4, 4)  # trainable
        self.head = nn.Sequential(nn.Linear(4, 2), nn.BatchNorm1d(2))
        for p in self.backbone.model.parameters():
            p.requires_grad = False


class TestSaveCheckpoint:
    def test_a_nested_filename_creates_its_directory(self, blogger):
        path = blogger.save_checkpoint(
            {"w": torch.zeros(1)}, filename="checkpoints/fold1_seed4.pt"
        )

        assert path.exists()
        assert path.parent.name == "checkpoints"

    def test_the_default_is_still_model_pt_at_the_run_root(self, blogger):
        """Checkpoint readers and the inference notebooks look for exactly
        this path.
        """
        path = blogger.save_checkpoint({"w": torch.zeros(1)})

        assert path == blogger.run_dir / "model.pt"


class TestTrainableStateDict:
    def test_the_frozen_encoder_is_stripped(self):
        model = _FrozenBackboneModel()
        kept = trainable_state_dict(model.state_dict(), model)

        assert not any(k.startswith("backbone.model.") for k in kept)
        assert any(k.startswith("backbone.adapter.") for k in kept)
        assert any(k.startswith("head.") for k in kept)

    def test_a_frozen_module_registered_twice_is_stripped_under_both_names(
        self,
    ):
        """A backbone may keep the encoder (or its blocks) under a second
        name as well; the default `named_modules()` names a shared module
        once, so the alias's copy of the encoder would be kept.
        """
        model = _FrozenBackboneModel()
        model.backbone._blocks = model.backbone.model

        kept = trainable_state_dict(model.state_dict(), model)

        assert not any(k.startswith("backbone._blocks.") for k in kept)
        assert not any(k.startswith("backbone.model.") for k in kept)
        assert any(k.startswith("backbone.adapter.") for k in kept)

    def test_batchnorm_buffers_in_the_trainable_half_are_kept(self):
        """Filtering key-by-key on `requires_grad` would drop these, and a
        checkpoint missing them does not reproduce its own forward pass.
        """
        model = _FrozenBackboneModel()
        kept = trainable_state_dict(model.state_dict(), model)

        assert "head.1.running_mean" in kept
        assert "head.1.num_batches_tracked" in kept

    def test_a_head_only_model_keeps_everything(self):
        """`OfflineModel` has no backbone, so there is nothing to strip."""
        model = nn.Sequential(nn.Linear(4, 2))
        state = model.state_dict()

        assert trainable_state_dict(state, model).keys() == state.keys()

    def test_a_fully_frozen_model_falls_back_to_the_full_state(self):
        model = nn.Sequential(nn.Linear(4, 2))
        for p in model.parameters():
            p.requires_grad = False
        state = model.state_dict()

        assert trainable_state_dict(state, model).keys() == state.keys()

    def test_it_filters_the_dict_it_is_given_not_the_live_weights(self):
        """The thing worth saving is `EarlyStopper.best_state`, not
        whatever weights happen to be live.
        """
        model = _FrozenBackboneModel()
        best = {
            k: torch.full_like(v, 7.0) for k, v in model.state_dict().items()
        }

        kept = trainable_state_dict(best, model)

        assert torch.equal(
            kept["backbone.adapter.weight"],
            torch.full_like(kept["backbone.adapter.weight"], 7.0),
        )
