import json

from sepia.benchmark import build_dataset
from sepia.utils import BuildContext


class _FakeDatasetView:
    def __init__(self, sample_ids: list[str]):
        self.sample_ids = sample_ids

    def get_samples_info(self):
        return [{"sample_id": sid} for sid in self.sample_ids]


class _FakeBenchmarkDataset:
    """Minimal stand-in satisfying the (runtime-checkable) BenchmarkDataset
    protocol -- ViewableDataset + TransformableDataset. Only
    `list_samples`/`get_index_from_id`/`view` are actually exercised by
    `build_dataset()`; the rest are stubs so `isinstance()` passes.
    """

    def __init__(self, sample_ids: list[str]):
        self._ids = sample_ids
        self._index = {sid: i for i, sid in enumerate(sample_ids)}

    def list_samples(self):
        return [{"sample_id": sid, "label": "0"} for sid in self._ids]

    # -- ViewableDataset --
    def get_samples_info(self):
        return self.list_samples()

    def get_index_from_id(self, sample_id: str) -> int:
        return self._index[sample_id]

    def get_id_from_index(self, idx: int) -> str:
        return self._ids[idx]

    def view(self, indices=None, sample_ids=None, validate=True):
        return _FakeDatasetView(sample_ids)

    def __len__(self) -> int:
        return len(self._ids)

    def __getitem__(self, idx: int) -> dict:
        return {"sample_id": self._ids[idx]}

    # -- TransformableDataset --
    def get_augmentations_transform(self):
        return None

    def get_final_transform(self):
        return None

    def set_initial_transform(self, *_):
        pass

    def suppress_model_transform(self):
        pass

    def set_augmentations_transform(self, *_):
        pass

    def set_final_transform(self, *_):
        pass


def test_build_dataset_wires_fixed_test_split_through_folds_provider(
    tmp_path,
):
    manifest_path = tmp_path / "splits.json"
    manifest_path.write_text(
        json.dumps({
            "k_folds": {
                "folds": [
                    {"fold_idx": 0, "train": ["a", "b"], "val": ["c"]},
                ]
            },
            "fixed_splits": {
                "train": ["a", "b", "c"],
                "test": ["d", "e"],
            },
        })
    )

    config = {
        "folds_provider": {
            "source": "sepia.splits.provider",
            "type": "JsonFoldProvider",
            "path": str(manifest_path),
        },
        "dataset_benchmark": {
            "source": "sepia.datasets.benchmark",
            "type": "KFoldBenchmarkDataset",
            "dataset": {},
            "folds": {},
            "splits": {},
        },
    }
    ctx = BuildContext(config)
    # BuildContext.build() only accepts {"type": ..., ...} dict configs, so
    # a pre-built fake dataset has to go directly into the cache -- build()
    # returns cached instances without touching `self.config[key]` at all.
    ctx._cache["dataset"] = _FakeBenchmarkDataset(["a", "b", "c", "d", "e"])
    build_dataset(context=ctx, load_features=False)

    dataset_benchmark = ctx.get("dataset_benchmark")
    assert "test" in dataset_benchmark.available_splits
    assert dataset_benchmark.get_split("test").sample_ids == ["d", "e"]
