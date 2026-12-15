import json

from sepia.splits.provider import FoldProvider, JsonFoldProvider


class _MinimalFoldProvider(FoldProvider):
    def get_folds(self):
        return [{"train": ["a"], "val": ["b"]}]


class TestFoldProviderGetFixedSplits:
    def test_fold_provider_defaults_to_none(self):
        provider = _MinimalFoldProvider()
        assert provider.get_fixed_splits() is None

    def test_json_fold_provider_reads_fixed_splits(self, tmp_path):
        manifest_path = tmp_path / "splits.json"
        manifest_path.write_text(
            json.dumps({
                "k_folds": {"folds": [{"train": ["a"], "val": ["b"]}]},
                "fixed_splits": {"train": ["a", "b"], "test": ["c", "d"]},
            })
        )

        provider = JsonFoldProvider(path=manifest_path)

        assert provider.get_fixed_splits() == {
            "train": ["a", "b"],
            "test": ["c", "d"],
        }

    def test_json_fold_provider_returns_none_when_absent(self, tmp_path):
        manifest_path = tmp_path / "splits.json"
        manifest_path.write_text(
            json.dumps({"k_folds": {"folds": [{"train": ["a"], "val": ["b"]}]}})
        )

        provider = JsonFoldProvider(path=manifest_path)

        assert provider.get_fixed_splits() is None
