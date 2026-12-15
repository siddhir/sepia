"""MIHIC sample ids must be unique, or the splits leak into each other.

MIHIC files the same tile stem under several `{split}/{class}/` folders --
`0009-CD3-1-15.png` exists under `train/Necrosis`, `train/Stroma`,
`train/background`, `train/Other`, `train/Tumor` *and* `val/Immune cells`.
Every one of those is a genuinely distinct file; measured on the real
309,698-row metadata, no two colliding rows shared an `image_path`.

Keying `id` on the bare stem would produce 46,599 colliding ids, and
because `BaseDataset._ensure_samples_loaded` builds `_id_to_index` as a dict
comprehension (last occurrence wins), the train view and the test view
would resolve to the *same underlying row* for **15,253 of the test split's
62,088 distinct ids -- 24.6%** -- plus 11,490 shared between val and train.

The splits are the paper's own `{split}/` folders and are untouched; `id`
is the relative path minus its extension.
"""

import pandas as pd
import pytest

from leaderboard.datasets.mihic.generate_mihic import step2_generate_metadata


def _tree(root, entries):
    """Create `entries` as (split, class, filename) under `root`."""
    paths = []
    for split, cls, name in entries:
        d = root / split / cls
        d.mkdir(parents=True, exist_ok=True)
        p = d / name
        p.write_bytes(b"")
        paths.append(p)
    return paths


class TestMihicSampleIds:
    # The exact collision from the real cohort, reduced to its essentials.
    COLLIDING = [
        ("train", "Necrosis", "0009-CD3-1-15.png"),
        ("train", "Stroma", "0009-CD3-1-15.png"),
        ("val", "Immune cells", "0009-CD3-1-15.png"),
        ("test", "Tumor", "0009-CD3-1-15.png"),
    ]

    def test_same_stem_under_different_folders_gets_distinct_ids(
        self, tmp_path
    ):
        data_dir = tmp_path / "data"
        paths = _tree(data_dir, self.COLLIDING)
        out = tmp_path / "metadata.csv"

        step2_generate_metadata(data_dir, paths, out)
        df = pd.read_csv(out)

        assert len(df) == 4
        assert df["id"].nunique() == 4, (
            "the same stem under four folders collapsed to fewer ids; this "
            "is the 24.6% train/test leak"
        )

    def test_the_papers_split_assignment_is_preserved_verbatim(self, tmp_path):
        """The path-based ids move no sample between splits -- those
        folders are the published partition.
        """
        data_dir = tmp_path / "data"
        paths = _tree(data_dir, self.COLLIDING)
        out = tmp_path / "metadata.csv"

        step2_generate_metadata(data_dir, paths, out)
        df = pd.read_csv(out)

        assert df["split"].value_counts().to_dict() == {
            "train": 2,
            "val": 1,
            "test": 1,
        }
        # and each row still points at the file it came from
        for _, row in df.iterrows():
            assert row["image_path"].startswith(f"{row['split']}/")

    def test_stain_is_still_parsed_from_the_filename(self, tmp_path):
        """`stain` comes from the stem's second dash-separated field, not
        from the path-based id.
        """
        data_dir = tmp_path / "data"
        paths = _tree(
            data_dir,
            [
                ("train", "Tumor", "0009-CD3-1-15.png"),
                ("train", "Tumor", "0012-CD20-2-03.png"),
            ],
        )
        out = tmp_path / "metadata.csv"

        step2_generate_metadata(data_dir, paths, out)
        df = pd.read_csv(out)

        assert sorted(df["stain"]) == ["CD20", "CD3"]

    def test_a_genuine_duplicate_path_is_refused(self, tmp_path):
        """Belt and braces: if the same file is ever listed twice, the
        generator must refuse rather than emit an ambiguous id.
        """
        data_dir = tmp_path / "data"
        paths = _tree(data_dir, [("train", "Tumor", "0009-CD3-1-15.png")])
        out = tmp_path / "metadata.csv"

        with pytest.raises(ValueError, match="duplicate sample ids"):
            step2_generate_metadata(data_dir, paths * 2, out)
