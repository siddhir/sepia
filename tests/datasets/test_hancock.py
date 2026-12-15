"""Tests for HancockDataset (patient-level MIL bags of TMA cores).

The endpoint-specific NaN exclusion is the load-bearing behaviour here:
HANCOCK's binary endpoints are undefined for a large minority of the
cohort, and coercing those patients into the negative class would quietly
corrupt every number the benchmark reports. The last class in this file
checks that against the real committed label table.
"""

import io
import json

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from PIL import Image

from sepia.datasets.hancock import HancockDataset, _format_label
from sepia.utils import Path

REPO_ROOT = Path(__file__).parent.parent.parent
REAL_LABELS = REPO_ROOT / "data" / "in" / "hancock" / "labels.csv"
REAL_SPLITS = REPO_ROOT / "data" / "in" / "hancock" / "splits.json"

# PyArrow schema matching the published wearewaiv/hancock parquets: one
# row per tile, `core_id` recording provenance.
_PARQUET_SCHEMA = pa.schema([
    pa.field(
        "image",
        pa.struct([
            pa.field("bytes", pa.binary()),
            pa.field("path", pa.string()),
        ]),
    ),
    pa.field("patient_id", pa.string()),
    pa.field("core_id", pa.string()),
    pa.field("tile_x", pa.int32()),
    pa.field("tile_y", pa.int32()),
])

# Six patients. `recurrence_3y_label` is NaN for two of them (the 3-year
# landmark's neither-recurred-nor-followed-up exclusion); the continuous
# recurrence endpoint is defined for all six. `survival_event` is NaN for
# one patient, to exercise exclusion driven by the *event* column.
_PATIENTS = [
    # patient_id, recurrence_3y_label, recurrence_time, recurrence_event,
    # survival_time, survival_event
    ("001", 0.0, 2258.0, 0, 2258.0, 0.0),
    ("002", 1.0, 357.0, 1, 1753.0, 0.0),
    ("003", float("nan"), 900.0, 0, 900.0, 1.0),
    ("004", 1.0, 120.0, 1, 400.0, 1.0),
    ("005", float("nan"), 1500.0, 0, float("nan"), float("nan")),
    ("006", 0.0, 2000.0, 0, 2000.0, 0.0),
]
_NAN_FOR_3Y = {"003", "005"}
_CORES_PER_PATIENT = 2
_TILES_PER_CORE = 3


def _write_patient_parquet(path, patient_id: str, tile_size: int = 8):
    """One parquet per patient, pooling tiles from several TMA cores."""
    rows = []
    for core in range(_CORES_PER_PATIENT):
        for tile in range(_TILES_PER_CORE):
            array = np.full(
                (tile_size, tile_size, 3), core * 10 + tile, dtype=np.uint8
            )
            buffer = io.BytesIO()
            Image.fromarray(array).save(buffer, format="PNG")
            rows.append({
                "image": {"bytes": buffer.getvalue(), "path": ""},
                "patient_id": patient_id,
                "core_id": f"{patient_id}_block{core}",
                "tile_x": tile,
                "tile_y": 0,
            })
    pq.write_table(pa.Table.from_pylist(rows, schema=_PARQUET_SCHEMA), path)


@pytest.fixture
def data_dir(tmp_path):
    """Mirror what `preprocess_hancock.py download` writes to disk."""
    rows = []
    for (
        patient_id,
        recurrence_3y,
        recurrence_time,
        recurrence_event,
        survival_time,
        survival_event,
    ) in _PATIENTS:
        _write_patient_parquet(tmp_path / f"{patient_id}.parquet", patient_id)
        rows.append({
            "patient_id": patient_id,
            "image_dir": patient_id,
            "recurrence_3y_label": recurrence_3y,
            "recurrence_time": recurrence_time,
            "recurrence_event": recurrence_event,
            "survival_time": survival_time,
            "survival_event": survival_event,
        })
    pd.DataFrame(rows).to_csv(tmp_path / "metadata.csv", index=False)
    return tmp_path


@pytest.fixture
def splits_path(tmp_path):
    """A manifest covering every patient, endpoint-agnostic -- exactly how
    `generate-manifest` writes it for the published cohort.
    """
    path = tmp_path / "splits.json"
    path.write_text(
        json.dumps({
            "metadata": {"split_level": "patient"},
            "splits": {
                "train": ["001", "002", "003"],
                "val": ["004", "005"],
                "test": ["006"],
            },
        })
    )
    return path


def _binary(data_dir, **kwargs) -> HancockDataset:
    return HancockDataset(
        data_dir=data_dir, label_column="recurrence_3y_label", **kwargs
    )


def _survival(data_dir, **kwargs) -> HancockDataset:
    return HancockDataset(
        data_dir=data_dir,
        label_column="recurrence_time",
        event_column="recurrence_event",
        **kwargs,
    )


class TestConstruction:
    def test_missing_metadata_raises(self, tmp_path):
        with pytest.raises(FileNotFoundError):
            HancockDataset(
                data_dir=tmp_path, label_column="recurrence_3y_label"
            )

    def test_unknown_label_column_raises(self, data_dir):
        with pytest.raises(KeyError, match="not found"):
            HancockDataset(data_dir=data_dir, label_column="nope")

    def test_unknown_event_column_raises(self, data_dir):
        with pytest.raises(KeyError, match="not found"):
            HancockDataset(
                data_dir=data_dir,
                label_column="recurrence_time",
                event_column="nope",
            )


class TestLabelColumnSwitching:
    def test_binary_endpoint_exposes_string_class_keys(self, data_dir):
        samples = _binary(data_dir).list_samples()
        by_id = {s["sample_id"]: s["label"] for s in samples}
        assert by_id == {"001": "0", "002": "1", "004": "1", "006": "0"}
        assert all(isinstance(s["label"], str) for s in samples)
        # A binary endpoint carries no event indicator.
        assert all("event" not in s for s in samples)

    def test_continuous_endpoint_exposes_a_time_and_an_event(self, data_dir):
        samples = _survival(data_dir).list_samples()
        by_id = {s["sample_id"]: s for s in samples}
        assert set(by_id) == {"001", "002", "003", "004", "005", "006"}
        assert by_id["002"]["label"] == pytest.approx(357.0)
        assert by_id["002"]["event"] == 1
        assert by_id["001"]["event"] == 0
        assert all(isinstance(s["label"], float) for s in samples)
        assert all(isinstance(s["event"], int) for s in samples)

    def test_the_label_column_actually_selects_the_endpoint(self, data_dir):
        """Different columns must give genuinely different targets, not
        the same one read twice.
        """
        recurrence = {
            s["sample_id"]: s["label"]
            for s in _survival(data_dir).list_samples()
        }
        survival = {
            s["sample_id"]: s["label"]
            for s in HancockDataset(
                data_dir=data_dir,
                label_column="survival_time",
                event_column="survival_event",
            ).list_samples()
        }
        assert recurrence["002"] != survival["002"]

    def test_a_continuous_endpoint_never_string_encodes_its_time(
        self, data_dir
    ):
        """`label_as_str` is a classification-only switch: a survival time
        turned into a label-encoding key would be silently unusable.
        """
        dataset = _survival(data_dir, label_as_str=True)
        assert dataset.label_as_str is False
        assert all(
            isinstance(s["label"], float) for s in dataset.list_samples()
        )

    def test_label_as_str_false_keeps_a_binary_endpoint_numeric(self, data_dir):
        samples = _binary(data_dir, label_as_str=False).list_samples()
        assert {s["label"] for s in samples} == {0.0, 1.0}

    def test_format_label_renders_integral_floats_without_a_decimal(self):
        """`label_to_idx` in the configs is keyed on "0"/"1"; a float
        endpoint stored as 0.0 must not become "0.0".
        """
        assert _format_label(0.0) == "0"
        assert _format_label(1.0) == "1"
        assert _format_label(np.float64(1.0)) == "1"
        assert _format_label(np.int64(1)) == "1"
        assert _format_label(True) == "1"
        assert _format_label(0.5) == "0.5"
        assert _format_label("living") == "living"


class TestNanExclusion:
    def test_binary_endpoint_drops_patients_with_no_value(self, data_dir):
        """The exclusion is the endpoint's inclusion rule, not missing
        data to impute: those patients fit neither class by construction.
        """
        samples = _binary(data_dir).list_samples()
        assert {s["sample_id"] for s in samples} == {
            "001",
            "002",
            "004",
            "006",
        }
        assert len(samples) == len(_PATIENTS) - len(_NAN_FOR_3Y)

    def test_a_nan_event_indicator_also_excludes_the_patient(self, data_dir):
        """Patient 005 has a survival_time and a survival_event that are
        both NaN; a patient with a time but no event would be worse still
        -- a censoring flag silently read as 0.
        """
        dataset = HancockDataset(
            data_dir=data_dir,
            label_column="survival_time",
            event_column="survival_event",
        )
        assert len(dataset.list_samples()) == len(_PATIENTS) - 1
        assert all(s["sample_id"] != "005" for s in dataset.list_samples())

    def test_nan_in_the_event_column_alone_still_excludes(self, tmp_path):
        pd.DataFrame([
            {
                "patient_id": "001",
                "image_dir": "001",
                "recurrence_time": 100.0,
                "recurrence_event": 1,
            },
            {
                "patient_id": "002",
                "image_dir": "002",
                "recurrence_time": 200.0,
                "recurrence_event": float("nan"),
            },
        ]).to_csv(tmp_path / "metadata.csv", index=False)

        dataset = _survival(tmp_path)
        assert [s["sample_id"] for s in dataset.list_samples()] == ["001"]

    def test_an_endpoint_defined_for_nobody_raises(self, tmp_path):
        pd.DataFrame([
            {
                "patient_id": "001",
                "image_dir": "001",
                "recurrence_3y_label": float("nan"),
            }
        ]).to_csv(tmp_path / "metadata.csv", index=False)

        with pytest.raises(ValueError, match="endpoint is empty"):
            _binary(tmp_path).list_samples()


class TestSplits:
    def test_splits_are_restricted_to_the_endpoint_cohort(
        self, data_dir, splits_path
    ):
        """The manifest is endpoint-agnostic. Leaving the excluded
        patients in would ask the benchmark for samples the dataset does
        not expose.
        """
        splits = _binary(data_dir, splits_path=splits_path).get_splits()
        assert splits == {
            "train": ["001", "002"],
            "val": ["004"],
            "test": ["006"],
        }

    def test_splits_pass_through_for_an_endpoint_with_no_exclusion(
        self, data_dir, splits_path
    ):
        splits = _survival(data_dir, splits_path=splits_path).get_splits()
        assert splits == {
            "train": ["001", "002", "003"],
            "val": ["004", "005"],
            "test": ["006"],
        }

    def test_missing_splits_path_raises(self, data_dir):
        with pytest.raises(ValueError, match="splits_path"):
            _binary(data_dir).get_splits()

    def test_unknown_splits_key_raises(self, data_dir, splits_path):
        dataset = _binary(data_dir, splits_path=splits_path, splits_key="folds")
        with pytest.raises(KeyError, match="not found"):
            dataset.get_splits()

    def test_a_split_emptied_by_the_exclusion_raises(self, data_dir, tmp_path):
        """Better a loud failure than a silently missing evaluation
        split.
        """
        path = tmp_path / "narrow_splits.json"
        path.write_text(
            json.dumps({
                "splits": {
                    "train": ["001"],
                    "val": ["002"],
                    # Both excluded by the 3-year endpoint.
                    "test": ["003", "005"],
                }
            })
        )
        with pytest.raises(ValueError, match=r"\['test'\]"):
            _binary(data_dir, splits_path=path).get_splits()


class TestBagStructure:
    def test_all_cores_of_a_patient_pool_into_one_bag(self, data_dir):
        """The MIL bag is the patient, not the core: `core_id` is
        provenance only.
        """
        dataset = _survival(data_dir)
        dataset.list_samples()
        idx = dataset._image_dirs.index("001")
        slide = dataset.load_data(idx)["slide"]
        assert slide.shape == (_CORES_PER_PATIENT * _TILES_PER_CORE, 8, 8, 3)
        assert slide.dtype == np.uint8

    def test_the_bag_contains_tiles_from_every_core(self, data_dir):
        """Distinct per-core pixel values make the pooling visible."""
        dataset = _survival(data_dir)
        dataset.list_samples()
        idx = dataset._image_dirs.index("001")
        slide = dataset.load_data(idx)["slide"]
        # Tiles are filled with core * 10 + tile, so both cores show up.
        values = {int(tile[0, 0, 0]) for tile in slide}
        assert values == {0, 1, 2, 10, 11, 12}

    def test_get_tile_dataset_yields_every_tile_of_every_core(self, data_dir):
        dataset = _survival(data_dir)
        dataset.list_samples()
        idx = dataset._image_dirs.index("002")
        tiles = dataset.get_tile_dataset(idx)
        assert len(tiles) == _CORES_PER_PATIENT * _TILES_PER_CORE
        # Off the parquet footer, for the feature-cache fingerprint.
        assert dataset.get_tile_count(idx) == len(tiles)
        assert tiles[0]["image"].shape == (8, 8, 3)

    def test_getitem_merges_the_bag_with_the_time_and_event(self, data_dir):
        dataset = _survival(data_dir)
        sample = dataset[dataset.get_index_from_id("002")]
        assert sample["sample_id"] == "002"
        assert sample["label"] == pytest.approx(357.0)
        assert sample["event"] == 1
        assert sample["slide"].ndim == 4

    def test_bag_belongs_to_the_patient_it_is_labelled_with(self, data_dir):
        """Read the patient_id back out of the parquet and check it
        matches the sample the dataset thinks it loaded.
        """
        dataset = _survival(data_dir)
        for idx, info in enumerate(dataset.get_samples_info()):
            table = pq.read_table(
                dataset._parquet_path(idx), columns=["patient_id"]
            )
            assert set(table["patient_id"].to_pylist()) == {info["sample_id"]}

    def test_sample_order_is_deterministic(self, data_dir):
        first = [s["sample_id"] for s in _survival(data_dir).list_samples()]
        second = [s["sample_id"] for s in _survival(data_dir).list_samples()]
        assert first == second


class TestOfflineTransforms:
    def test_features_go_through_the_initial_transform(self, data_dir):
        dataset = _survival(data_dir)

        def fake_initial_transform(features, _mask):
            return features * 2, np.ones(len(features), dtype=np.int64)

        dataset.initial_transform = fake_initial_transform
        out = dataset.apply_data_transform({
            "features": np.ones((4, 6), dtype=np.float32)
        })
        assert np.allclose(out["features"], 2.0)
        assert out[HancockDataset.MASK_KEY].tolist() == [1, 1, 1, 1]

    def test_features_pass_through_without_an_initial_transform(self, data_dir):
        dataset = _survival(data_dir)
        dataset.initial_transform = None
        features = np.ones((2, 3), dtype=np.float32)
        out = dataset.apply_data_transform({"features": features})
        assert np.array_equal(out["features"], features)


class TestRealCohort:
    """The committed label table and manifest, not a fixture.

    The whole point of the two HANCOCK entries is that the binary endpoint
    can only use part of the cohort while the continuous one uses all of
    it. If that ever stops being true the configs' documented split sizes
    and the `SurvivalTask` wiring both need revisiting.
    """

    @staticmethod
    def _metadata_dir(tmp_path) -> Path:
        """Turn the real labels.csv into the metadata.csv layout the
        dataset reads. No parquet: `list_samples`/`get_splits` never touch
        the tiles.
        """
        labels = pd.read_csv(REAL_LABELS, dtype={"patient_id": str})
        labels["image_dir"] = labels["patient_id"]
        labels.to_csv(tmp_path / "metadata.csv", index=False)
        return tmp_path

    def test_the_binary_endpoint_cohort_is_materially_smaller(self, tmp_path):
        """262 of the 722 patients neither recurred within 3 years nor
        reached 3 years of follow-up, so `recurrence_3y_label` is NaN for
        them. Coercing those to the negative class would nearly double it
        (324 -> 586) and wreck the prevalence the benchmark reports.
        """
        dataset = _binary(self._metadata_dir(tmp_path))
        samples = dataset.list_samples()

        assert len(samples) == 460
        assert len(samples) < 722

        labels = [s["label"] for s in samples]
        assert labels.count("1") == 136
        assert labels.count("0") == 324

    def test_the_continuous_endpoint_keeps_every_patient(self, tmp_path):
        """`recurrence` is recorded for the whole cohort -- that is the
        reason the survival framing exists alongside the 3-year one.
        """
        samples = _survival(self._metadata_dir(tmp_path)).list_samples()
        assert len(samples) == 722
        assert sum(s["event"] for s in samples) == 163
        assert all(s["label"] > 0 for s in samples)

    def test_real_splits_shrink_for_the_binary_endpoint_only(self, tmp_path):
        data_dir = self._metadata_dir(tmp_path)

        binary = _binary(data_dir, splits_path=REAL_SPLITS).get_splits()
        survival = _survival(data_dir, splits_path=REAL_SPLITS).get_splits()

        assert {k: len(v) for k, v in survival.items()} == {
            "train": 460,
            "val": 115,
            "test": 147,
        }
        assert {k: len(v) for k, v in binary.items()} == {
            "train": 293,
            "val": 78,
            "test": 89,
        }
        # No patient ends up in two splits, and none was invented.
        for splits in (binary, survival):
            ids = [sid for group in splits.values() for sid in group]
            assert len(ids) == len(set(ids))

    def test_real_splits_never_reference_an_excluded_patient(self, tmp_path):
        dataset = _binary(self._metadata_dir(tmp_path), splits_path=REAL_SPLITS)
        labels = pd.read_csv(REAL_LABELS, dtype={"patient_id": str})
        no_value = labels["recurrence_3y_label"].isna()
        excluded = set(labels.loc[no_value, "patient_id"])
        assert excluded
        for ids in dataset.get_splits().values():
            assert not (set(ids) & excluded)
