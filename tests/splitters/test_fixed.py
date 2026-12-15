import pytest

from sepia.splitters.fixed import FixedSplitter


def _samples(n_patients: int, samples_per_patient: int = 2) -> list[dict]:
    """Patient-aware fixture: each patient's samples share one label, with
    an even split of the two labels across patients so stratification has
    enough members per class.
    """
    samples = []
    for p in range(n_patients):
        label = str(p % 2)
        for s in range(samples_per_patient):
            samples.append({
                "sample_id": f"p{p}_s{s}",
                "patient_id": f"p{p}",
                "label": label,
            })
    return samples


def _flat_samples(n: int) -> list[dict]:
    """Sample-level fixture (no patient grouping needed)."""
    return [{"sample_id": f"s{i}", "label": str(i % 2)} for i in range(n)]


class TestFixedSplitterConstructorValidation:
    def test_val_plus_test_at_least_one_raises(self):
        with pytest.raises(ValueError):
            FixedSplitter(val_size=0.5, test_size=0.5)

    def test_zero_val_size_raises(self):
        with pytest.raises(ValueError):
            FixedSplitter(val_size=0.0, test_size=0.2)

    def test_zero_test_size_raises(self):
        with pytest.raises(ValueError):
            FixedSplitter(val_size=0.2, test_size=0.0)


class TestFixedSplitterPatientAwareSplits:
    def test_train_val_test_are_disjoint(self):
        splitter = FixedSplitter(
            val_size=0.2, test_size=0.2, patient_aware=True, seed=0
        )
        result = splitter.split(_samples(20))
        splits = result["splits"]

        train_set = set(splits["train"])
        val_set = set(splits["val"])
        test_set = set(splits["test"])

        assert train_set.isdisjoint(val_set)
        assert train_set.isdisjoint(test_set)
        assert val_set.isdisjoint(test_set)

    def test_full_sample_coverage(self):
        samples = _samples(20)
        splitter = FixedSplitter(
            val_size=0.2, test_size=0.2, patient_aware=True, seed=0
        )
        result = splitter.split(samples)
        splits = result["splits"]

        all_ids = {s["sample_id"] for s in samples}
        covered = (
            set(splits["train"]) | set(splits["val"]) | set(splits["test"])
        )
        assert covered == all_ids

    def test_patient_never_split_across_train_val_test(self):
        samples = _samples(20, samples_per_patient=3)
        splitter = FixedSplitter(
            val_size=0.2, test_size=0.2, patient_aware=True, seed=0
        )
        result = splitter.split(samples)
        splits = result["splits"]

        sample_id_to_patient = {
            s["sample_id"]: s["patient_id"] for s in samples
        }
        for split_name in ("train", "val", "test"):
            patients_in_split = {
                sample_id_to_patient[sid] for sid in splits[split_name]
            }
            # Every patient placed in this split must have ALL of its
            # samples in this split (never scattered across splits).
            for patient in patients_in_split:
                patient_sample_ids = {
                    sid
                    for sid, p in sample_id_to_patient.items()
                    if p == patient
                }
                assert patient_sample_ids <= set(splits[split_name])

    def test_patient_id_lists_are_disjoint_and_cover_all_patients(self):
        samples = _samples(20)
        splitter = FixedSplitter(
            val_size=0.2, test_size=0.2, patient_aware=True, seed=0
        )
        result = splitter.split(samples)
        splits = result["splits"]

        train_p = set(splits["train_patients"])
        val_p = set(splits["val_patients"])
        test_p = set(splits["test_patients"])

        assert train_p.isdisjoint(val_p)
        assert train_p.isdisjoint(test_p)
        assert val_p.isdisjoint(test_p)
        assert train_p | val_p | test_p == {f"p{i}" for i in range(20)}

    def test_reproducible_with_same_seed(self):
        samples = _samples(20)
        splitter_a = FixedSplitter(
            val_size=0.2, test_size=0.2, patient_aware=True, seed=7
        )
        splitter_b = FixedSplitter(
            val_size=0.2, test_size=0.2, patient_aware=True, seed=7
        )
        result_a = splitter_a.split(samples)
        result_b = splitter_b.split(samples)
        assert result_a["splits"] == result_b["splits"]

    def test_missing_patient_id_raises_when_patient_aware(self):
        samples = [
            {"sample_id": "s0", "label": "0"},
            {"sample_id": "s1", "label": "1"},
        ]
        splitter = FixedSplitter(
            val_size=0.2, test_size=0.2, patient_aware=True, stratify=False
        )
        with pytest.raises(ValueError):
            splitter.split(samples)


class TestFixedSplitterSampleLevelSplits:
    def test_train_val_test_are_disjoint(self):
        samples = _flat_samples(40)
        splitter = FixedSplitter(
            val_size=0.2, test_size=0.2, patient_aware=False, seed=0
        )
        result = splitter.split(samples)
        splits = result["splits"]

        train_set = set(splits["train"])
        val_set = set(splits["val"])
        test_set = set(splits["test"])

        assert train_set.isdisjoint(val_set)
        assert train_set.isdisjoint(test_set)
        assert val_set.isdisjoint(test_set)

    def test_full_sample_coverage(self):
        samples = _flat_samples(40)
        splitter = FixedSplitter(
            val_size=0.2, test_size=0.2, patient_aware=False, seed=0
        )
        result = splitter.split(samples)
        splits = result["splits"]

        all_ids = {s["sample_id"] for s in samples}
        covered = (
            set(splits["train"]) | set(splits["val"]) | set(splits["test"])
        )
        assert covered == all_ids

    def test_no_patient_lists_when_not_patient_aware(self):
        samples = _flat_samples(40)
        splitter = FixedSplitter(
            val_size=0.2, test_size=0.2, patient_aware=False, seed=0
        )
        result = splitter.split(samples)
        assert "train_patients" not in result["splits"]


class TestFixedSplitterStratification:
    def test_stratify_raises_on_invalid_labels(self):
        samples = [
            {"sample_id": f"s{i}", "patient_id": f"p{i}", "label": None}
            for i in range(20)
        ]
        splitter = FixedSplitter(
            val_size=0.2, test_size=0.2, patient_aware=True, stratify=True
        )
        with pytest.raises(ValueError):
            splitter.split(samples)

    def test_stratify_balances_labels_across_splits(self):
        samples = _samples(40)  # 20 patients per label, evenly alternating
        splitter = FixedSplitter(
            val_size=0.2,
            test_size=0.2,
            patient_aware=True,
            stratify=True,
            seed=0,
        )
        result = splitter.split(samples)
        splits = result["splits"]
        sample_id_to_label = {s["sample_id"]: s["label"] for s in samples}

        for split_name in ("train", "val", "test"):
            labels = [sample_id_to_label[sid] for sid in splits[split_name]]
            # Every non-empty split should contain both labels -- a
            # non-stratified split could plausibly (if unluckily) miss one.
            assert set(labels) == {"0", "1"}

    def test_stratify_false_does_not_require_balance_check(self):
        # With stratify=False, labels need not even be valid for
        # stratification (e.g. missing/None) -- must not raise.
        samples = [
            {"sample_id": f"s{i}", "patient_id": f"p{i}"} for i in range(20)
        ]
        splitter = FixedSplitter(
            val_size=0.2, test_size=0.2, patient_aware=True, stratify=False
        )
        splitter.split(samples)  # must not raise


class TestFixedSplitterGetParams:
    def test_get_params_roundtrips_constructor_args(self):
        splitter = FixedSplitter(
            val_size=0.15,
            test_size=0.25,
            patient_aware=False,
            stratify=False,
            seed=123,
        )
        assert splitter.get_params() == {
            "val_size": 0.15,
            "test_size": 0.25,
            "patient_aware": False,
            "stratify": False,
            "seed": 123,
        }
