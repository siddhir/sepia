from collections import Counter


def are_labels_valid_for_stratification(samples_info: list[dict]) -> bool:
    """Return whether every sample label is a string or integer."""
    return all(isinstance(s.get("label"), (str, int)) for s in samples_info)


def get_patient_labels(patient_to_samples: dict[str, list[dict]]) -> list:
    """Return each patient's majority non-None label in dictionary order.

    Ties follow first label occurrence; patients without labels yield None.
    """
    patient_labels = []
    for samples in patient_to_samples.values():
        labels = [s.get("label") for s in samples if s.get("label") is not None]
        if labels:
            most_common = Counter(labels).most_common(1)[0][0]
            patient_labels.append(most_common)
        else:
            patient_labels.append(None)
    return patient_labels
