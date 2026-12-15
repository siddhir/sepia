from typing import Any


class LabelEncoderTransform:
    """Remap and encode string labels; accept existing integer labels."""

    def __init__(
        self,
        label_to_idx: dict,
        label_remap: dict | None = None,
    ):
        self.label_to_idx = label_to_idx
        self.label_remap = label_remap or {}

    def __call__(self, label: Any) -> Any:
        """Return an integer label; reject unknown strings and non-integer results."""
        if isinstance(label, str):
            label = self.label_remap.get(label, label)
            if label not in self.label_to_idx:
                raise ValueError(
                    f"Unknown label '{label}'. "
                    f"Known labels: {list(self.label_to_idx.keys())}."
                )
            label = self.label_to_idx[label]

        if not isinstance(label, int):
            raise TypeError(f"{label} is not an integer.")

        return label
