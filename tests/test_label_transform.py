"""Tests for LabelEncoderTransform."""

import pytest

from sepia.transforms.label import LabelEncoderTransform


class TestLabelEncoderTransform:
    def test_basic_encoding(self):
        enc = LabelEncoderTransform({"a": 0, "b": 1})
        assert enc("a") == 0
        assert enc("b") == 1

    def test_unknown_label_raises(self):
        enc = LabelEncoderTransform({"a": 0})
        with pytest.raises(ValueError, match="Unknown label"):
            enc("z")

    def test_integer_passthrough(self):
        enc = LabelEncoderTransform({"a": 0})
        assert enc(0) == 0

    def test_non_int_non_str_raises(self):
        enc = LabelEncoderTransform({"a": 0})
        with pytest.raises(TypeError):
            enc(1.5)
