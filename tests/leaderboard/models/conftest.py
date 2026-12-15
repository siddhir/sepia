"""Fakes for the transformers classes a model file's `build()` imports."""

import sys

import pytest


@pytest.fixture
def fake_transformers(monkeypatch):
    """`fake_transformers(AutoModel=..., ViTModel=...)` patches those names
    on the transformers module a `build()` then imports.

    Every name is resolved first, and the module patched is the one
    `sys.modules` holds after that: resolving one of transformers' lazy
    attributes (`ViTModel` does) can replace `sys.modules["transformers"]`,
    which would leave a patch made before it on a module nobody reads, and
    the test would call the real `from_pretrained`.
    """
    pytest.importorskip("transformers")

    def patch(**fakes):
        for name in fakes:
            getattr(sys.modules["transformers"], name)
        module = sys.modules["transformers"]
        for name, fake in fakes.items():
            monkeypatch.setattr(module, name, fake)

    return patch
