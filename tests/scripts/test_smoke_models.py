"""Tests for the per-backbone smoke checks.

Everything here runs on `tiny_backbone` (no weights, no network) or on
hand-built fixtures, so the suite never downloads a checkpoint. The two
properties under test are the two that were expensive to learn the hard
way:

* a uint8 input silently INVERTED by a `* 255` wraparound
  (`sepia/transforms/structural.py:_to_pil_uint8`),
* a client config that disagrees with itself (`layer_indices` against
  `encoder_channels`, a fixed input size against the patch grid), or with
  the forward it configures (`in_features` against the width the tile
  encoder emits under `extract_mode`).
"""

import numpy as np
import pytest
from huggingface_hub.errors import GatedRepoError

from leaderboard.models import MODELS
from scripts.smoke import models as smoke_models
from scripts.smoke.result import FAILED, OK, SKIPPED, failure
from sepia.transforms import structural
from sepia.transforms.base import Compose
from sepia.transforms.photometric import Normalize
from sepia.transforms.structural import ResizeToPatchGrid


@pytest.fixture(scope="module")
def master_config() -> dict:
    """The real leaderboard config, loaded once for the module."""
    return smoke_models.load_master_config()


# ------------------------------------------------------------------------------
# The transform contract.
# ------------------------------------------------------------------------------


def _normalized_chain(patch_size: int = 14, optimal_size: int = 224) -> Compose:
    """A `ResizeToPatchGrid` + `Normalize` chain, as every client declares."""
    return Compose([
        ResizeToPatchGrid(patch_size=patch_size, optimal_size=optimal_size),
        Normalize(mean=(0.5, 0.5, 0.5), std=(0.5, 0.5, 0.5)),
    ])


class TestTransformContract:
    def test_the_real_resize_transform_satisfies_the_contract(self):
        """The passing baseline, so a later failure means something."""
        tile = smoke_models.synthetic_tile(256)
        probe = smoke_models.probe_transform(_normalized_chain(), tile)
        problems, _ = smoke_models.check_transform_contract(probe, tile)
        assert problems == [], (
            f"the shipped ResizeToPatchGrid violated its own output "
            f"contract: {problems}"
        )
        assert probe.pre_normalize.dtype == np.float32
        assert probe.pre_normalize.max() <= 1.0

    def test_a_uint8_wraparound_inversion_is_caught(self, monkeypatch):
        """An intensity inversion of the dense input is detected.

        A `_to_pil_uint8` that does `(image * 255)` unconditionally wraps a
        uint8 array modulo 256, and since 255 == -1 (mod 256) the result is
        exactly `(256 - v) % 256` -- an intensity inversion. A mid-grey 200
        reaches the backbone as 56. Dtype and range checks both still pass
        on the inverted array; only the ramp's direction changes.
        """

        def inverting_to_pil(image):
            from PIL import Image

            return Image.fromarray((image * 255).astype(np.uint8))

        monkeypatch.setattr(structural, "_to_pil_uint8", inverting_to_pil)

        tile = smoke_models.synthetic_tile(256)
        probe = smoke_models.probe_transform(_normalized_chain(), tile)
        problems, _ = smoke_models.check_transform_contract(probe, tile)

        assert any("not monotonically" in problem for problem in problems), (
            "the inverted ramp was not detected. Reported problems: "
            f"{problems}. Dtype and range alone cannot see this bug -- the "
            "ramp direction is the only signal."
        )

    def test_a_uint8_passthrough_is_caught(self, monkeypatch):
        """The no-resize branch must scale its input too.

        If `ResizeToPatchGrid`'s early return handed the untouched uint8
        array downstream, a tile whose size already matched the patch grid
        would reach `Normalize` as raw [0, 255] and a 200 would become
        399.0 -- while a tile of any other size took the resizing branch and
        was scaled correctly. Two models on one dataset could receive two
        differently-broken input distributions.
        """
        monkeypatch.setattr(structural, "_as_float01", lambda image: image)

        # 224 is already a whole number of 14px patches and <= optimal, so
        # this tile takes the no-op branch.
        tile = smoke_models.synthetic_tile(224)
        probe = smoke_models.probe_transform(_normalized_chain(), tile)
        problems, _ = smoke_models.check_transform_contract(probe, tile)

        assert any("dtype is uint8" in problem for problem in problems), (
            f"raw uint8 reaching Normalize was not detected: {problems}"
        )
        assert any("range is" in problem for problem in problems), (
            f"the [0, 255] range reaching Normalize was not flagged: {problems}"
        )

    def test_a_normalize_only_chain_is_a_note_not_a_failure(self):
        """`tiny_backbone` declares `Normalize` and nothing else.

        No stage of its `model_transform` is responsible for the uint8 ->
        float32 conversion, so there is no contract for this harness to
        hold it to -- but the consequence (raw [0, 255] reaching Normalize
        on the online path) has to stay visible, or the fixture quietly
        diverges from every real model.
        """
        tile = smoke_models.synthetic_tile(64)
        chain = Compose([Normalize(mean=[0.5] * 3, std=[0.5] * 3)])
        probe = smoke_models.probe_transform(chain, tile)
        problems, notes = smoke_models.check_transform_contract(probe, tile)

        assert problems == [], (
            f"a Normalize-only config was failed rather than noted: {problems}"
        )
        assert any("raw [0, 255]" in note for note in notes), (
            f"the raw-uint8 consequence was not reported at all: {notes}"
        )


class TestExpectedSide:
    @pytest.mark.parametrize(
        ("side", "patch", "optimal", "upsample", "want"),
        [
            # At or above optimal_size: resize down to optimal_size,
            # snapped to the patch grid.
            (256, 14, 224, False, 224),
            (256, 14, 256, False, 252),
            (256, 8, 256, False, 256),
            # Below optimal_size and variable-input: native, snapped down.
            # mihic (128px) and endonuke (200px) are the real cases.
            (128, 14, 224, False, 126),
            (200, 16, 224, False, 192),
            (128, 14, 448, False, 126),
            # Fixed-input backbone (CONCH): exactly
            # optimal_size in both directions.
            (128, 14, 224, True, 224),
            (256, 16, 512, True, 512),
        ],
    )
    def test_policy_matches_the_transform(
        self, side, patch, optimal, upsample, want
    ):
        """`ResizeSpec.expected_side` restates the documented policy; it
        must agree with what `ResizeToPatchGrid` actually does.

        The restatement is deliberate -- calling `_target` would make the
        harness's assertion tautological -- so this test is what keeps the
        two from drifting apart.
        """
        spec = smoke_models.ResizeSpec(patch, optimal, upsample)
        assert spec.expected_side(side) == want, (
            f"policy says {spec.expected_side(side)} for a {side}px tile "
            f"(patch {patch}, optimal {optimal}, upsample {upsample}), "
            f"expected {want}"
        )

        transform = ResizeToPatchGrid(
            patch_size=patch, optimal_size=optimal, allow_upsample=upsample
        )
        image, _ = transform(smoke_models.synthetic_tile(side))
        assert image.shape[:2] == (want, want), (
            f"ResizeToPatchGrid produced {image.shape[:2]} but the policy "
            f"restated in ResizeSpec says {(want, want)}; one of the two "
            "has changed without the other"
        )


# ------------------------------------------------------------------------------
# Config findings.
# ------------------------------------------------------------------------------


def _config(**head) -> dict:
    base = {
        "extract": {"extract_mode": "cls"},
        "head": {"in_features": 768},
        "dataset": {},
    }
    head_section: dict = base["head"]  # type: ignore[assignment]
    head_section.update(head)
    return base


class TestConfigFindings:
    def test_a_consistent_cls_config_reports_nothing(self):
        assert smoke_models.config_findings(_config()) == []

    def test_layer_indices_and_encoder_channels_must_be_the_same_length(self):
        """`DenseEncoder` sizes the adapter off `encoder_channels` and
        reads the blocks of `layer_indices`.
        With more channels than indices the adapter indexes past the end of
        the hidden-state list; with fewer, the last captured layer is
        silently discarded.
        """
        config = _config(
            layer_indices=[2, 5, 8, 11], encoder_channels=[96, 192, 384]
        )
        findings = smoke_models.config_findings(config)
        assert any("4 entries" in f and "3" in f for f in findings), (
            f"a length mismatch between layer_indices and encoder_channels "
            f"passed: {findings}"
        )

    def test_allow_upsample_needs_a_whole_number_of_patches(self):
        """A fixed-input backbone is fed exactly `optimal_size`, which the
        transform cannot round -- so an indivisible value means config and
        architecture disagree and the forward pass would fail anyway.
        """
        config = _config()
        config["dataset"]["model_transform"] = {
            "type": "ResizeToPatchGrid",
            "patch_size": 16,
            "optimal_size": 230,
            "allow_upsample": True,
        }
        findings = smoke_models.config_findings(config)
        assert any("whole number of 16px patches" in f for f in findings), (
            f"an indivisible optimal_size on a fixed-input backbone passed: "
            f"{findings}"
        )


# ------------------------------------------------------------------------------
# End to end, on the one backbone that needs no weights.
# ------------------------------------------------------------------------------


class TestAgainstTinyBackbone:
    def test_the_tile_half_passes(self, master_config):
        row = smoke_models.check_model_tile(
            "tiny_backbone", master_config, tile_sizes=(64,), batch_size=2
        )
        assert row.status == OK, (
            f"the tile check failed on the weightless fixture: {row.detail}"
        )
        assert "width=8" in row.detail, (
            f"the measured width was not reported: {row.detail!r}"
        )

    def test_the_dense_half_passes_and_reports_its_levels(self, master_config):
        row = smoke_models.check_model_dense(
            "tiny_backbone", master_config, tile_sizes=(64,), batch_size=2
        )
        assert row.status == OK, (
            f"the dense check failed on the weightless fixture: {row.detail}"
        )
        assert "3 levels" in row.detail, (
            "the level count must be reported: it is what the UNet decoder "
            f"consumes. Got {row.detail!r}"
        )

    def test_a_wrong_declared_width_is_caught(self, master_config, monkeypatch):
        """The forward width is asserted against `head.in_features`, so a
        config claiming the wrong width has to fail rather than be adopted.

        Falsified in memory only: no test here writes to a file under
        `leaderboard/configs/`.
        """
        original = smoke_models.build_model_config

        def falsified(cfg, model_key, dataset_key, device="cpu"):
            merged = original(cfg, model_key, dataset_key, device=device)
            merged["head"] = {**merged["head"], "in_features": 9999}
            return merged

        monkeypatch.setattr(smoke_models, "build_model_config", falsified)
        row = smoke_models.check_model_tile(
            "tiny_backbone", master_config, tile_sizes=(64,), batch_size=2
        )

        assert row.status == FAILED, (
            "a config declaring in_features=9999 for an 8-wide backbone "
            "was accepted"
        )
        assert "9999" in row.detail, (
            f"the failure did not name the declared width: {row.detail!r}"
        )


class TestAcrossEveryRegisteredModel:
    def test_every_model_config_is_internally_consistent(self, master_config):
        """Runs the weightless half of the harness over every registered
        backbone: a patch-size disagreement between a client config and the
        model's construction fails here at config level, with no weights,
        no network, pure numpy.
        """
        rows = [
            smoke_models.check_model_config(key, master_config)
            for key in MODELS
        ]
        failed = {row.name: row.detail for row in rows if row.status == FAILED}
        assert not failed, (
            f"{len(failed)} model config(s) are internally inconsistent: "
            f"{failed}"
        )

    def test_every_model_has_a_dense_half(self):
        """Every registered model's backbone implements `block_tokens`, so
        `dense_encoder` builds for it and no model is silently skipped on
        the dense cohorts (`tiny_backbone` returns its maps itself).

        Reads the classes rather than calling `check_model_dense` across
        the models: that call loads weights, and this suite must never
        download a checkpoint.
        """
        import inspect
        import sys

        from leaderboard.models.backbone import Backbone, HFViT, TimmViT

        classes = {TimmViT, HFViT}
        for build in MODELS.values():
            module = sys.modules[build.__module__]
            classes |= {
                c
                for _, c in inspect.getmembers(module, inspect.isclass)
                if issubclass(c, Backbone) and c.__module__ == module.__name__
            }
        without_dense = sorted(
            c.__qualname__
            for c in classes
            if c.block_tokens is Backbone.block_tokens
        )
        assert without_dense == [], (
            f"backbones without block_tokens: {without_dense}. Their models "
            "would fail on all the dense cohorts."
        )


def test_a_gated_repository_is_skipped_not_failed():
    row = failure("squall", "model", GatedRepoError("gated"))
    assert row.status == SKIPPED and not row.failed
    assert failure("squall", "model", OSError("gated repo")).status == SKIPPED
    assert failure("squall", "model", OSError("no such file")).status == FAILED
