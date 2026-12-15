"""
Every model file, `leaderboard/models/<key>/model.py`, built without weights.

Each `build()` runs against fake constructors (`timm.create_model`,
`transformers.AutoModel` and `ViTModel`, `huggingface_hub.hf_hub_download`)
that record what they were asked for and return a tiny stand-in, so the
test sees the construction each file makes: the Hub repository is the
file's `HF_REPO`, the timm scheme and arguments are the ones the published
runs used, remote code is trusted where the model ships it, no revision is
asked for, and what comes back is a `Backbone`. No real weights are
loaded here.
"""

import importlib.util
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
import torch.nn as nn

from leaderboard.models import MODELS
from leaderboard.models.backbone import Backbone, HFViT, TimmViT
from tests.leaderboard.models.test_conch_v1_5 import (
    _FakeConchTower,
    _TitanStyleTrunk,
)
from tests.leaderboard.models.test_genbio_pathfm import _FakePathFM
from tests.leaderboard.models.test_omni_l import _FakeOmni
from tests.leaderboard.models.test_rudolfv2 import _FakeRudolf

timm = pytest.importorskip("timm")
pytest.importorskip("transformers")
pytest.importorskip("huggingface_hub")

KEYS = [k for k in MODELS if k != "tiny_backbone"]

# Every key is built the same way, generically: a timm model is recognised
# by its `create_model` call (expected `hf-hub:<HF_REPO>`, pretrained, with
# `dynamic_img_size=True`), any other by its Hub calls naming `HF_REPO`.
# The sets below list only the exceptions, so a new model following
# `docs/adding_a_model.md` needs no entry here.

#: timm models whose published runs' string used the `hf_hub:` scheme.
TIMM_HF_HUB_SCHEME = {
    "gigapath",
    "squall",
    "stainnet_b",
}
#: timm models built without `dynamic_img_size=True`: pathryoshka_b's Hub
#: config sets it; gpfm builds a bare architecture (its own test).
TIMM_WITHOUT_DYNAMIC_KWARG = {"pathryoshka_b", "gpfm"}
#: Models whose repository ships its own code: `trust_remote_code=True`.
REMOTE_CODE = {
    "conch_v1_5",
    "genbio_pathfm",
    "hibou_l",
    "mettle",
    "mettle15",
    "omni_l",
    "rudolfv2",
}
#: Bare files that hold a whole detector rather than a backbone, with the
#: state-dict prefix the backbone sits under (nemo_open: RF-DETR).
DETECTOR_CHECKPOINTS = {"best_ema.pth": "backbone.0.encoder.encoder."}


def _module(key: str):
    return sys.modules[MODELS[key].__module__]


def _tiny_vit(patch_size: int = 14, reg_tokens: int = 0) -> nn.Module:
    from timm.models.vision_transformer import VisionTransformer

    torch.manual_seed(0)
    return VisionTransformer(
        img_size=2 * patch_size,
        patch_size=patch_size,
        embed_dim=16,
        depth=2,
        num_heads=2,
        num_classes=0,
        reg_tokens=reg_tokens,
    )


class _FakeHF(nn.Module):
    """A transformers ViT: `config.patch_size` and `config.hidden_size`."""

    def __init__(self):
        super().__init__()
        self.config = SimpleNamespace(patch_size=14, hidden_size=16)


def _fake_automodel(repo: str) -> nn.Module:
    """What `AutoModel.from_pretrained(repo)` returns, by repository."""
    if repo in ("slideflow-labs/mettle-1", "slideflow-labs/mettle-1.5"):
        model = nn.Module()
        model.backbone = _tiny_vit(reg_tokens=4)
        model.head = nn.Linear(16, 16)
        model.config = SimpleNamespace(num_register_tokens=4)
        return model
    if repo == "sofieneb/omni-large":
        return _FakeOmni()
    if repo == "MahmoodLab/TITAN":
        tower = _FakeConchTower(_TitanStyleTrunk(_tiny_vit(patch_size=2)))
        return SimpleNamespace(return_conch=lambda: (tower, None))
    if repo == "genbio-ai/genbio-pathfm":
        return _FakePathFM()
    if repo.startswith("Aignostics/RudolfV-2"):
        return _FakeRudolf()
    return _FakeHF()


@pytest.fixture
def calls(monkeypatch, tmp_path, fake_transformers):
    """Fake constructors; every call lands in the returned list."""
    calls: list[dict] = []

    def create_model(name, pretrained=False, **kwargs):
        calls.append({
            "fn": "create_model",
            "name": name,
            "pretrained": pretrained,
            **kwargs,
        })
        return _tiny_vit(patch_size=kwargs.get("patch_size", 14))

    class FakeAutoModel:
        @staticmethod
        def from_pretrained(repo, **kwargs):
            calls.append({"fn": "AutoModel", "repo": repo, **kwargs})
            return _fake_automodel(repo)

    class FakeViTModel:
        @staticmethod
        def from_pretrained(repo, **kwargs):
            calls.append({"fn": "ViTModel", "repo": repo, **kwargs})
            return _FakeHF()

    def hf_hub_download(repo_id, filename, **kwargs):
        calls.append({
            "fn": "hf_hub_download",
            "repo": repo_id,
            "filename": filename,
            **kwargs,
        })
        path = tmp_path / filename
        state = _tiny_vit().state_dict()
        if filename in DETECTOR_CHECKPOINTS:
            # A whole detector: the ViT under its prefix, beside a decoder
            # tensor the build must leave out of its strict load.
            prefix = DETECTOR_CHECKPOINTS[filename]
            state = {
                "model": {
                    **{prefix + k: v for k, v in state.items()},
                    "transformer.decoder.norm.weight": torch.ones(4),
                }
            }
        torch.save(state, path)
        return str(path)

    monkeypatch.setattr("timm.create_model", create_model)
    fake_transformers(AutoModel=FakeAutoModel, ViTModel=FakeViTModel)
    monkeypatch.setattr("huggingface_hub.hf_hub_download", hf_hub_download)
    return calls


def _timm_call(calls: list[dict]) -> dict | None:
    """The `create_model` call of a timm model's build, or None."""
    timm_calls = [c for c in calls if c["fn"] == "create_model"]
    return timm_calls[0] if timm_calls else None


@pytest.mark.parametrize("key", KEYS)
def test_every_build_returns_a_backbone_from_its_hf_repo(key, calls):
    backbone = MODELS[key]()

    assert isinstance(backbone, Backbone)
    assert all("revision" not in c for c in calls), calls
    repo = _module(key).HF_REPO
    hub = [c for c in calls if c["fn"] != "create_model"]
    timm_call = _timm_call(calls)
    if timm_call is not None and not hub:
        scheme = "hf_hub" if key in TIMM_HF_HUB_SCHEME else "hf-hub"
        assert isinstance(backbone, TimmViT)
        assert timm_call["name"] == f"{scheme}:{repo}"
        assert timm_call["pretrained"] is True
        # Interpolated position embeddings: a cohort smaller than the
        # pretrained grid is fed at its snapped size.
        if key not in TIMM_WITHOUT_DYNAMIC_KWARG:
            assert timm_call["dynamic_img_size"] is True
    else:
        assert hub and all(c["repo"] == repo for c in hub), calls
    for call in calls:
        if call["fn"] == "AutoModel" and key in REMOTE_CODE:
            assert call.get("trust_remote_code") is True, key
    assert backbone.patch_size > 0
    assert backbone.dense_dim > 0


def test_pathryoshka_b_takes_no_keyword(calls):
    MODELS["pathryoshka_b"]()

    assert set(calls[0]) == {"fn", "name", "pretrained"}


def test_the_swiglu_models_pass_their_mlp(calls):
    for key in (
        "h0_mini",
        "squall",
        "uni2h",
        "virchow",
        "virchow2",
    ):
        calls.clear()
        MODELS[key]()
        assert calls[0]["mlp_layer"] is timm.layers.SwiGLUPacked, key
        assert calls[0]["act_layer"] is torch.nn.SiLU, key


def test_squall_models_are_patch_8_and_uni2h_takes_mahmoods_kwargs(calls):
    for key in ("squall",):
        calls.clear()
        MODELS[key]()
        assert calls[0]["patch_size"] == 8, key
        assert "mlp_ratio" not in calls[0], key

    calls.clear()
    MODELS["uni2h"]()
    assert {
        k: calls[0][k]
        for k in (
            "embed_dim",
            "depth",
            "num_heads",
            "reg_tokens",
            "num_classes",
        )
    } == {
        "embed_dim": 1536,
        "depth": 24,
        "num_heads": 24,
        "reg_tokens": 8,
        "num_classes": 0,
    }


def test_gpfm_loads_its_bare_checkpoint_into_a_dinov2_vit_l(calls):
    backbone = MODELS["gpfm"]()

    download, create = calls
    assert download["fn"] == "hf_hub_download"
    assert (download["repo"], download["filename"]) == (
        "majiabo/GPFM",
        "GPFM.pth",
    )
    assert create["name"] == "vit_large_patch14_dinov2.lvd142m"
    assert create["pretrained"] is False
    assert (create["img_size"], create["init_values"]) == (224, 1e-5)
    assert isinstance(backbone, TimmViT)


def test_nemo_open_loads_only_the_encoder_of_its_detector(calls):
    """The fake checkpoint holds a decoder tensor too: a strict load of the
    whole state dict would fail, so passing proves the encoder was cut out.
    """
    backbone = MODELS["nemo_open"]()

    download, create = calls
    assert (download["repo"], download["filename"]) == (
        "octopath-ai/Nemo-Open",
        "best_ema.pth",
    )
    assert create["name"] == "vit_huge_patch14_224"
    assert create["pretrained"] is False
    # UNI2-h's architecture, the base the detector fine-tuned.
    assert {
        k: create[k]
        for k in ("embed_dim", "depth", "num_heads", "reg_tokens", "patch_size")
    } == {
        "embed_dim": 1536,
        "depth": 24,
        "num_heads": 24,
        "reg_tokens": 8,
        "patch_size": 14,
    }
    assert create["mlp_layer"] is timm.layers.SwiGLUPacked
    assert create["dynamic_img_size"] is True
    assert isinstance(backbone, TimmViT)


@pytest.mark.parametrize("key", ["hibou_l", "midnight", "phikon_v2"])
def test_dinov2_style_models_do_not_interpolate_by_flag(key, calls):
    backbone = MODELS[key]()

    assert type(backbone) is HFViT
    assert backbone.interpolate_pos_encoding is False


@pytest.mark.parametrize("key", list(MODELS))
def test_models_maps_each_key_to_its_model_file(key):
    """No re-export file: the folder holds `model.py` (and its own helpers
    when it has any), with no `__init__.py`, and `MODELS` imports the
    implementation module.
    """
    module = _module(key)
    origin = importlib.util.find_spec(module.__name__).origin
    assert origin.endswith(f"leaderboard/models/{key}/model.py")
    assert not (Path(origin).parent / "__init__.py").exists()
    assert MODELS[key] is module.build
