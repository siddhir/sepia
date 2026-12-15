"""Nemo-Open’s fine-tuned UNI2-h encoder, without the RF-DETR detector heads."""

from dotenv import load_dotenv

from leaderboard.models.backbone import TimmViT

HF_REPO = "octopath-ai/Nemo-Open"
HF_FILES = ("best_ema.pth",)

_ENCODER_PREFIX = "backbone.0.encoder.encoder."


def build() -> TimmViT:
    """The backbone, on the CPU, with the detector checkpoint's encoder."""
    load_dotenv()
    import timm
    import torch
    from huggingface_hub import hf_hub_download

    ckpt_path = hf_hub_download(repo_id=HF_REPO, filename=HF_FILES[0])
    checkpoint = torch.load(
        ckpt_path, map_location="cpu", mmap=True, weights_only=True
    )
    state = {
        key.removeprefix(_ENCODER_PREFIX): tensor
        for key, tensor in checkpoint["model"].items()
        if key.startswith(_ENCODER_PREFIX)
    }
    if not state:
        raise KeyError(
            f"{HF_REPO}: no key under {_ENCODER_PREFIX!r} in "
            f"{HF_FILES[0]}; the detector's layout changed."
        )
    # UNI2-h architecture from the upstream inference script; strict load below.
    model = timm.create_model(
        "vit_huge_patch14_224",
        pretrained=False,
        img_size=224,
        patch_size=14,
        depth=24,
        num_heads=24,
        init_values=1e-5,
        embed_dim=1536,
        mlp_ratio=2.66667 * 2,
        num_classes=0,
        no_embed_class=True,
        mlp_layer=timm.layers.SwiGLUPacked,
        act_layer=torch.nn.SiLU,
        reg_tokens=8,
        # The detector ran at 880 px; the benchmark reads 126 to 252 px.
        dynamic_img_size=True,
    )
    model.load_state_dict(state, strict=True)
    return TimmViT(model)
