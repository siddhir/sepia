"""Squall, Waiv's IHC and H&E foundation model: a DINOv2 ViT-g/8 with four
registers, followed by high-resolution post-training and robustness
fine-tuning (private weights).
"""

from dotenv import load_dotenv

from leaderboard.models.backbone import TimmViT

#: What `make setup` checks access to and downloads.
HF_REPO = "wearewaiv/squall"


def build() -> TimmViT:
    """The backbone, on the CPU, with its Hub weights."""
    # Before timm reads the Hub cache path: .env carries HF_TOKEN, HF_HOME.
    load_dotenv()
    import timm
    import torch

    # The MLP width comes from the Hub config: never pass mlp_ratio.
    return TimmViT(
        timm.create_model(
            f"hf_hub:{HF_REPO}",
            pretrained=True,
            mlp_layer=timm.layers.SwiGLUPacked,
            act_layer=torch.nn.SiLU,
            # Patch 8 under a patch14 arch name: the client's patch_size.
            patch_size=8,
            dynamic_img_size=True,
        )
    )
