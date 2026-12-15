"""H0-mini (bioptimus/H0-mini): a timm ViT-B/14 with SwiGLU."""

from dotenv import load_dotenv

from leaderboard.models.backbone import TimmViT

#: What `make setup` checks access to and downloads.
HF_REPO = "bioptimus/H0-mini"


def build() -> TimmViT:
    """The backbone, on the CPU, with its Hub weights."""
    # Before timm reads the Hub cache path: .env carries HF_TOKEN, HF_HOME.
    load_dotenv()
    import timm
    import torch

    return TimmViT(
        timm.create_model(
            f"hf-hub:{HF_REPO}",
            pretrained=True,
            mlp_layer=timm.layers.SwiGLUPacked,
            act_layer=torch.nn.SiLU,
            dynamic_img_size=True,
        )
    )
