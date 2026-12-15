"""Pathryoshka-B (SchuefflerLab/Pathryoshka-B): a timm ViT-B/14 reg4. Gated."""

from dotenv import load_dotenv

from leaderboard.models.backbone import TimmViT

#: What `make setup` checks access to and downloads. Mixed case on purpose:
#: the Hub is case-insensitive, the local Hub cache is not.
HF_REPO = "SchuefflerLab/Pathryoshka-B"


def build() -> TimmViT:
    """The backbone, on the CPU, with its Hub weights."""
    # Before timm reads the Hub cache path: .env carries HF_TOKEN, HF_HOME.
    load_dotenv()
    import timm

    # No keyword arguments: the Hub config's model_args set
    # dynamic_img_size already.
    return TimmViT(timm.create_model(f"hf-hub:{HF_REPO}", pretrained=True))
