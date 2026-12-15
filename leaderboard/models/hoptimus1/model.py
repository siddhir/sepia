"""H-optimus-1 (bioptimus/H-optimus-1): a timm ViT-g/14. Gated."""

from dotenv import load_dotenv

from leaderboard.models.backbone import TimmViT

#: What `make setup` checks access to and downloads.
HF_REPO = "bioptimus/H-optimus-1"


def build() -> TimmViT:
    """The backbone, on the CPU, with its Hub weights."""
    # Before timm reads the Hub cache path: .env carries HF_TOKEN, HF_HOME.
    load_dotenv()
    import timm

    return TimmViT(
        timm.create_model(
            f"hf-hub:{HF_REPO}",
            pretrained=True,
            init_values=1e-5,
            dynamic_img_size=True,
        )
    )
