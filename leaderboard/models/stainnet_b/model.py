"""StainNet-Base (JWonderLand/StainNet-Base): a timm ViT-B/16."""

from dotenv import load_dotenv

from leaderboard.models.backbone import TimmViT

#: What `make setup` checks access to and downloads.
HF_REPO = "JWonderLand/StainNet-Base"


def build() -> TimmViT:
    """The backbone, on the CPU, with its Hub weights."""
    # Before timm reads the Hub cache path: .env carries HF_TOKEN, HF_HOME.
    load_dotenv()
    import timm

    return TimmViT(
        timm.create_model(
            f"hf_hub:{HF_REPO}", pretrained=True, dynamic_img_size=True
        )
    )
