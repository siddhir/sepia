"""Kaiko ViT-B/8, the timm port of kaiko.ai's checkpoint."""

from dotenv import load_dotenv

from leaderboard.models.backbone import TimmViT

#: What `make setup` checks access to and downloads.
HF_REPO = "1aurent/vit_base_patch8_224.kaiko_ai_towards_large_pathology_fms"


def build() -> TimmViT:
    """The backbone, on the CPU, with its Hub weights."""
    # Before timm reads the Hub cache path: .env carries HF_TOKEN, HF_HOME.
    load_dotenv()
    import timm

    return TimmViT(
        timm.create_model(
            f"hf-hub:{HF_REPO}", pretrained=True, dynamic_img_size=True
        )
    )
