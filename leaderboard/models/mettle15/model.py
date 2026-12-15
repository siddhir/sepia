"""METTLE 1.5 (slideflow-labs/mettle-1.5): a timm ViT-g/14 reg4 and a CLS
refinement head, in transformers remote code.

The released successor of the Mettle pre-release (`leaderboard/models/mettle`):
the same remote `MettleModel` class and architecture (H-optimus-0's backbone,
a 16-atom rank-8 head with hidden width 256, 224 px input), different weights.
Kept in its own file, as `docs/adding_a_model.md` asks of custom models.
"""

import torch
from dotenv import load_dotenv

from leaderboard.models.backbone import Backbone

#: What `make setup` checks access to and downloads. Gated with automatic
#: approval once the terms are accepted on the model page (CC BY-NC-ND 4.0),
#: so `.env` needs an `HF_TOKEN` with access; the snapshot carries the remote
#: code.
HF_REPO = "slideflow-labs/mettle-1.5"


class Mettle15(Backbone):
    """The remote `MettleModel`'s timm ViT (`backbone`) and its refinement
    head (`head`), which acts on the pooled CLS only.

    `embedding` under "cls" is the head applied to the backbone's
    final-normed CLS, `MettleModel.encode(x, feature_view="cls")`, the
    card's 1536-d embedding; under "concat", that refined CLS beside the
    mean of the patch tokens with the registers left out, the card's
    `feature_view="cls_mean"`. `block_tokens` is the backbone's own
    `forward_intermediates`: raw block outputs, before the final norm and
    before the head.
    """

    def __init__(self, backbone: torch.nn.Module, head: torch.nn.Module):
        super().__init__()
        self.backbone = backbone
        self.head = head
        self.patch_size = int(backbone.patch_embed.patch_size[0])
        self.dense_dim = int(backbone.embed_dim)
        self.num_prefix_tokens = int(backbone.num_prefix_tokens)

    def _tokens(self, x: torch.Tensor) -> torch.Tensor:
        """The backbone's final-normed tokens with token 0 replaced by the
        head's refinement of it.
        """
        tokens = self.backbone.forward_features(x)
        # As `MettleModel._embeddings`: the head takes the CLS in float32,
        # and the patch mean is taken in float32 too.
        cls = self.head(tokens[:, 0].to(torch.float32)).to(torch.float32)
        return torch.cat(
            [cls.unsqueeze(1), tokens[:, 1:].to(torch.float32)], dim=1
        )

    def embedding(self, x: torch.Tensor, mode: str) -> torch.Tensor:
        output = self._tokens(x)
        cls = output[:, 0]
        if mode == "concat":
            patches = output[:, self.num_prefix_tokens :].mean(1)
            return torch.cat([cls, patches], dim=-1)
        return cls

    def block_tokens(
        self, x: torch.Tensor, indices: list[int]
    ) -> list[torch.Tensor]:
        return self.backbone.forward_intermediates(
            x,
            output_fmt="NLC",
            indices=indices,
            return_prefix_tokens=False,
            intermediates_only=True,
        )


def _force_dynamic_img_size(backbone: torch.nn.Module) -> torch.nn.Module:
    """Turn on `dynamic_img_size` on the built timm ViT, whose constructor
    `MettleModel.__init__` gives no such argument.

    The four attributes move together: clearing `strict_img_size` alone
    leaves `_pos_embed` reading a flattened NLC tensor as NHWC, silently.
    """
    from timm.layers import Format

    patch_embed = getattr(backbone, "patch_embed", None)
    if patch_embed is None:
        raise ValueError(
            "dynamic_img_size cannot be forced: the built backbone has no "
            "`patch_embed`, so it is not a timm VisionTransformer."
        )

    backbone.dynamic_img_size = True
    patch_embed.strict_img_size = False
    patch_embed.flatten = False
    patch_embed.output_fmt = Format.NHWC
    return backbone


def build() -> Mettle15:
    """The backbone, on the CPU, with its Hub weights.

    Refuses a checkpoint without its head (the benchmark scores the refined
    CLS) and a backbone whose prefix-token count disagrees with the config
    (`MettleModel._embeddings` checks it on every forward, and `Mettle15`
    does not go through that method).
    """
    # Before transformers reads the Hub cache path: .env carries HF_TOKEN,
    # HF_HOME.
    load_dotenv()
    from transformers import AutoModel

    model = AutoModel.from_pretrained(HF_REPO, trust_remote_code=True)
    backbone, head = model.backbone, model.head
    if head is None:
        raise ValueError(
            f"{HF_REPO} has `head_enabled: false`: the benchmark scores "
            "Mettle's refined CLS, and there is no head to refine it."
        )
    expected = 1 + int(model.config.num_register_tokens)
    if int(backbone.num_prefix_tokens) != expected:
        raise ValueError(
            f"{HF_REPO}: the backbone has {backbone.num_prefix_tokens} "
            f"prefix tokens, the config implies {expected}."
        )
    return Mettle15(_force_dynamic_img_size(backbone), head)
