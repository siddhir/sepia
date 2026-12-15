"""RudolfV-2 (Aignostics/RudolfV-2): ViT-g/8 reg8, 2D rotary positions.

Gated on the Hub.
"""

import torch
from dotenv import load_dotenv

from leaderboard.models.backbone import Backbone, HFViT

#: What `make setup` checks access to and downloads. Gated on the Hub:
#: request access before `make setup` caches it.
HF_REPO = "Aignostics/RudolfV-2"


class RudolfV2(HFViT):
    """The remote `RudolfModel`, whose forward takes `pixel_values` and
    `return_dict` only: no `output_hidden_states`.

    `block_tokens` captures the blocks' outputs with forward hooks on
    `model.model.blocks` instead: hooked block `i` returns what timm's
    `forward_intermediates(indices=[i])` would, its raw output with CLS
    and the `config.num_register_tokens` registers in front (dropped).
    The blocks return `(tokens, grid)`. The 2D rotary positions take any
    input size (the config's `img_size` 518 is nominal), so no
    `interpolate_pos_encoding`. The tile embedding is `HFViT`'s, from
    `last_hidden_state`.
    """

    def __init__(self, model: torch.nn.Module):
        # Not HFViT's: RudolfConfig names the width `embed_dim`, not
        # `hidden_size`.
        Backbone.__init__(self)
        self.model = model
        self.patch_size = int(model.config.patch_size)
        self.dense_dim = int(model.config.embed_dim)
        self.num_prefix_tokens = 1 + int(model.config.num_register_tokens)
        self.interpolate_pos_encoding = False

    def block_tokens(
        self, x: torch.Tensor, indices: list[int]
    ) -> list[torch.Tensor]:
        blocks = self.model.model.blocks
        if len(blocks) <= max(indices):
            raise ValueError(
                f"layer_indices {indices} but the model has only "
                f"{len(blocks)} blocks"
            )
        captured: dict[int, torch.Tensor] = {}

        def _capture(i: int):
            def hook(_module, _inputs, output):
                captured[i] = output[0] if isinstance(output, tuple) else output

            return hook

        handles = [
            blocks[i].register_forward_hook(_capture(i)) for i in indices
        ]
        try:
            with torch.no_grad():
                self.model(pixel_values=x)
        finally:
            for handle in handles:
                handle.remove()
        return [captured[i][:, self.num_prefix_tokens :] for i in indices]


def build() -> RudolfV2:
    """The backbone, on the CPU, with its Hub weights."""
    # Before transformers reads the Hub cache path: .env carries HF_TOKEN,
    # HF_HOME.
    load_dotenv()
    from transformers import AutoModel

    return RudolfV2(AutoModel.from_pretrained(HF_REPO, trust_remote_code=True))
