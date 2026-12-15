"""CONCH v1.5, the TITAN patch encoder (MahmoodLab, 2024-12).

Built from TITAN's own remote code, the tower `return_conch()` returns (the
route CLAM and thunder use), rather than the `conch` pip package: v1.5 is
not a CoCa checkpoint and the v1 package cannot load it.
`trust_remote_code` executes TITAN's Hub-side modeling code, which the Hub
cache keeps for offline compute nodes like every other file. Gated:
`MahmoodLab/TITAN` access is per account.

The tower is a ViT-L/16 trunk (1024-d) with an attentional pooler and a
LayerNorm on top: it returns a single (B, 768) embedding and no patch
tokens, so "cls" is its only extract mode, and the dense path walks the
trunk's blocks itself (`Conch.block_tokens`).
"""

import torch
from dotenv import load_dotenv

from leaderboard.models.backbone import Backbone

#: What `make setup` checks access to and downloads: the TITAN repository,
#: whole. `return_conch()` builds the tower from TITAN's remote code and
#: reads its weights, `conch_v1_5_pytorch_model.bin`, from the same
#: snapshot, beside TITAN's config, weights and tokenizer, which
#: `from_pretrained` needs offline.
HF_REPO = "MahmoodLab/TITAN"


class Conch(Backbone):
    """TITAN's CONCH v1.5 tower (`tower`): `tower.trunk`, a ViT-L/16, then
    an attentional pooler and a LayerNorm.

    `embedding` is the tower's own output, the trunk's normed tokens
    through the pooler and the LayerNorm: 768-d, under "cls" only.
    `block_tokens` walks the trunk's blocks (`dense_dim` 1024, the trunk's
    width, not the pooled 768 the tile heads consume: the one model whose
    two widths differ). Nothing is padded or projected.
    """

    modes = ("cls",)
    dense_dim = 1024

    def __init__(self, tower: torch.nn.Module):
        super().__init__()
        self.tower = tower
        self.patch_size = int(tower.trunk.patch_embed.patch_size[0])
        self.num_prefix_tokens = int(tower.trunk.num_prefix_tokens)

    def embedding(self, x: torch.Tensor, mode: str) -> torch.Tensor:
        return self.tower(x)

    def block_tokens(
        self, x: torch.Tensor, indices: list[int]
    ) -> list[torch.Tensor]:
        # NOT get_intermediate_layers: TITAN's remote code (rev dac6773)
        # ships it broken -- its `_intermediate_layers` calls
        # `self._pos_embed(x)` while `_pos_embed` requires `(x, w, h)` for
        # its dynamic-size interpolation, so the call TypeErrors on any
        # input. The vendored trunk predates timm's
        # `forward_intermediates()` too. This walk mirrors the module's own
        # (working) `forward_features` block by block and drops the prefix
        # tokens.
        #
        # Each kept layer is the RAW block output: the trunk's final `norm`
        # is deliberately NOT applied, because the benchmark's dense
        # protocol is that every backbone hands the adapter raw block
        # outputs -- timm's `forward_intermediates` (default `norm=False`),
        # transformers' `hidden_states` (recorded before the final
        # layernorm) and the block hooks (RudolfV-2, genbio_pathfm) all do.
        # Neither the adapter (a 1x1 conv per level, no input norm) nor the
        # decoder's BatchNorm can undo a per-token LayerNorm, so normed
        # tokens would be a protocol difference in the dense scores, not a
        # harmless rescaling. The pooled tile embedding (`embedding`, trunk
        # + attention pooler + LayerNorm) is a separate path and still goes
        # through the trunk's own norm.
        m = self.tower.trunk
        _, _, w, h = x.shape
        take = set(indices)
        t = m.patch_embed(x)
        t = m._pos_embed(t, w, h)  # noqa: SLF001 -- see above
        t = m.patch_drop(t)
        t = m.norm_pre(t)
        outs: list[torch.Tensor] = []
        for i, blk in enumerate(m.blocks):
            t = blk(t)
            if i in take:
                outs.append(t[:, m.num_prefix_tokens :].float())
        return outs


def build() -> Conch:
    """The tower, on the CPU, with its Hub weights; TITAN's slide and
    language parts are discarded.
    """
    # Before transformers reads the Hub cache path: .env carries HF_TOKEN,
    # HF_HOME.
    load_dotenv()
    from transformers import AutoModel

    titan = AutoModel.from_pretrained(HF_REPO, trust_remote_code=True)
    tower, _ = titan.return_conch()
    return Conch(tower)
