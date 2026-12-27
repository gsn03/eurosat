"""EuroSAT MetaFormer with interchangeable spatial mixers."""

import torch
from torch import Tensor, nn

from .module import HRMv0


METAFORMER_VARIANTS = ("identity", "pool", "conv", "attention", "hrm", "hierarchical")


class ZeroMixer(nn.Module):
    def forward(self, x: Tensor) -> Tensor:
        return x * 0


class MetaFormerBlock(nn.Module):
    def __init__(self, dim: int) -> None:
        super().__init__()
        self.mixer_norm = nn.LayerNorm(dim)
        self.channel_norm = nn.LayerNorm(dim)
        self.channel_mlp = nn.Sequential(nn.Linear(dim, 4 * dim), nn.GELU(), nn.Linear(4 * dim, dim))

    def forward(self, grid: Tensor, mixer: nn.Module) -> Tensor:
        tokens = grid.flatten(2).transpose(1, 2)
        normalized = self.mixer_norm(tokens)
        if isinstance(mixer, nn.MultiheadAttention):
            update, _ = mixer(normalized, normalized, normalized, need_weights=False)
        else:
            spatial = normalized.transpose(1, 2).reshape_as(grid)
            mixed = mixer(spatial)
            if isinstance(mixer, nn.AvgPool2d):
                mixed = mixed - spatial
            update = mixed.flatten(2).transpose(1, 2)
        tokens = tokens + update
        tokens = tokens + self.channel_mlp(self.channel_norm(tokens))
        return tokens.transpose(1, 2).reshape_as(grid)


class MetaFormer(nn.Module):
    def __init__(self, variant: str, num_classes: int) -> None:
        super().__init__()
        if variant not in METAFORMER_VARIANTS:
            raise ValueError(f"Unknown MetaFormer mixer: {variant}")

        dim = 128
        self.patch_embedding = nn.Conv2d(3, dim, kernel_size=8, stride=8)
        self.position = nn.Parameter(torch.empty(1, dim, 8, 8))
        nn.init.trunc_normal_(self.position, std=0.02)
        self.blocks = nn.ModuleList(MetaFormerBlock(dim) for _ in range(4))
        self.classifier = nn.Sequential(nn.LayerNorm(dim), nn.Linear(dim, num_classes))

        # Build the shared layers first to match their initialization across seeded variants.
        factories = {
            "identity": ZeroMixer,
            "pool": lambda: nn.AvgPool2d(3, stride=1, padding=1, count_include_pad=False),
            "conv": lambda: nn.Conv2d(dim, dim, kernel_size=3, padding=1, groups=dim),
            "attention": lambda: nn.MultiheadAttention(dim, 4, batch_first=True),
            "hrm": lambda: HRMv0(dim, graph_dim=64, residual=False, normalize=False),
            "hierarchical": lambda: HRMv0(dim, graph_dim=64, resistance_weights=False, resistance_partition=False,
                                           residual=False, normalize=False),
        }
        self.mixers = nn.ModuleList(factories[variant]() for _ in self.blocks)

    def forward(self, x: Tensor) -> Tensor:
        grid = self.patch_embedding(x) + self.position
        for block, mixer in zip(self.blocks, self.mixers, strict=True):
            grid = block(grid, mixer)
        return self.classifier(grid.mean(dim=(-1, -2)))
