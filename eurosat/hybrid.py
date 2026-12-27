"""Protótipo EuroSAT da rede híbrida global e local, com recortes nativos de 24 px."""

import torch
from torch import nn
from torch.nn import functional as F

from .data import CLASSES
from .models import Attention, BasicBlock, conv_bn, hrm


class Hybrid(nn.Module):
    crop = 24
    stride = 8
    grid = 6

    def __init__(self, name):
        super().__init__()
        self.variant = int(name[-1])
        self.stem = nn.Sequential(conv_bn(3, 64, 5, 2), nn.ReLU(), BasicBlock(64, 96, 2))
        self.context = nn.Sequential(BasicBlock(96, 128, 2), BasicBlock(128, 128, 1))
        self.lateral = conv_bn(128, 96, 1)
        self.scales = nn.ModuleList(conv_bn(96, 32, kernel) for kernel in (1, 3, 5))
        self.refine = BasicBlock(96, 96, 1)
        if self.variant == 6:
            # Keep the convolutional paths while removing the explicit additive skips.
            for block in (self.stem[-1], *self.context, self.refine):
                block.skip = ZeroSkip()
        self.mixer = nn.Identity()
        if self.variant == 7:
            self.mixer = hrm(96)
        elif self.variant == 8:
            self.mixer = Attention(96)
        self.dim = 96
        if self.variant != 0:
            self.selector = nn.Conv2d(96, len(CLASSES), 1)
            self.local = nn.Sequential(conv_bn(3, 32, 3, 2), nn.ReLU(), BasicBlock(32, 48, 2),
                                       BasicBlock(48, 64, 2), nn.AdaptiveAvgPool2d(1), nn.Flatten(1))
            self.dim += 3 * 64

    def forward(self, x, crop_keys=None):
        fine = self.stem(x)
        contextual = self.lateral(self.context(fine))
        contextual = F.interpolate(contextual, fine.shape[-2:], mode="bilinear", align_corners=False)
        features = torch.cat([scale(fine + contextual) for scale in self.scales], dim=1)
        if self.variant != 6:
            features = features + fine
        features = self.mixer(self.refine(F.relu(features)))
        global_vector = features.mean(dim=(-1, -2))
        if self.variant == 0:
            return global_vector
        logits = self.selector(F.adaptive_avg_pool2d(features, (self.grid, self.grid))).flatten(2)
        scores = logits.logsumexp(dim=1)
        if self.variant == 2:
            if crop_keys is None:
                raise ValueError("H2 precisa dos índices de recorte determinados por ID da imagem.")
            indices = crop_keys
            weights = torch.ones_like(indices, dtype=x.dtype)
        else:
            indices = scores.topk(3, dim=1).indices
            weights = scores.softmax(1).gather(1, indices) * (self.grid ** 2)
        patches = F.unfold(x, kernel_size=self.crop, stride=self.stride)
        chosen = patches.gather(2, indices[:, None].expand(-1, patches.size(1), -1))
        crops = chosen.transpose(1, 2).reshape(-1, 3, self.crop, self.crop)
        local_vectors = self.local(crops).reshape(x.size(0), 3, -1) * weights[..., None]
        selector_loss_logits = logits.amax(-1) if self.variant not in {2, 3} else None
        return torch.cat((global_vector, local_vectors.flatten(1)), dim=1), selector_loss_logits


class ZeroSkip(nn.Module):
    def forward(self, _):
        return 0
