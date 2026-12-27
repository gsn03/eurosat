"""Arquiteturas de 64 px e adaptações explícitas das redes do torchvision."""

import torch
from torch import nn
from torch.nn import functional as F

from .config import REGIMES
from .data import CLASSES, SUPERCLASSES
from .hrm import HRMv0

RESNET = {"resnet18", "resnet18-attention", "resnet18-hrm32", "resnet18-hrm64", "resnet18-hrm64-no-resistance"}
CONVNEXT = {"convnext-tiny", "convnext-hrm-replace", "convnext-hrm-complement", "convnext-attention",
            "convnext-hrm-no-resistance"}
METAFORMER = {f"metaformer-{mixer}" for mixer in
              ("identity", "pool", "conv", "attention", "hrm64", "hrm64-no-resistance")}
HYBRID = {f"hybrid-h{i}" for i in (0, 1, 2, 3, 6, 7, 8)}
TORCHVISION = {"alexnet": ("alexnet", 128), "vgg16": ("vgg16", 64), "resnet50": ("resnet50", 64),
               "densenet121": ("densenet121", 64), "inception-v3": ("inception_v3", 299),
               "efficientnet-b0": ("efficientnet_b0", 64), "efficientnetv2-s": ("efficientnet_v2_s", 64),
               "swin-tiny": ("swin_t", 64), "maxvit-tiny": ("maxvit_t", 224)}
MODEL_NAMES = tuple(sorted(RESNET | CONVNEXT | METAFORMER | HYBRID | TORCHVISION.keys() | {"vit-tiny"}))


def input_size(name):
    return TORCHVISION[name][1] if name in TORCHVISION else 64


def conv_bn(in_channels, out_channels, kernel=3, stride=1):
    return nn.Sequential(nn.Conv2d(in_channels, out_channels, kernel, stride, kernel // 2, bias=False),
                         nn.BatchNorm2d(out_channels))


class BasicBlock(nn.Module):
    def __init__(self, channels, out, stride):
        super().__init__()
        self.conv1 = conv_bn(channels, out, stride=stride)
        self.conv2 = conv_bn(out, out)
        self.skip = conv_bn(channels, out, 1, stride) if stride != 1 or channels != out else nn.Identity()

    def forward(self, x):
        return F.relu(self.skip(x) + self.conv2(F.relu(self.conv1(x))))


class Attention(nn.Module):
    def __init__(self, channels, *, residual=True):
        super().__init__()
        self.norm = nn.LayerNorm(channels) if residual else nn.Identity()
        self.mix = nn.MultiheadAttention(channels, 4, batch_first=True)
        self.scale = nn.Parameter(torch.tensor(0.1)) if residual else None

    def forward(self, x):
        tokens = self.norm(x.flatten(2).transpose(1, 2))
        update, _ = self.mix(tokens, tokens, tokens, need_weights=False)
        update = update.transpose(1, 2).reshape_as(x)
        return update if self.scale is None else x + self.scale * update


def hrm(channels, *, groups=16, resistance=True, residual=True):
    return HRMv0(channels, graph_dim=64, groups=groups, resistance_weights=resistance,
                 resistance_partition=resistance, residual=residual, normalize=residual)


class ResNet18(nn.Module):
    dim = 512

    def __init__(self, name):
        super().__init__()
        self.stem = nn.Sequential(conv_bn(3, 64, 7, 2), nn.ReLU(), nn.MaxPool2d(3, 2, 1))
        self.stages = nn.ModuleList(nn.Sequential(BasicBlock(old, new, stride), BasicBlock(new, new, 1))
                                    for old, new, stride in ((64, 64, 1), (64, 128, 2), (128, 256, 2), (256, 512, 2)))
        for module in self.modules():
            if isinstance(module, nn.Conv2d):
                nn.init.kaiming_normal_(module.weight, mode="fan_out", nonlinearity="relu")
        self.mixer = nn.Identity()
        if name.endswith("attention"):
            self.mixer = Attention(128)
        elif "hrm" in name:
            self.mixer = hrm(128, resistance=not name.endswith("no-resistance"))
            if name.endswith("hrm32"):
                projection = self.mixer.graph_proj
                smaller = nn.Linear(128, 32)
                with torch.no_grad():
                    smaller.weight.copy_(projection.weight[:32])
                    smaller.bias.copy_(projection.bias[:32])
                self.mixer.graph_proj = smaller

    def forward(self, x):
        a, b, c, d = self.stages
        x = self.mixer(b(a(self.stem(x))))
        return d(c(x)).mean(dim=(-1, -2))


class LayerNorm2d(nn.LayerNorm):
    def forward(self, x):
        return super().forward(x.permute(0, 2, 3, 1)).permute(0, 3, 1, 2)


class ConvNeXtBlock(nn.Module):
    def __init__(self, channels, drop_path):
        super().__init__()
        self.spatial = nn.Conv2d(channels, channels, 7, padding=3, groups=channels)
        self.mlp = nn.Sequential(nn.LayerNorm(channels, eps=1e-6), nn.Linear(channels, 4 * channels), nn.GELU(),
                                 nn.Linear(4 * channels, channels))
        self.scale = nn.Parameter(torch.full((channels, 1, 1), 1e-6))
        self.drop_path = drop_path

    def forward(self, x):
        update = self.scale * self.mlp(self.spatial(x).permute(0, 2, 3, 1)).permute(0, 3, 1, 2)
        if self.training and self.drop_path:
            keep = 1 - self.drop_path
            mask = torch.rand((x.size(0), 1, 1, 1), device=x.device, dtype=torch.float32) < keep
            update = update * mask / keep
        return x + update


class ConvNeXtTiny(nn.Module):
    dim = 768

    def __init__(self, name):
        super().__init__()
        channels = (96, 192, 384, 768)
        depths = (3, 3, 9, 3)
        self.stem = nn.Sequential(nn.Conv2d(3, channels[0], 4, stride=4), LayerNorm2d(channels[0], eps=1e-6))
        self.stages, self.down = nn.ModuleList(), nn.ModuleList([nn.Identity()])
        for i, (width, depth) in enumerate(zip(channels, depths)):
            if i:
                self.down.append(nn.Sequential(LayerNorm2d(channels[i - 1], eps=1e-6),
                                               nn.Conv2d(channels[i - 1], width, 2, stride=2)))
            self.stages.append(nn.Sequential(*(ConvNeXtBlock(width, 0.1 * (sum(depths[:i]) + j) / 17)
                                                for j in range(depth))))
        self.norm = nn.LayerNorm(self.dim, eps=1e-6)
        for module in self.modules():
            if isinstance(module, (nn.Conv2d, nn.Linear)):
                nn.init.trunc_normal_(module.weight, std=0.02)
                nn.init.zeros_(module.bias)
        if name != "convnext-tiny":
            for block in self.stages[1]:
                replace = name == "convnext-hrm-replace"
                mixer = (Attention(192) if name == "convnext-attention" else
                         hrm(192, residual=not replace, resistance=not name.endswith("no-resistance")))
                block.spatial = mixer if replace else nn.Sequential(block.spatial, mixer)

    def forward(self, x):
        x = self.stem(x)
        for down, stage in zip(self.down, self.stages):
            x = stage(down(x))
        return self.norm(x.mean(dim=(-1, -2)))


class ViTTiny(nn.Module):
    dim = 192

    def __init__(self):
        super().__init__()
        self.patch = nn.Conv2d(3, self.dim, 8, stride=8)
        self.cls = nn.Parameter(torch.zeros(1, 1, self.dim))
        self.position = nn.Parameter(torch.empty(1, 65, self.dim))
        nn.init.trunc_normal_(self.position, std=0.02)
        self.blocks = nn.Sequential(*(nn.TransformerEncoderLayer(self.dim, 3, 4 * self.dim, dropout=0,
                                                                  activation="gelu", batch_first=True,
                                                                  norm_first=True) for _ in range(12)))
        self.norm = nn.LayerNorm(self.dim)

    def forward(self, x):
        patches = self.patch(x).flatten(2).transpose(1, 2)
        tokens = torch.cat((self.cls.expand(x.size(0), -1, -1), patches), dim=1) + self.position
        return self.norm(self.blocks(tokens)[:, 0])


class MetaBlock(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.norm = LayerNorm2d(channels)
        self.mlp = nn.Sequential(LayerNorm2d(channels), nn.Conv2d(channels, 4 * channels, 1), nn.GELU(),
                                 nn.Conv2d(4 * channels, channels, 1))

    def forward(self, x, mixer):
        norm = self.norm(x)
        if isinstance(mixer, nn.AvgPool2d):
            x = x + mixer(norm) - norm
        elif not isinstance(mixer, nn.Identity):
            x = x + mixer(norm)
        return x + self.mlp(x)


class MetaFormer(nn.Module):
    dim = 128

    def __init__(self, name):
        super().__init__()
        self.patch = nn.Conv2d(3, self.dim, 8, stride=8)
        self.position = nn.Parameter(torch.empty(1, self.dim, 8, 8))
        nn.init.trunc_normal_(self.position, std=0.02)
        self.blocks = nn.ModuleList(MetaBlock(self.dim) for _ in range(4))
        self.norm = nn.LayerNorm(self.dim)
        factories = {"identity": nn.Identity, "pool": lambda: nn.AvgPool2d(3, 1, 1, count_include_pad=False),
                     "conv": lambda: nn.Conv2d(self.dim, self.dim, 3, padding=1, groups=self.dim),
                     "attention": lambda: Attention(self.dim, residual=False),
                     "hrm64": lambda: hrm(self.dim, residual=False),
                     "hrm64-no-resistance": lambda: hrm(self.dim, residual=False, resistance=False)}
        self.mixers = nn.ModuleList(factories[name.removeprefix("metaformer-")]() for _ in self.blocks)

    def forward(self, x):
        x = self.patch(x) + self.position
        for block, mixer in zip(self.blocks, self.mixers):
            x = block(x, mixer)
        return self.norm(x.mean(dim=(-1, -2)))


def torchvision_backbone(name):
    try:
        from torchvision import models
    except ImportError as exc:
        raise ValueError(f"Instale torchvision para usar {name}.") from exc
    constructor = getattr(models, TORCHVISION[name][0])
    config = {"aux_logits": False, "init_weights": False} if name == "inception-v3" else {}
    net = constructor(weights=None, **config)
    if hasattr(net, "fc"):
        net.dim, net.fc = net.fc.in_features, nn.Identity()
    elif hasattr(net, "head"):
        net.dim, net.head = net.head.in_features, nn.Identity()
    elif isinstance(net.classifier, nn.Linear):
        net.dim, net.classifier = net.classifier.in_features, nn.Identity()
    else:
        for i in range(len(net.classifier) - 1, -1, -1):
            if isinstance(net.classifier[i], nn.Linear):
                net.dim, net.classifier[i] = net.classifier[i].in_features, nn.Identity()
                break
        # G0–G3 control dropout at the shared final head. Preserve internal VGG/AlexNet dropout.
        if name.startswith("efficientnet"):
            net.classifier[0] = nn.Identity()
    return net


class Classifier(nn.Module):
    def __init__(self, backbone, run):
        super().__init__()
        self.backbone = backbone
        self.random_crops = run.model == "hybrid-h2"
        dropout, _ = REGIMES[run.regime]
        self.dropout = nn.Dropout(dropout)
        # Use the same head initialization in paired variants even when their mixers consume different RNG draws.
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(run.seed + 10091)
            self.fine = nn.Linear(backbone.dim, len(CLASSES))
            self.auxiliary = nn.Linear(backbone.dim, len(SUPERCLASSES)) if run.supervision == "hierarchical" else None

    def forward(self, x, crop_keys=None):
        features = self.backbone(x, crop_keys) if self.random_crops else self.backbone(x)
        if isinstance(features, tuple):
            features, selector = features
        else:
            selector = None
        fine = self.fine(self.dropout(features))
        auxiliary = self.auxiliary(features) if self.auxiliary is not None else None
        return fine, auxiliary, selector


def build(run):
    name = run.model
    if name in RESNET:
        backbone = ResNet18(name)
    elif name in CONVNEXT:
        backbone = ConvNeXtTiny(name)
    elif name == "vit-tiny":
        backbone = ViTTiny()
    elif name in METAFORMER:
        backbone = MetaFormer(name)
    elif name in HYBRID:
        from .hybrid import Hybrid
        backbone = Hybrid(name)
    elif name in TORCHVISION:
        backbone = torchvision_backbone(name)
    else:
        raise ValueError(f"Modelo desconhecido: {name}")
    return Classifier(backbone, run)
