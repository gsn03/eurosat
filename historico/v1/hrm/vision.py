"""ResNet-18 with spatial mixers after layer2 or inside the early blocks."""

import torch
from torch import Tensor, nn
from torchvision.models import resnet18
from torchvision.ops import StochasticDepth

from .module import HRMv0


class AttentionMixer(nn.Module):
    def __init__(self, dim: int = 128, *, drop_path: float = 0.0) -> None:
        super().__init__()
        self.norm = nn.LayerNorm(dim)
        self.attention = nn.MultiheadAttention(dim, num_heads=4, batch_first=True)
        self.gamma = nn.Parameter(torch.tensor(0.1))
        self.drop_path = StochasticDepth(drop_path, "row")

    def forward(self, x: Tensor) -> Tensor:
        tokens = self.norm(x.flatten(2).transpose(1, 2))
        update, _ = self.attention(tokens, tokens, tokens, need_weights=False)
        return x + self.drop_path(self.gamma * update.transpose(1, 2).reshape_as(x))


MIXERS = (
    "baseline", "hrm", "hierarchical", "flat", "attention", "resistance-weights", "resistance-partition"
)
ACTIVATION_DROPOUT = 0.10
CLASSIFIER_DROPOUT = 0.25
RESNET_L12_STAGES = {
    "baseline": (), "hrm-l1": (1,), "hrm-l2": (2,), "hrm-l12": (1, 2), "attention-l12": (1, 2),
}


def resnet18_l12(variant: str, num_classes: int) -> nn.Module:
    if variant not in RESNET_L12_STAGES:
        raise ValueError(f"Unknown ResNet-18 block variant: {variant}")

    model = resnet18(weights=None, num_classes=num_classes)
    stages = RESNET_L12_STAGES[variant]
    # The original stem gives 8×8 and 4×4 maps on CIFAR. BasicBlock adds the skip after bn2.
    for stage, blocks, channels, groups in ((1, model.layer1, 64, 16), (2, model.layer2, 128, 4)):
        if stage in stages:
            for block in blocks:
                mixer = AttentionMixer(channels) if variant == "attention-l12" else HRMv0(channels, groups=groups)
                block.bn2 = nn.Sequential(block.bn2, mixer)
    return model


class ResNet18Mixer(nn.Module):
    def __init__(self, mixer: str = "baseline", num_classes: int = 2, *, regularized: bool = False,
                 graph_dim: int = 32, drop_path: float = 0.0) -> None:
        super().__init__()
        if mixer not in MIXERS:
            raise ValueError(f"Unknown mixer: {mixer}")
        self.backbone = resnet18(weights=None, num_classes=num_classes)
        if mixer == "baseline":
            self.mixer: nn.Module = nn.Identity()
        elif mixer == "attention":
            self.mixer = AttentionMixer(drop_path=drop_path)
        else:
            self.mixer = HRMv0(
                graph_dim=graph_dim,
                resistance_weights=mixer in {"hrm", "resistance-weights"},
                resistance_partition=mixer in {"hrm", "resistance-partition"},
                hierarchy=mixer != "flat",
                drop_path=drop_path,
            )
        self.mixer_output_norm = nn.BatchNorm2d(128) if regularized else nn.Identity()
        self.activation_dropout = nn.Dropout(ACTIVATION_DROPOUT) if regularized else nn.Identity()
        self.classifier_input = (
            nn.Sequential(nn.LayerNorm(self.backbone.fc.in_features), nn.Dropout(CLASSIFIER_DROPOUT))
            if regularized else nn.Identity()
        )

    def layer2_features(self, x: Tensor) -> Tensor:
        net = self.backbone
        return net.layer2(net.layer1(net.maxpool(net.relu(net.bn1(net.conv1(x))))))

    def forward(self, x: Tensor) -> Tensor:
        net = self.backbone
        x = self.mixer_output_norm(self.mixer(self.layer2_features(x)))
        x = net.layer4(net.layer3(x))
        x = self.activation_dropout(x)
        return net.fc(self.classifier_input(net.avgpool(x).flatten(1)))
