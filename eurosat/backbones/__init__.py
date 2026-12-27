"""Backbones declared in this repository and adapted for the EuroSAT heads."""

from torch import nn

from .alexnet import AlexNet
from .densenet import DenseNet
from .efficientnet import efficientnet_b0, efficientnet_v2_s
from .inception import InceptionV3
from .maxvit import maxvit_tiny
from .resnet import resnet50
from .swin import swin_tiny
from .vgg import VGG16

BACKBONES = {
    "alexnet": (AlexNet, 128),
    "vgg16": (VGG16, 64),
    "resnet50": (resnet50, 64),
    "densenet121": (DenseNet, 64),
    "inception-v3": (InceptionV3, 299),
    "efficientnet-b0": (efficientnet_b0, 64),
    "efficientnetv2-s": (efficientnet_v2_s, 64),
    "swin-tiny": (swin_tiny, 64),
    "maxvit-tiny": (maxvit_tiny, 224),
}


def build_backbone(name):
    constructor, _ = BACKBONES[name]
    # Initialize the original classifier before replacing it to preserve the training seed sequence.
    backbone = constructor()
    if name in {"resnet50", "inception-v3"}:
        backbone.dim = backbone.fc.in_features
        backbone.fc = nn.Identity()
    elif name == "swin-tiny":
        backbone.dim = backbone.head.in_features
        backbone.head = nn.Identity()
    elif name == "densenet121":
        backbone.dim = backbone.classifier.in_features
        backbone.classifier = nn.Identity()
    else:
        backbone.dim = backbone.classifier[-1].in_features
        backbone.classifier[-1] = nn.Identity()
        if name.startswith("efficientnet"):
            # EuroSAT applies the configured dropout at its shared classification head.
            backbone.classifier[0] = nn.Identity()
    return backbone
