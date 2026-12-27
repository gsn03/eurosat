import torch
from torch import nn
from torchvision import models as tv
from hrm.module import HRMv0
from hrm.vision import AttentionMixer
from hrm.metaformer import MetaFormer


class Net(nn.Module):
    def __init__(self,arch):
        super().__init__()
        # Build shared parts before adding the operator.
        if arch.startswith('resnet'):
            m=tv.resnet18(weights=None)
            m.conv1=nn.Conv2d(3,64,3,padding=1,bias=False)
            m.maxpool=m.fc=nn.Identity()
            dim=512
        elif arch.startswith('convnext'):
            m=tv.convnext_tiny(weights=None)
            m.classifier[-1]=nn.Identity()
            dim=768
        elif arch.startswith('meta_'):
            m=MetaFormer(arch[5:],10)
            m.classifier[-1]=nn.Identity()
            dim=128
        elif arch=='vit':
            m=tv.vision_transformer.VisionTransformer(image_size=64,patch_size=8,num_layers=12,
                num_heads=3,hidden_dim=192,mlp_dim=768)
            m.heads=nn.Identity()
            dim=192
        else:
            raise ValueError(arch)
        self.encoder=m
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(torch.initial_seed()+11)
            self.drop=nn.Dropout(.25)
            self.fine=nn.Linear(dim,10)
            self.coarse=nn.Linear(dim,4)
        if arch.startswith(('resnet_','convnext_')):
            key=arch.split('_',1)[1]
            d=512 if arch.startswith('resnet') else 192
            if key=='attention':
                op=AttentionMixer(d)
            elif key in ('hrm','no_resistance','hrm32'):
                op=HRMv0(d,graph_dim=32 if key=='hrm32' else 64,
                          resistance_weights=key!='no_resistance',resistance_partition=key!='no_resistance')
            else:
                raise ValueError(key)
            if d==512:
                m.layer4.append(op)
            else:
                m.features[3].append(op)

    def forward(self,x):
        z=self.drop(self.encoder(x))
        return self.fine(z),self.coarse(z)
