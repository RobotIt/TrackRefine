import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.models as models


class MultiScaleMaskEncoder(nn.Module):
    def __init__(self, embed_dim=256):
        super().__init__()
        backbone = models.resnet18(weights=models.ResNet18_Weights.DEFAULT)
        original_conv1 = backbone.conv1

        self.conv1 = nn.Conv2d(1, 64, kernel_size=7, stride=2, padding=3, bias=False)
        with torch.no_grad():
            self.conv1.weight.copy_(original_conv1.weight.sum(dim=1, keepdim=True) / 3.0)

        self.bn1 = backbone.bn1
        self.relu = backbone.relu
        self.maxpool = backbone.maxpool
        self.layer1 = backbone.layer1
        self.layer2 = backbone.layer2
        self.layer3 = backbone.layer3
        self.global_pool = nn.AdaptiveAvgPool2d((1, 1))
        self.project = nn.Identity() if embed_dim == 256 else nn.Linear(256, embed_dim)

    def forward(self, x):
        x = self.conv1(x)
        x = self.bn1(x)
        x = self.relu(x)
        x = self.maxpool(x)
        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = self.global_pool(x)
        x = x.flatten(1)
        x = self.project(x)
        return F.normalize(x, p=2, dim=1)


class MemoryEncoder(nn.Module):
    def __init__(self, input_dim=768, d_model=256, num_layers=2):
        super().__init__()
        self.proj = nn.Linear(input_dim, d_model)
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=8,
            dim_feedforward=1024,
            dropout=0.1,
            batch_first=True,
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)

    def forward(self, x):
        x = self.proj(x)
        return self.transformer(x)
