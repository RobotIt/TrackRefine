"""Neural network modules used by the tracker."""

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
        x = F.normalize(x, p=2, dim=1)
        return x

class MemoryEncoder(nn.Module):
    def __init__(self, input_dim=768, d_model=256, num_layers=2):
        super().__init__()
        self.proj = nn.Linear(input_dim, d_model)
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=8, dim_feedforward=1024, dropout=0.1, batch_first=True
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)
        
    def forward(self, x):
        x = self.proj(x)
        x = self.transformer(x)
        return x

class HybridFusionModule(nn.Module):
    def __init__(self, dim=256, num_heads_light=4, num_heads_deep=8):
        super().__init__()
        self.light_attention = nn.MultiheadAttention(dim, num_heads_light, batch_first=True)
        self.light_norm = nn.LayerNorm(dim)
        self.deep_attention = nn.MultiheadAttention(dim, num_heads_deep, batch_first=True)
        self.deep_norm1 = nn.LayerNorm(dim)
        self.deep_ffn = nn.Sequential(
            nn.Linear(dim, dim * 4), nn.GELU(), nn.Dropout(0.1), nn.Linear(dim * 4, dim)
        )
        self.deep_norm2 = nn.LayerNorm(dim)
        
    def forward(self, query, key_value, quality_weights=None, use_deep=False):
        needs_squeeze = False
        if query.dim() == 2:
            query = query.unsqueeze(0); needs_squeeze = True
        if key_value.dim() == 2: key_value = key_value.unsqueeze(0)
        
        if quality_weights is not None:
            quality_weights = quality_weights.unsqueeze(0).unsqueeze(-1)
            key_value = key_value * quality_weights
            
        if use_deep:
            attn_out, attn_weights = self.deep_attention(query, key_value, key_value)
            query = self.deep_norm1(query + attn_out)
            ffn_out = self.deep_ffn(query)
            query = self.deep_norm2(query + ffn_out)
            result = query
            if needs_squeeze: return result.squeeze(0), attn_weights.squeeze(0)
            return result, attn_weights
        else:
            attn_out, _ = self.light_attention(query, key_value, key_value)
            result = self.light_norm(query + attn_out)
            if needs_squeeze: return result.squeeze(0)
            return result
