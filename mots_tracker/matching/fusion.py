import torch.nn as nn


class HybridFusionModule(nn.Module):
    def __init__(self, dim=256, num_heads_light=4, num_heads_deep=8):
        super().__init__()
        self.light_attention = nn.MultiheadAttention(dim, num_heads_light, batch_first=True)
        self.light_norm = nn.LayerNorm(dim)

        self.deep_attention = nn.MultiheadAttention(dim, num_heads_deep, batch_first=True)
        self.deep_norm1 = nn.LayerNorm(dim)
        self.deep_ffn = nn.Sequential(
            nn.Linear(dim, dim * 4),
            nn.GELU(),
            nn.Dropout(0.1),
            nn.Linear(dim * 4, dim),
        )
        self.deep_norm2 = nn.LayerNorm(dim)

    def forward(self, query, key_value, quality_weights=None, use_deep=False):
        needs_squeeze = False
        if query.dim() == 2:
            query = query.unsqueeze(0)
            needs_squeeze = True

        if key_value.dim() == 2:
            key_value = key_value.unsqueeze(0)

        if quality_weights is not None:
            if quality_weights.dim() == 0:
                quality_weights = quality_weights.view(1)
            quality_weights = quality_weights.unsqueeze(0).unsqueeze(-1)
            key_value = key_value * quality_weights

        if use_deep:
            attn_out, attn_weights = self.deep_attention(query, key_value, key_value)
            query = self.deep_norm1(query + attn_out)
            ffn_out = self.deep_ffn(query)
            result = self.deep_norm2(query + ffn_out)
            if needs_squeeze:
                return result.squeeze(0), attn_weights.squeeze(0)
            return result, attn_weights

        attn_out, _ = self.light_attention(query, key_value, key_value)
        result = self.light_norm(query + attn_out)
        if needs_squeeze:
            return result.squeeze(0)
        return result
