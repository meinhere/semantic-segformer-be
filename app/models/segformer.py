"""
SegFormer Model Architecture
Implementasi dari SegFormer untuk Semantic Segmentation
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class OverlapPatchEmbed(nn.Module):
    """Overlap Patch Embedding Layer"""
    def __init__(self, in_channels=3, embed_dim=32, patch_size=7, stride=4):
        super().__init__()
        self.proj = nn.Conv2d(
            in_channels, embed_dim,
            kernel_size=patch_size,
            stride=stride,
            padding=(patch_size // 2, patch_size // 2)
        )
        self.norm = nn.LayerNorm(embed_dim)

    def forward(self, x):
        B, C, H, W = x.shape
        x = self.proj(x)
        x = x.flatten(2).transpose(1, 2)
        x = self.norm(x)
        return x, H // self.proj.stride[0], W // self.proj.stride[1]


class EfficientSelfAttention(nn.Module):
    """Efficient Self-Attention with Sequence Reduction"""
    def __init__(self, dim, num_heads=1, sr_ratio=8):
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.scale = self.head_dim ** -0.5

        self.q = nn.Linear(dim, dim)
        self.kv = nn.Linear(dim, dim * 2)

        self.sr = nn.Conv2d(dim, dim, kernel_size=sr_ratio, stride=sr_ratio) if sr_ratio > 1 else None
        self.norm = nn.LayerNorm(dim) if sr_ratio > 1 else None

    def forward(self, x, H, W):
        B, N, C = x.shape

        q = self.q(x).reshape(B, N, self.num_heads, self.head_dim).permute(0, 2, 1, 3)

        if self.sr is not None:
            kv_input = x.permute(0, 2, 1).reshape(B, C, H, W)
            kv_input = self.sr(kv_input)
            kv_input = kv_input.reshape(B, C, -1).permute(0, 2, 1)
            kv_input = self.norm(kv_input)
        else:
            kv_input = x

        kv = self.kv(kv_input).reshape(B, -1, 2, self.num_heads, self.head_dim).permute(2, 0, 3, 1, 4)
        k, v = kv[0], kv[1]

        attn = (q @ k.transpose(-2, -1)) * self.scale
        attn = F.softmax(attn, dim=-1)
        x = (attn @ v).transpose(1, 2).reshape(B, N, C)
        return x


class MixFFN(nn.Module):
    """Mix Feed-Forward Network with Depthwise Convolution"""
    def __init__(self, dim, mlp_ratio=4):
        super().__init__()
        hidden_dim = int(dim * mlp_ratio)

        self.fc1 = nn.Linear(dim, hidden_dim)
        self.fc2 = nn.Linear(hidden_dim, dim)
        self.dwconv = nn.Conv2d(hidden_dim, hidden_dim, kernel_size=3, padding=1, groups=hidden_dim)

    def forward(self, x, H, W):
        x_out = self.fc1(x)
        x_out = x_out.transpose(1, 2).reshape(-1, x_out.shape[2], H, W)
        x_out = self.dwconv(x_out)
        x_out = x_out.flatten(2).transpose(1, 2)
        x_out = F.gelu(x_out)
        x_out = self.fc2(x_out)
        return x_out


class TransformerEncoderLayer(nn.Module):
    """Transformer Encoder Layer"""
    def __init__(self, dim, num_heads, mlp_ratio=4, sr_ratio=1, drop=0.0):
        super().__init__()
        self.norm1 = nn.LayerNorm(dim)
        self.attn = EfficientSelfAttention(dim, num_heads, sr_ratio)
        self.norm2 = nn.LayerNorm(dim)
        self.mixffn = MixFFN(dim, mlp_ratio)
        self.dropout = nn.Dropout(drop)

    def forward(self, x, H, W):
        x = x + self.dropout(self.attn(self.norm1(x), H, W))
        x = x + self.dropout(self.mixffn(self.norm2(x), H, W))
        return x


class MixVisionTransformer(nn.Module):
    """Mix Vision Transformer (Backbone)"""
    def __init__(self, variant='B0', in_channels=3, drop_rate=0.0):
        super().__init__()

        if variant == 'B0':
            embed_dims = [32, 64, 160, 256]
            num_heads = [1, 2, 5, 8]
            mlp_ratios = [4, 4, 4, 4]
            sr_ratios = [8, 4, 2, 1]
            depths = [2, 2, 2, 2]
        elif variant == 'B1':
            embed_dims = [64, 128, 320, 512]
            num_heads = [1, 2, 5, 8]
            mlp_ratios = [4, 4, 4, 4]
            sr_ratios = [8, 4, 2, 1]
            depths = [2, 2, 2, 2]
        elif variant == 'B2':
            embed_dims = [64, 128, 320, 512]
            num_heads = [1, 2, 5, 8]
            mlp_ratios = [4, 4, 4, 4]
            sr_ratios = [8, 4, 2, 1]
            depths = [3, 4, 6, 3]
        elif variant == 'B3':
            embed_dims = [64, 128, 320, 512]
            num_heads = [1, 2, 5, 8]
            mlp_ratios = [8, 8, 4, 4]
            sr_ratios = [8, 4, 2, 1]
            depths = [3, 4, 18, 3]
        elif variant == 'B4':
            embed_dims = [64, 128, 320, 512]
            num_heads = [1, 2, 5, 8]
            mlp_ratios = [4, 4, 4, 4]
            sr_ratios = [8, 4, 2, 1]
            depths = [3, 8, 27, 3]
        elif variant == 'B5':
            embed_dims = [64, 128, 320, 512]
            num_heads = [1, 2, 5, 8]
            mlp_ratios = [4, 4, 4, 4]
            sr_ratios = [8, 4, 2, 1]
            depths = [3, 6, 40, 3]
        else:
            raise ValueError(f"Unsupported variant: {variant}. Valid variants: B0, B1, B2, B3, B4, B5")

        self.embed_dims = embed_dims

        self.patch_embed1 = OverlapPatchEmbed(in_channels, embed_dims[0], 7, 4)
        self.patch_embed2 = OverlapPatchEmbed(embed_dims[0], embed_dims[1], 3, 2)
        self.patch_embed3 = OverlapPatchEmbed(embed_dims[1], embed_dims[2], 3, 2)
        self.patch_embed4 = OverlapPatchEmbed(embed_dims[2], embed_dims[3], 3, 2)

        self.block1 = nn.ModuleList([
            TransformerEncoderLayer(embed_dims[0], num_heads[0], mlp_ratios[0], sr_ratios[0], drop_rate)
            for _ in range(depths[0])
        ])
        self.norm1 = nn.LayerNorm(embed_dims[0])

        self.block2 = nn.ModuleList([
            TransformerEncoderLayer(embed_dims[1], num_heads[1], mlp_ratios[1], sr_ratios[1], drop_rate)
            for _ in range(depths[1])
        ])
        self.norm2 = nn.LayerNorm(embed_dims[1])

        self.block3 = nn.ModuleList([
            TransformerEncoderLayer(embed_dims[2], num_heads[2], mlp_ratios[2], sr_ratios[2], drop_rate)
            for _ in range(depths[2])
        ])
        self.norm3 = nn.LayerNorm(embed_dims[2])

        self.block4 = nn.ModuleList([
            TransformerEncoderLayer(embed_dims[3], num_heads[3], mlp_ratios[3], sr_ratios[3], drop_rate)
            for _ in range(depths[3])
        ])
        self.norm4 = nn.LayerNorm(embed_dims[3])

    def forward(self, x):
        features = []
        B = x.shape[0]

        # Stage 1
        x, H, W = self.patch_embed1(x)
        for blk in self.block1:
            x = blk(x, H, W)
        x = self.norm1(x).reshape(B, H, W, -1).permute(0, 3, 1, 2)
        features.append(x)

        # Stage 2
        x, H, W = self.patch_embed2(x)
        for blk in self.block2:
            x = blk(x, H, W)
        x = self.norm2(x).reshape(B, H, W, -1).permute(0, 3, 1, 2)
        features.append(x)

        # Stage 3
        x, H, W = self.patch_embed3(x)
        for blk in self.block3:
            x = blk(x, H, W)
        x = self.norm3(x).reshape(B, H, W, -1).permute(0, 3, 1, 2)
        features.append(x)

        # Stage 4
        x, H, W = self.patch_embed4(x)
        for blk in self.block4:
            x = blk(x, H, W)
        x = self.norm4(x).reshape(B, H, W, -1).permute(0, 3, 1, 2)
        features.append(x)

        return features


class SegFormerDecoder(nn.Module):
    """SegFormer Decoder Head"""
    def __init__(self, embed_dims=[32, 64, 160, 256], decoder_dim=256, num_classes=2, drop=0.1):
        super().__init__()

        self.linear_c1 = nn.Conv2d(embed_dims[0], decoder_dim, kernel_size=1)
        self.linear_c2 = nn.Conv2d(embed_dims[1], decoder_dim, kernel_size=1)
        self.linear_c3 = nn.Conv2d(embed_dims[2], decoder_dim, kernel_size=1)
        self.linear_c4 = nn.Conv2d(embed_dims[3], decoder_dim, kernel_size=1)

        self.linear_fuse = nn.Sequential(
            nn.Conv2d(decoder_dim * 4, decoder_dim, kernel_size=1),
            nn.BatchNorm2d(decoder_dim),
            nn.ReLU(inplace=True)
        )
        self.dropout = nn.Dropout2d(drop)
        self.linear_pred = nn.Conv2d(decoder_dim, num_classes, kernel_size=1)

    def forward(self, features):
        c1, c2, c3, c4 = features
        H, W = c1.shape[2], c1.shape[3]

        c2 = F.interpolate(c2, size=(H, W), mode='bilinear', align_corners=False)
        c3 = F.interpolate(c3, size=(H, W), mode='bilinear', align_corners=False)
        c4 = F.interpolate(c4, size=(H, W), mode='bilinear', align_corners=False)

        c1 = self.linear_c1(c1)
        c2 = self.linear_c2(c2)
        c3 = self.linear_c3(c3)
        c4 = self.linear_c4(c4)

        x = torch.cat([c1, c2, c3, c4], dim=1)
        x = self.linear_fuse(x)
        x = self.dropout(x)
        x = self.linear_pred(x)

        return x


class SegFormer(nn.Module):
    """Complete SegFormer Model"""
    def __init__(self, num_classes=2, variant='B0', drop_rate=0.0):
        super().__init__()
        self.encoder = MixVisionTransformer(variant=variant, drop_rate=drop_rate)
        self.decoder = SegFormerDecoder(self.encoder.embed_dims, num_classes=num_classes)

    def forward(self, x):
        input_shape = x.shape[2:]
        features = self.encoder(x)
        out = self.decoder(features)
        out = F.interpolate(out, size=input_shape, mode='bilinear', align_corners=False)
        return out
