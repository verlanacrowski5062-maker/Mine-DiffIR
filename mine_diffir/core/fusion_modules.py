import torch
import torch.nn.functional as F
from torch import nn
import math


class GatedAttentionFusionV1(nn.Module):
    def __init__(self, in_channels):
        super().__init__()
        self.gate = nn.Sequential(
            nn.Conv2d(in_channels * 2, in_channels, 1),
            nn.ReLU(inplace=True),
            nn.Conv2d(in_channels, 2, 1),
            nn.Softmax(dim=1)
        )

    def forward(self, noise, condition):
        fused = torch.cat((noise, condition), dim=1)
        gate = self.gate(fused)
        gated_noise = gate[:, 0:1] * noise
        gated_condition = gate[:, 1:2] * condition
        return torch.cat((gated_noise, gated_condition), dim=1)


class GatedAttentionFusionV2(nn.Module):
    def __init__(self, in_channels):
        super().__init__()
        self.gate = nn.Sequential(
            nn.Conv2d(in_channels * 2, in_channels * 2, 3, padding=1, groups=in_channels * 2),
            nn.ReLU(inplace=True),
            nn.Conv2d(in_channels * 2, 2, 1),
            nn.Softmax(dim=1)
        )

    def forward(self, noise, condition):
        fused = torch.cat((noise, condition), dim=1)
        gate = self.gate(fused)
        gated_noise = gate[:, 0:1] * noise
        gated_condition = gate[:, 1:2] * condition
        return torch.cat((gated_noise, gated_condition), dim=1)


class GatedAttentionFusionV3(nn.Module):
    def __init__(self, in_channels, reduction=8):
        super().__init__()
        num_groups = math.gcd(in_channels, 8)
        num_groups = max(1, num_groups)
        effective_reduction = math.gcd(in_channels, reduction)
        effective_reduction = max(1, effective_reduction)
        
        self.gate = nn.Sequential(
            nn.Conv2d(in_channels * 2, in_channels, 3, padding=1),
            nn.GroupNorm(num_groups, in_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(in_channels, 2, 1),
            nn.Softmax(dim=1)
        )
        
        self.channel_attention = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(in_channels * 2, in_channels // effective_reduction, 1),
            nn.ReLU(inplace=True),
            nn.Conv2d(in_channels // effective_reduction, in_channels * 2, 1),
            nn.Sigmoid()
        )
        
        self.spatial_attention = nn.Sequential(
            nn.Conv2d(in_channels * 2, 1, 7, padding=3),
            nn.Sigmoid()
        )

    def forward(self, noise, condition):
        fused = torch.cat((noise, condition), dim=1)
        ca = self.channel_attention(fused)
        fused = fused * ca
        sa = self.spatial_attention(fused)
        fused = fused * sa
        gate = self.gate(fused)
        gated_noise = gate[:, 0:1] * noise
        gated_condition = gate[:, 1:2] * condition
        return torch.cat((gated_noise, gated_condition), dim=1)


class SimpleConcatenation(nn.Module):
    def __init__(self, in_channels):
        super().__init__()

    def forward(self, noise, condition):
        return torch.cat((noise, condition), dim=1)


class AdditiveFusion(nn.Module):
    def __init__(self, in_channels):
        super().__init__()
        self.adjust_conv = nn.Conv2d(in_channels, in_channels, 1)

    def forward(self, noise, condition):
        adjusted_condition = self.adjust_conv(condition)
        return noise + adjusted_condition


class AttentionPoolingFusion(nn.Module):
    def __init__(self, in_channels):
        super().__init__()
        self.query_conv = nn.Conv2d(in_channels, in_channels // 8, 1)
        self.key_conv = nn.Conv2d(in_channels, in_channels // 8, 1)
        self.value_conv = nn.Conv2d(in_channels, in_channels, 1)
        self.gamma = nn.Parameter(torch.zeros(1))

    def forward(self, noise, condition):
        batch_size, C, H, W = noise.size()
        
        query = self.query_conv(noise).view(batch_size, -1, H * W).permute(0, 2, 1)
        key = self.key_conv(condition).view(batch_size, -1, H * W)
        energy = torch.bmm(query, key)
        attention = F.softmax(energy, dim=-1)
        
        value = self.value_conv(condition).view(batch_size, -1, H * W)
        out = torch.bmm(value, attention.permute(0, 2, 1))
        out = out.view(batch_size, C, H, W)
        
        return self.gamma * out + noise