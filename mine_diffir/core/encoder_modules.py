import torch
import torch.nn.functional as F
from torch import nn
from functools import partial


def exists(x):
    return x is not None


def default(val, d):
    if exists(val):
        return val
    return d() if callable(d) else d


class SimpleConvEncoder(nn.Module):
    def __init__(self, dim, dim_mults=(1, 2, 4), channels=3):
        super().__init__()
        self.init_conv = nn.Conv2d(channels, dim, 3, padding=1)
        self.dims = [dim, *map(lambda m: dim * m, dim_mults)]
        
        self.layers = nn.ModuleList([])
        for i in range(len(self.dims) - 1):
            self.layers.append(nn.Sequential(
                nn.Conv2d(self.dims[i], self.dims[i+1], 3, stride=2, padding=1),
                nn.ReLU(inplace=True)
            ))

    def forward(self, x):
        x = self.init_conv(x)
        features = [x]
        for layer in self.layers:
            x = layer(x)
            features.append(x)
        return features


class ResidualEncoder(nn.Module):
    def __init__(self, dim, dim_mults=(1, 2, 4), channels=3):
        super().__init__()
        self.init_conv = nn.Conv2d(channels, dim, 3, padding=1)
        self.dims = [dim, *map(lambda m: dim * m, dim_mults)]
        
        self.layers = nn.ModuleList([])
        for i in range(len(self.dims) - 1):
            self.layers.append(nn.Sequential(
                nn.Conv2d(self.dims[i], self.dims[i+1], 3, stride=2, padding=1),
                nn.BatchNorm2d(self.dims[i+1]),
                nn.ReLU(inplace=True),
                nn.Conv2d(self.dims[i+1], self.dims[i+1], 3, padding=1),
                nn.BatchNorm2d(self.dims[i+1])
            ))
            self.skip_convs = nn.ModuleList([
                nn.Conv2d(self.dims[i], self.dims[i+1], 1, stride=2)
                for i in range(len(self.dims) - 1)
            ])

    def forward(self, x):
        x = self.init_conv(x)
        features = [x]
        for i, (layer, skip_conv) in enumerate(zip(self.layers, self.skip_convs)):
            residual = skip_conv(x)
            x = layer(x)
            x = x + residual
            x = F.relu(x)
            features.append(x)
        return features


class DepthwiseSeparableEncoder(nn.Module):
    def __init__(self, dim, dim_mults=(1, 2, 4), channels=3):
        super().__init__()
        self.init_conv = nn.Conv2d(channels, dim, 3, padding=1)
        self.dims = [dim, *map(lambda m: dim * m, dim_mults)]
        
        self.layers = nn.ModuleList([])
        for i in range(len(self.dims) - 1):
            self.layers.append(nn.Sequential(
                nn.Conv2d(self.dims[i], self.dims[i], 3, stride=2, padding=1, groups=self.dims[i]),
                nn.Conv2d(self.dims[i], self.dims[i+1], 1),
                nn.BatchNorm2d(self.dims[i+1]),
                nn.ReLU(inplace=True)
            ))

    def forward(self, x):
        x = self.init_conv(x)
        features = [x]
        for layer in self.layers:
            x = layer(x)
            features.append(x)
        return features


class UNetLikeEncoder(nn.Module):
    def __init__(self, dim, dim_mults=(1, 2, 4), channels=3, groups=8):
        super().__init__()
        self.init_conv = nn.Conv2d(channels, dim, 3, padding=1)
        self.dims = [dim, *map(lambda m: dim * m, dim_mults)]
        
        self.blocks = nn.ModuleList([])
        self.downsamples = nn.ModuleList([])
        
        for i in range(len(self.dims) - 1):
            self.blocks.append(nn.Sequential(
                nn.Conv2d(self.dims[i], self.dims[i], 3, padding=1, groups=groups),
                nn.GroupNorm(groups, self.dims[i]),
                nn.SiLU(),
                nn.Conv2d(self.dims[i], self.dims[i], 3, padding=1, groups=groups),
                nn.GroupNorm(groups, self.dims[i]),
                nn.SiLU()
            ))
            self.downsamples.append(nn.Conv2d(self.dims[i], self.dims[i+1], 4, 2, 1))

    def forward(self, x):
        x = self.init_conv(x)
        features = [x]
        for block, downsample in zip(self.blocks, self.downsamples):
            residual = x
            x = block(x)
            x = x + residual
            x = downsample(x)
            features.append(x)
        return features


class PyramidPoolingEncoder(nn.Module):
    def __init__(self, dim, dim_mults=(1, 2, 4), channels=3):
        super().__init__()
        self.init_conv = nn.Conv2d(channels, dim, 3, padding=1)
        self.dims = [dim, *map(lambda m: dim * m, dim_mults)]
        
        self.pool_sizes = [1, 2, 3, 6]
        
        self.layers = nn.ModuleList([])
        for i in range(len(self.dims) - 1):
            self.layers.append(nn.Sequential(
                nn.Conv2d(self.dims[i], self.dims[i+1], 3, stride=2, padding=1),
                nn.ReLU(inplace=True)
            ))
        
        self.pyramid_modules = nn.ModuleList([])
        for dim_out in self.dims:
            pool_convs = nn.ModuleList([])
            for size in self.pool_sizes:
                pool_convs.append(nn.Sequential(
                    nn.AdaptiveAvgPool2d(size),
                    nn.Conv2d(dim_out, dim_out // len(self.pool_sizes), 1),
                    nn.ReLU(inplace=True)
                ))
            self.pyramid_modules.append(pool_convs)

    def forward(self, x):
        x = self.init_conv(x)
        features = []
        
        for i, pool_convs in enumerate(self.pyramid_modules[:1]):
            pooled = []
            for pool_conv in pool_convs:
                p = pool_conv(x)
                p = F.interpolate(p, size=x.shape[2:], mode='bilinear', align_corners=True)
                pooled.append(p)
            x = torch.cat(pooled + [x], dim=1)
            features.append(x)
        
        for i, (layer, pool_convs) in enumerate(zip(self.layers, self.pyramid_modules[1:])):
            x = layer(x)
            pooled = []
            for pool_conv in pool_convs:
                p = pool_conv(x)
                p = F.interpolate(p, size=x.shape[2:], mode='bilinear', align_corners=True)
                pooled.append(p)
            x = torch.cat(pooled + [x], dim=1)
            features.append(x)
        
        return features