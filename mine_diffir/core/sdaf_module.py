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


class WeightStandardizedConv2d(nn.Conv2d):
    def forward(self, x):
        eps = 1e-5 if x.dtype == torch.float32 else 1e-3
        weight = self.weight
        mean = weight.mean(dim=[1, 2, 3], keepdim=True)
        var = weight.var(dim=[1, 2, 3], keepdim=True)
        weight = (weight - mean) / (var + eps).sqrt()
        return F.conv2d(x, weight, self.bias, self.stride, self.padding, self.dilation, self.groups)


class Block(nn.Module):
    def __init__(self, dim, dim_out, groups=8):
        super().__init__()
        self.proj = WeightStandardizedConv2d(dim, dim_out, 3, padding=1)
        self.norm = nn.GroupNorm(groups, dim_out)
        self.act = nn.SiLU()

    def forward(self, x, scale_shift=None):
        x = self.proj(x)
        x = self.norm(x)

        if exists(scale_shift):
            scale, shift = scale_shift
            x = x * (scale + 1) + shift

        x = self.act(x)
        return x


class ResnetBlock(nn.Module):
    def __init__(self, dim, dim_out, *, time_emb_dim=None, groups=8):
        super().__init__()
        self.mlp = nn.Sequential(
            nn.SiLU(),
            nn.Linear(time_emb_dim, dim_out * 2)
        ) if exists(time_emb_dim) else None

        self.block1 = Block(dim, dim_out, groups=groups)
        self.block2 = Block(dim_out, dim_out, groups=groups)
        self.res_conv = nn.Conv2d(dim, dim_out, 1) if dim != dim_out else nn.Identity()

    def forward(self, x, time_emb=None):
        scale_shift = None
        if exists(self.mlp) and exists(time_emb):
            time_emb = self.mlp(time_emb)
            time_emb = time_emb.view(time_emb.shape[0], time_emb.shape[1], 1, 1)
            scale_shift = time_emb.chunk(2, dim=1)

        h = self.block1(x, scale_shift=scale_shift)
        h = self.block2(h)
        return h + self.res_conv(x)


class SpatialDegradationEncoder(nn.Module):
    def __init__(
        self,
        dim,
        init_dim=None,
        dim_mults=(1, 2, 4),
        channels=3,
        resnet_block_groups=8
    ):
        super().__init__()
        self.channels = channels
        init_dim = default(init_dim, dim)
        self.init_conv = nn.Conv2d(channels, init_dim, 3, padding=1)

        self.dims = [init_dim, *map(lambda m: dim * m, dim_mults)]
        in_out = list(zip(self.dims[:-1], self.dims[1:]))

        block_klass = partial(ResnetBlock, groups=resnet_block_groups)

        self.blocks = nn.ModuleList([])
        self.downsamples = nn.ModuleList([])

        for ind, (dim_in, dim_out) in enumerate(in_out):
            self.blocks.append(block_klass(dim_in, dim_in))
            if ind < len(in_out) - 1:
                self.downsamples.append(nn.Conv2d(dim_in, dim_out, 4, 2, 1))
            else:
                self.downsamples.append(nn.Conv2d(dim_in, dim_out, 3, padding=1))

    def forward(self, x):
        x = self.init_conv(x)
        features = [x]

        for block, downsample in zip(self.blocks, self.downsamples):
            x = block(x)
            x = downsample(x)
            features.append(x)

        return features


class DegradationInjector(nn.Module):
    def __init__(self, degradation_dims, unet_dims):
        super().__init__()
        self.adjust_convs = nn.ModuleList([
            nn.Conv2d(deg_dim, unet_dim, 1)
            for deg_dim, unet_dim in zip(degradation_dims, unet_dims)
        ])
        
    def forward(self, degradation_features, unet_features):
        injected = []
        for deg_feat, adjust_conv in zip(degradation_features, self.adjust_convs):
            adjusted = adjust_conv(deg_feat)
            injected.append(adjusted)
        return injected