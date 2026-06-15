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


def Downsample(dim, dim_out=None):
    return nn.Conv2d(dim, default(dim_out, dim), 4, 2, 1)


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
        self.res_conv = nn.Conv2d(
            dim, dim_out, 1) if dim != dim_out else nn.Identity()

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
    """空间退化编码器（SDAF模块的编码器部分）"""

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
                self.downsamples.append(Downsample(dim_in, dim_out))
            else:
                self.downsamples.append(nn.Conv2d(dim_in, dim_out, 3, padding=1))

    def forward(self, x):
        H, W = x.shape[2:]
        x = self.init_conv(x)
        features = [x]

        for i, (block, downsample) in enumerate(zip(self.blocks, self.downsamples)):
            x = block(x)
            x = downsample(x)
            features.append(x)

        return features


class GatedAttentionFusion(nn.Module):
    """门控条件融合模块 GCF（论文 3.2.3 / 算法2）"""

    def __init__(self, in_channels):
        super().__init__()
        self.gate = nn.Sequential(
            nn.Conv2d(in_channels * 2, in_channels * 2, 3, padding=1, groups=in_channels * 2),
            nn.ReLU(inplace=True),
            nn.Conv2d(in_channels * 2, 2, 1),
            nn.Softmax(dim=1)
        )

    def forward(self, noise, condition):
        If = torch.cat((noise, condition), dim=1)
        gate = self.gate(If)
        gated_noise = gate[:, 0:1] * noise
        gated_condition = gate[:, 1:2] * condition
        return torch.cat((gated_noise, gated_condition), dim=1)