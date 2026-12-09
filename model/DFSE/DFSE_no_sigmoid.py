
import torch
from torch import nn
import torch.nn.functional as F

try:
    from .DFEM import DFEM
    from .FGSEF import FGSEF
except ImportError:
    from DFEM import DFEM
    from FGSEF import FGSEF


def weights_init(module: nn.Module) -> None:
    """Initialization used by the supplied backbone."""
    if isinstance(module, nn.Conv2d):
        nn.init.kaiming_normal_(module.weight, mode="fan_out", nonlinearity="relu")
        if module.bias is not None:
            nn.init.constant_(module.bias, 0)
    elif isinstance(module, nn.BatchNorm2d):
        if module.weight is not None:
            nn.init.constant_(module.weight, 1)
        if module.bias is not None:
            nn.init.constant_(module.bias, 0)
    elif isinstance(module, nn.Linear):
        nn.init.normal_(module.weight, std=0.001)
        if module.bias is not None:
            nn.init.constant_(module.bias, 0)



class DynamicFilter(nn.Module):
    """Dynamic square-neighborhood filter retained from the input backbone."""

    def __init__(self, channels, kernel_size=3, dilation=1, group=8):
        super().__init__()
        if channels % group != 0:
            raise ValueError("channels must be divisible by group")
        self.channels = channels
        self.kernel_size = kernel_size
        self.group = group
        self.dilation = dilation
        self.conv = nn.Conv2d(channels, group * kernel_size ** 2, kernel_size=1, bias=False)
        self.bn = nn.BatchNorm2d(group * kernel_size ** 2)
        self.act = nn.Tanh()
        self.lamb_l = nn.Parameter(torch.zeros(channels))
        self.lamb_h = nn.Parameter(torch.zeros(channels))
        self.inside_all = nn.Parameter(torch.zeros(channels, 1, 1))
        self.pad = nn.ReflectionPad2d(dilation * (kernel_size - 1) // 2)
        self.pool = nn.AdaptiveAvgPool2d(1)
        nn.init.kaiming_normal_(self.conv.weight, mode="fan_out", nonlinearity="relu")

    def forward(self, x):
        identity = x
        batch, channels, height, width = x.shape
        filters = self.act(self.bn(self.conv(self.pool(x))))
        patches = F.unfold(
            self.pad(x), kernel_size=self.kernel_size, dilation=self.dilation
        ).reshape(batch, self.group, channels // self.group, self.kernel_size ** 2, height * width)
        filters = filters.reshape(batch, self.group, self.kernel_size ** 2, 1).unsqueeze(2)
        low_part = (patches * filters).sum(dim=3).reshape(batch, channels, height, width)
        out_low = low_part * (self.inside_all + 1.0) - self.inside_all * self.pool(identity)
        out_low = out_low * self.lamb_l[None, :, None, None]
        out_high = identity * (self.lamb_h[None, :, None, None] + 1.0)
        return out_low + out_high


class SpatialStripAttention(nn.Module):
    """Horizontal or vertical strip attention retained from the input backbone."""

    def __init__(self, channels, kernel=3, dilation=1, group=2, horizontal=True):
        super().__init__()
        if channels % group != 0:
            raise ValueError("channels must be divisible by group")
        self.k = kernel
        self.kernel = (1, kernel) if horizontal else (kernel, 1)
        self.dilation = dilation
        self.group = group
        pad = dilation * (kernel - 1) // 2
        pad_tuple = (pad, pad, 0, 0) if horizontal else (0, 0, pad, pad)
        self.pad = nn.ReflectionPad2d(pad_tuple)
        self.conv = nn.Conv2d(channels, group * kernel, kernel_size=1, bias=False)
        self.filter_act = nn.Tanh()
        self.inside_all = nn.Parameter(torch.zeros(channels, 1, 1))
        self.lamb_l = nn.Parameter(torch.zeros(channels))
        self.lamb_h = nn.Parameter(torch.zeros(channels))
        self.horizontal = horizontal
        self.pool = nn.AdaptiveAvgPool2d(1)

    def forward(self, x):
        identity = x
        batch, channels, height, width = x.shape
        filters = self.conv(self.pool(x))
        patches = F.unfold(
            self.pad(x), kernel_size=self.kernel, dilation=self.dilation
        ).reshape(batch, self.group, channels // self.group, self.k, height * width)
        filters = self.filter_act(filters.reshape(batch, self.group, self.k, 1).unsqueeze(2))
        local = (patches * filters).sum(dim=3).reshape(batch, channels, height, width)
        if self.horizontal:
            strip_mean = identity.mean(dim=3, keepdim=True)
        else:
            strip_mean = identity.mean(dim=2, keepdim=True)
        out_low = local * (self.inside_all + 1.0) - self.inside_all * strip_mean
        out_low = out_low * self.lamb_l[None, :, None, None]
        out_high = identity * (self.lamb_h[None, :, None, None] + 1.0)
        return out_low + out_high


class CubicAttention(nn.Module):
    def __init__(self, channels, group=8, dilation=1, kernel=3):
        super().__init__()
        self.h_attention = SpatialStripAttention(
            channels, kernel=kernel, dilation=dilation, group=group, horizontal=True
        )
        self.w_attention = SpatialStripAttention(
            channels, kernel=kernel, dilation=dilation, group=group, horizontal=False
        )
        self.gamma = nn.Parameter(torch.zeros(channels, 1, 1))
        self.beta = nn.Parameter(torch.ones(channels, 1, 1))

    def forward(self, x):
        out = self.h_attention(x)
        out = self.w_attention(out)
        return self.gamma * out + x * self.beta


class MS(nn.Module):
    """Multi-scale attention block retained from the supplied backbone."""

    def __init__(self, channels, kernel_size=3, dilation=1, group=8):
        super().__init__()
        self.square_att = DynamicFilter(
            channels, kernel_size=kernel_size, dilation=dilation, group=group
        )
        self.strip_att = CubicAttention(
            channels, group=group, dilation=dilation, kernel=kernel_size
        )

    def forward(self, x):
        return self.strip_att(x) + self.square_att(x)


class ResidualBlock(nn.Module):
    def __init__(self, in_channels, out_channels):
        super().__init__()
        if in_channels != out_channels:
            raise ValueError("ResidualBlock requires in_channels == out_channels")
        self.block = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1, stride=1),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=False),
            nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1, stride=1),
            nn.BatchNorm2d(out_channels),
        )
        self.relu = nn.ReLU(inplace=False)
        self.block.apply(weights_init)

    def forward(self, x):
        return self.relu(self.block(x) + x)


class DownsampleResidualBlock(nn.Module):
    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.main = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1, stride=1),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=False),
            nn.MaxPool2d(kernel_size=2, stride=2),
            nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1, stride=1),
            nn.BatchNorm2d(out_channels),
        )
        self.skip = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1, stride=2),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=False),
        )
        self.relu = nn.ReLU(inplace=False)
        self.main.apply(weights_init)
        self.skip.apply(weights_init)

    def forward(self, x):
        return self.relu(self.main(x) + self.skip(x))


class Backbone(nn.Module):
    """Five-stage feature extractor retained from the provided source code.

    For a 256x256 input, it returns feature maps with shapes:
      [B,16,256,256], [B,32,128,128], [B,64,64,64],
      [B,64,32,32], [B,64,16,16].
    """

    def __init__(self):
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv2d(3, 16, kernel_size=3, padding=1, stride=1),
            nn.BatchNorm2d(16),
            nn.ReLU(inplace=False),
            nn.Conv2d(16, 16, kernel_size=3, padding=1, stride=1),
            nn.BatchNorm2d(16),
            nn.ReLU(inplace=False),
        )

        self.res1 = ResidualBlock(16, 16)
        self.ms1 = MS(16)
        self.side1 = nn.Sequential(
            SDRM(16, 16), SDRM(16, 16), SDRM(16, 16), SDRM(16, 16),
            nn.Conv2d(16, 16, kernel_size=1), nn.ReLU(inplace=False),
        )

        self.res2 = DownsampleResidualBlock(16, 32)
        self.ms2 = MS(32)
        self.side2 = nn.Sequential(
            SDRM(32, 32), SDRM(32, 32), SDRM(32, 32),
            nn.Conv2d(32, 16, kernel_size=1), nn.ReLU(inplace=False),
        )

        self.res3 = DownsampleResidualBlock(32, 64)
        self.ms3 = MS(64)
        self.side3 = nn.Sequential(
            SDRM(64, 64), SDRM(64, 64),
            nn.Conv2d(64, 16, kernel_size=1), nn.ReLU(inplace=False),
        )

        self.res4 = DownsampleResidualBlock(64, 64)
        self.ms4 = MS(64)
        self.side4 = nn.Sequential(
            SDRM(64, 64),
            nn.Conv2d(64, 16, kernel_size=1), nn.ReLU(inplace=False),
        )

        self.res5 = DownsampleResidualBlock(64, 64)
        self.ms5 = MS(64)
        self.deep_merge = nn.Sequential(
            nn.Conv2d(128, 128, kernel_size=1),
            nn.ReLU(inplace=False),
            nn.Conv2d(128, 64, kernel_size=1),
            nn.ReLU(inplace=False),
        )

        self.stem.apply(weights_init)
        self.side1.apply(weights_init)
        self.side2.apply(weights_init)
        self.side3.apply(weights_init)
        self.side4.apply(weights_init)
        self.deep_merge.apply(weights_init)

    def forward(self, x):
        if x.shape[-2] % 32 != 0 or x.shape[-1] % 32 != 0:
            raise ValueError("Input height and width must both be divisible by 32")

        features = []
        x = self.stem(x)

        x = self.ms1(self.res1(x))
        side1 = self.side1(x)
        features.append(x)

        x = self.ms2(self.res2(x))
        side2 = self.side2(x)
        features.append(x)

        x = self.ms3(self.res3(x))
        side3 = self.side3(x)
        features.append(x)

        x = self.ms4(self.res4(x))
        side4 = self.side4(x)
        features.append(x)

        x = self.ms5(self.res5(x))
        x = torch.cat((x, side4, side3, side2, side1), dim=1)
        x = self.deep_merge(x)
        features.append(x)
        return features


class DFSENet_no_sigmoid(nn.Module):
    """Full DFSE-Net architecture.

    Args:
        num_experts: Number of FG-SEF experts (paper: 4).
        top_k: Number of experts selected per sample (paper: 2).

    Input:
        RGB image tensor [B,3,H,W], with H and W divisible by 32.
    Output:
        Raw segmentation logits [B,1,H,W]. No sigmoid is applied.
    """

    def __init__(self, num_experts: int = 4, top_k: int = 2):
        super().__init__()
        self.backbone = Backbone()

        # DFEM is applied to the five encoder-stage feature maps.
        self.dfems = nn.ModuleList([
            DFEM(16), DFEM(32), DFEM(64), DFEM(64), DFEM(64)
        ])

        # Top-down FG-SEF fusion: stage 5 -> 4 -> 3 -> 2 -> 1.
        self.fusions = nn.ModuleList([
            FGSEF(64, 64, num_experts=num_experts, top_k=top_k),
            FGSEF(64, 64, num_experts=num_experts, top_k=top_k),
            FGSEF(64, 32, num_experts=num_experts, top_k=top_k),
            FGSEF(32, 16, num_experts=num_experts, top_k=top_k),
        ])

        self.segmentation_head = nn.Sequential(
            nn.Conv2d(16, 16, kernel_size=1),
            nn.ReLU(inplace=False),
            nn.Conv2d(16, 1, kernel_size=1),
        )
        self.segmentation_head.apply(weights_init)

    def forward(self, x):
        features = self.backbone(x)
        features = [dfem(feature) for dfem, feature in zip(self.dfems, features)]

        fused = features[-1]
        for fusion, low_level in zip(self.fusions, reversed(features[:-1])):
            fused = fusion(fused, low_level)

        return self.segmentation_head(fused)



