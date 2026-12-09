

import torch
from torch import nn
import torch.nn.functional as F


class DFEM(nn.Module):


    def __init__(self, channels: int, kernel_size: int = 3, bias: bool = False):
        super().__init__()
        if kernel_size <= 0 or kernel_size % 2 == 0:
            raise ValueError("kernel_size must be a positive odd integer")

        self.channels = channels
        self.kernel_size = kernel_size
        self.local_conv = nn.Conv2d(
            channels, channels, kernel_size=3, stride=1, padding=1, bias=bias
        )
        self.gate_conv = nn.Conv2d(channels, channels, kernel_size=1, bias=True)
        self.gate_bn = nn.BatchNorm2d(channels)
        self.gate_act = nn.Tanh()
        self.reflect_pad = nn.ReflectionPad2d(kernel_size // 2)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.ndim != 4:
            raise ValueError(f"DFEM expects a 4D tensor [B,C,H,W], got shape {tuple(x.shape)}")
        batch, channels, height, width = x.shape
        if channels != self.channels:
            raise ValueError(f"DFEM was built for {self.channels} channels, got {channels}")

        # Content-aware channel-wise modulation factor.
        local = self.local_conv(x)
        gate = F.adaptive_avg_pool2d(local, output_size=1)
        gate = self.gate_act(self.gate_bn(self.gate_conv(gate)))  # [B,C,1,1]

        # Extract k x k neighborhoods with reflection padding, then compute
        # the difference between every neighbor and the center feature.
        k = self.kernel_size
        neighborhoods = F.unfold(
            self.reflect_pad(x), kernel_size=k, stride=1
        )  # [B, C*k*k, H*W]
        neighborhoods = neighborhoods.reshape(batch, channels, k * k, height * width)
        center = x.reshape(batch, channels, 1, height * width)
        discrepancy = neighborhoods - center

        # Broadcast the channel-wise gate over all neighborhood positions,
        # and aggregate along the neighborhood dimension.
        enhanced_discrepancy = (
            discrepancy * gate.reshape(batch, channels, 1, 1)
        ).sum(dim=2)
        enhanced_discrepancy = enhanced_discrepancy.reshape(batch, channels, height, width)

        # Residual fusion with the original feature.
        return x + enhanced_discrepancy
