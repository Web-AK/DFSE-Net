
import torch
from torch import nn
import torch.nn.functional as F


class LightweightExpert(nn.Module):
    """Depthwise-separable expert used by FG-SEF."""

    def __init__(self, channels: int, hidden_channels: int = None):
        super().__init__()
        hidden_channels = hidden_channels or channels * 2
        self.depthwise = nn.Conv2d(
            channels, channels, kernel_size=3, stride=1, padding=1,
            groups=channels, bias=False
        )
        self.pointwise = nn.Conv2d(channels, hidden_channels, kernel_size=1, bias=False)
        self.bn = nn.BatchNorm2d(hidden_channels)
        self.act = nn.ReLU(inplace=True)
        self.output_proj = nn.Conv2d(hidden_channels, channels, kernel_size=1, bias=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.depthwise(x)
        x = self.pointwise(x)
        x = self.bn(x)
        x = self.act(x)
        return self.output_proj(x)


class FGSEF(nn.Module):


    def __init__(
        self,
        in_channels_high: int,
        in_channels_low: int,
        num_experts: int = 4,
        top_k: int = 2,
        hidden_ratio: int = 2,
    ):
        super().__init__()
        if num_experts < 1:
            raise ValueError("num_experts must be at least 1")
        if not 1 <= top_k <= num_experts:
            raise ValueError("top_k must be in [1, num_experts]")

        self.in_channels_low = in_channels_low
        self.num_experts = num_experts
        self.top_k = top_k

        # Channel alignment for the high-level feature.
        self.high_proj = nn.Conv2d(in_channels_high, in_channels_low, kernel_size=1, bias=True)

        # The concatenated real/imaginary frequency representation has 2C
        # channels. AvgPool and MaxPool branches are concatenated (4C total).
        # Shape-preserving adaptive pooling retains the full rFFT grid, as in
        # the supplied implementation, so IFFT can reconstruct H x W features.
        freq_channels = 2 * in_channels_low
        self.freq_modulator = nn.Sequential(
            nn.Conv2d(2 * freq_channels, freq_channels, kernel_size=1, bias=True),
            nn.ReLU(inplace=True),
            nn.Conv2d(freq_channels, freq_channels, kernel_size=1, bias=True),
        )
        self.freq_enhance = nn.Sequential(
            nn.Conv2d(freq_channels, freq_channels, kernel_size=1, bias=True),
            nn.ReLU(inplace=True),
        )

        self.router = nn.Linear(in_channels_low, num_experts)
        hidden_channels = in_channels_low * hidden_ratio
        self.experts = nn.ModuleList(
            [LightweightExpert(in_channels_low, hidden_channels) for _ in range(num_experts)]
        )

    def _frequency_calibration(self, x_high_aligned: torch.Tensor) -> torch.Tensor:
        """Return channel-wise frequency weights [B,C,1,1]."""
        batch, channels, height, width = x_high_aligned.shape
        spectrum = torch.fft.rfft2(x_high_aligned.float(), norm="ortho")
        frequency_repr = torch.cat((spectrum.real, spectrum.imag), dim=1)
        freq_h, freq_w = frequency_repr.shape[-2:]

        avg_response = F.adaptive_avg_pool2d(frequency_repr, (freq_h, freq_w))
        max_response = F.adaptive_max_pool2d(frequency_repr, (freq_h, freq_w))
        pooled = torch.cat((avg_response, max_response), dim=1)

        modulated = self.freq_enhance(self.freq_modulator(pooled))
        real, imag = torch.chunk(modulated, chunks=2, dim=1)
        reconstructed = torch.fft.irfft2(
            torch.complex(real.float(), imag.float()),
            s=(height, width),
            norm="ortho",
        )
        frequency_weight = F.softmax(F.adaptive_avg_pool2d(reconstructed, 1), dim=1)
        return frequency_weight.to(dtype=x_high_aligned.dtype)

    def _sparse_expert_fusion(self, x: torch.Tensor) -> torch.Tensor:
        """Run only the experts selected by the per-sample Top-K router."""
        batch, channels, height, width = x.shape
        pooled = F.adaptive_avg_pool2d(x, output_size=1).flatten(1)
        logits = self.router(pooled)

        top_values, top_indices = torch.topk(logits, k=self.top_k, dim=1)
        top_weights = F.softmax(top_values, dim=1)
        gates = torch.zeros_like(logits).scatter(1, top_indices, top_weights)

        output = x.new_zeros((batch, channels, height, width))
        for expert_index, expert in enumerate(self.experts):
            sample_indices = torch.nonzero(
                gates[:, expert_index] > 0, as_tuple=False
            ).flatten()
            if sample_indices.numel() == 0:
                continue

            expert_input = x.index_select(0, sample_indices)
            expert_output = expert(expert_input)
            expert_weight = gates.index_select(0, sample_indices)[:, expert_index]
            expert_weight = expert_weight.reshape(-1, 1, 1, 1)
            weighted_output = expert_output * expert_weight
            output = output.index_add(0, sample_indices, weighted_output)

        return output

    def forward(self, x_high: torch.Tensor, x_low: torch.Tensor) -> torch.Tensor:
        if x_high.ndim != 4 or x_low.ndim != 4:
            raise ValueError("FGSEF expects both inputs to be 4D tensors [B,C,H,W]")
        if x_high.shape[0] != x_low.shape[0]:
            raise ValueError("High-level and low-level features must have the same batch size")
        if x_low.shape[1] != self.in_channels_low:
            raise ValueError(
                f"Expected low-level feature with {self.in_channels_low} channels, "
                f"got {x_low.shape[1]}"
            )

        # X_tilde = Up(Conv1x1(X_h)); F = X_l + X_tilde.
        x_high_aligned = self.high_proj(x_high)
        x_high_aligned = F.interpolate(
            x_high_aligned,
            size=x_low.shape[-2:],
            mode="bilinear",
            align_corners=True,
        )
        fused = x_low + x_high_aligned

        # Frequency calibration is derived from the aligned high-level feature.
        frequency_weight = self._frequency_calibration(x_high_aligned)
        calibrated = fused * frequency_weight + fused

        # Top-K sparse expert routing and weighted expert aggregation.
        return self._sparse_expert_fusion(calibrated)
