"""Autoregressive U-Nets for deterministic and ensemble nowcasting."""

import math

import torch
import torch.nn as nn
import torch.nn.functional as F
from beartype import beartype
from jaxtyping import Float, jaxtyped


class DoubleConv(nn.Module):
    """Two padded convolutions, each followed by ReLU."""

    def __init__(self, input_channels: int, output_channels: int, kernel_size: int = 3) -> None:
        super().__init__()
        padding = kernel_size // 2
        self.net = nn.Sequential(
            nn.Conv2d(input_channels, output_channels, kernel_size=kernel_size, padding=padding),
            nn.ReLU(inplace=True),
            nn.Conv2d(output_channels, output_channels, kernel_size=kernel_size, padding=padding),
            nn.ReLU(inplace=True),
        )

    @jaxtyped(typechecker=beartype)
    def forward(
        self, x: Float[torch.Tensor, "batch channels height width"]
    ) -> Float[torch.Tensor, "batch channels_out height width"]:
        return self.net(x)


class DownBlock(nn.Module):
    """Halve the spatial resolution before applying the convolutions."""

    def __init__(self, input_channels: int, output_channels: int, kernel_size: int = 3) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.MaxPool2d(2),
            DoubleConv(input_channels, output_channels, kernel_size=kernel_size),
        )

    @jaxtyped(typechecker=beartype)
    def forward(
        self, x: Float[torch.Tensor, "batch channels height width"]
    ) -> Float[torch.Tensor, "batch channels_out height_out width_out"]:
        return self.net(x)


class UpBlock(nn.Module):
    """Upsampling U-Net block with skip connection."""

    def __init__(self, input_channels: int, skip_channels: int, output_channels: int, kernel_size: int = 3) -> None:
        super().__init__()
        self.up = nn.ConvTranspose2d(input_channels, input_channels // 2, kernel_size=2, stride=2)
        self.conv = DoubleConv(input_channels // 2 + skip_channels, output_channels, kernel_size=kernel_size)

    @jaxtyped(typechecker=beartype)
    def forward(
        self,
        x: Float[torch.Tensor, "batch channels height width"],
        skip: Float[torch.Tensor, "batch skip_channels skip_height skip_width"],
    ) -> Float[torch.Tensor, "batch channels_out skip_height skip_width"]:
        x = self.up(x)
        x = torch.cat([skip, x], dim=1)
        return self.conv(x)


class _UNetBase(nn.Module):
    """Shared 2D encoder, decoder and sliding input window."""

    def __init__(
        self,
        input_channels: int,
        input_steps: int,
        base_channels: int,
        num_blocks: int,
        kernel_size: int,
        noise_channels: int,
        noise_scale: float,
    ) -> None:
        super().__init__()
        if input_channels < 1:
            raise ValueError("input_channels must be at least 1.")
        if input_steps < 1:
            raise ValueError("input_steps must be at least 1.")
        if base_channels < 1:
            raise ValueError("base_channels must be at least 1.")
        if num_blocks < 1:
            raise ValueError("num_blocks must be at least 1.")
        if kernel_size < 1 or kernel_size % 2 != 1:
            raise ValueError("kernel_size must be a positive odd integer.")

        self.input_channels = input_channels
        self.input_steps = input_steps
        self.base_channels = base_channels
        self.num_blocks = num_blocks
        self.noise_channels = noise_channels
        self.noise_scale = noise_scale

        stacked_channels = input_steps * input_channels + noise_channels
        channels = [base_channels * 2**i for i in range(num_blocks + 1)]
        self.input_conv = DoubleConv(stacked_channels, channels[0], kernel_size=kernel_size)
        self.down_blocks = nn.ModuleList(
            [DownBlock(channels[i], channels[i + 1], kernel_size=kernel_size) for i in range(num_blocks)]
        )
        self.up_blocks = nn.ModuleList(
            [
                UpBlock(channels[i + 1], channels[i], channels[i], kernel_size=kernel_size)
                for i in reversed(range(num_blocks))
            ]
        )
        self.output_conv = nn.Conv2d(base_channels, input_channels, kernel_size=1)

    @jaxtyped(typechecker=beartype)
    def _predict_one_step(
        self, x: Float[torch.Tensor, "batch stacked_channels height width"]
    ) -> Float[torch.Tensor, "batch channels height width"]:
        """Pad once so all decoder levels line up with their encoder skips."""
        height, width = x.shape[-2:]
        divisor = 2**self.num_blocks
        pad_h, pad_w = -height % divisor, -width % divisor
        if pad_h or pad_w:
            x = F.pad(x, (0, pad_w, 0, pad_h))

        x = self.input_conv(x)
        skips = []
        for block in self.down_blocks:
            skips.append(x)
            x = block(x)
        for block, skip in zip(self.up_blocks, reversed(skips), strict=True):
            x = block(x, skip)
        return self.output_conv(x)[..., :height, :width]

    @jaxtyped(typechecker=beartype)
    def forward(
        self,
        x: Float[torch.Tensor, "batch time channels height width"],
        steps: int,
        ensemble_size: int = 1,
    ) -> Float[torch.Tensor, "batch forecast_steps out_channels height width"]:
        """Predict future frames by feeding each prediction back into the input window.

        Parameters
        ----------
        x : torch.Tensor
            Normalized observations in (batch, time, channels, height, width) order.
        steps : int
            Number of frames to predict.
        ensemble_size : int, optional
            Number of independent stochastic trajectories. Defaults to one.
            The deterministic model always produces a single trajectory.

        Returns
        -------
        torch.Tensor
            Shape (B, steps, C, H, W) for one trajectory. Multiple stochastic
            trajectories require C = 1 and return (B, steps, members, H, W).
        """
        if steps < 1:
            raise ValueError("steps must be at least 1.")
        batch, time, channels, height, width = x.shape
        if time != self.input_steps:
            raise ValueError(f"Expected {self.input_steps} input steps, got {time}.")
        if channels != self.input_channels:
            raise ValueError(f"Expected {self.input_channels} input channels, got {channels}.")

        if ensemble_size < 1:
            raise ValueError("ensemble_size must be at least 1.")
        members = ensemble_size if self.noise_channels else 1
        if members > 1 and channels != 1:
            raise ValueError("U-Net ensembles are supported only for one output channel.")

        window = x.reshape(batch, time * channels, height, width)
        if members > 1:
            window = window.repeat_interleave(members, dim=0)

        predictions = []
        for step in range(steps):
            model_input = window
            if self.noise_channels:
                noise = torch.randn(batch * members, self.noise_channels, height, width, dtype=x.dtype, device=x.device)
                model_input = torch.cat([window, noise * self.noise_scale], dim=1)
            pred = self._predict_one_step(model_input)
            predictions.append(pred)
            if step + 1 < steps:
                window = torch.cat([window[:, channels:], pred], dim=1)

        forecasts = torch.stack(predictions, dim=1)
        if members == 1:
            return forecasts
        # repeat_interleave groups members by sample. CRPS expects members on axis 2.
        return forecasts.reshape(batch, members, steps, height, width).transpose(1, 2).contiguous()


class UNetModel(_UNetBase):
    """Deterministic autoregressive U-Net with a linear output layer.

    Parameters
    ----------
    input_channels : int, optional
        Number of variables per frame.
    input_steps : int, optional
        Number of past frames stacked along the channel axis.
    base_channels : int, optional
        Feature channels at the first level, doubled after each pooling step.
    num_blocks : int, optional
        Number of downsampling and matching upsampling stages.
    kernel_size : int, optional
        Positive odd side length for the convolution kernels.
    """

    def __init__(
        self,
        input_channels: int = 1,
        input_steps: int = 6,
        base_channels: int = 32,
        num_blocks: int = 4,
        kernel_size: int = 3,
    ) -> None:
        super().__init__(input_channels, input_steps, base_channels, num_blocks, kernel_size, 0, 0.0)


class StochasticUNetModel(_UNetBase):
    """Autoregressive U-Net with fresh Gaussian noise per member and forecast step.

    Parameters
    ----------
    input_channels : int, optional
        Number of variables per frame. Multiple members require one variable.
    input_steps : int, optional
        Number of past frames stacked along the channel axis.
    base_channels : int, optional
        Number of feature channels at the first level.
    num_blocks : int, optional
        Number of downsampling and matching upsampling stages.
    kernel_size : int, optional
        Positive odd side length for the convolution kernels.
    noise_channels : int, optional
        Number of independent Gaussian fields appended to each input window.
    noise_scale : float, optional
        Standard deviation of the fields. Zero disables stochastic variation.
    """

    def __init__(
        self,
        input_channels: int = 1,
        input_steps: int = 6,
        base_channels: int = 32,
        num_blocks: int = 4,
        kernel_size: int = 3,
        noise_channels: int = 4,
        noise_scale: float = 1.0,
    ) -> None:
        if noise_channels < 1:
            raise ValueError("noise_channels must be at least 1.")
        if not math.isfinite(noise_scale) or noise_scale < 0:
            raise ValueError("noise_scale must be finite and non-negative.")
        super().__init__(
            input_channels, input_steps, base_channels, num_blocks, kernel_size, noise_channels, noise_scale
        )
