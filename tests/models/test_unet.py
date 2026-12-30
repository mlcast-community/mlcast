"""Forward/backward and interface tests for the autoregressive U-Net models."""

from unittest.mock import patch

import pytest
import torch

from mlcast.losses import CRPS, build_loss
from mlcast.models.unet import StochasticUNetModel, UNetModel


@pytest.mark.parametrize(
    "channels,height,width",
    [(1, 16, 16), (1, 17, 19), (2, 19, 21)],
)
def test_unet_forward_backward(channels: int, height: int, width: int) -> None:
    """Deterministic U-Net preserves variable count and odd spatial shapes."""
    model = UNetModel(input_channels=channels, input_steps=3, base_channels=4, num_blocks=2)
    x = torch.randn(2, 3, channels, height, width)

    # Validation requests ten members even for a deterministic network.
    predictions = model(x, steps=4, ensemble_size=10)

    assert predictions.shape == (2, 4, channels, height, width)
    predictions.square().mean().backward()
    assert model.input_conv.net[0].weight.grad is not None


@pytest.mark.parametrize("ensemble_size", [1, 4, 10])
def test_stochastic_unet_output_shape(ensemble_size: int) -> None:
    """Single and ensemble output conventions match MLCast."""
    model = StochasticUNetModel(input_channels=1, input_steps=3, base_channels=4, num_blocks=2, noise_channels=2)
    x = torch.randn(2, 3, 1, 17, 19)
    prediction = model(x, steps=2, ensemble_size=ensemble_size)

    assert prediction.shape == (2, 2, ensemble_size, 17, 19)


def test_stochastic_unet_crps_backward() -> None:
    """Stochastic output supports the existing differentiable CRPS loss."""
    model = StochasticUNetModel(input_channels=1, input_steps=3, base_channels=4, num_blocks=2, noise_channels=2)
    x = torch.randn(2, 3, 1, 17, 19)
    target = torch.randn(2, 2, 1, 17, 19)
    prediction = model(x, steps=2, ensemble_size=4)

    loss = CRPS()(prediction, target)
    assert torch.isfinite(loss)
    loss.backward()
    assert model.input_conv.net[0].weight.grad is not None


def test_stochastic_members_differ() -> None:
    """Nonzero noise should yield at least two different members."""
    torch.manual_seed(1234)
    model = StochasticUNetModel(input_channels=1, input_steps=3, base_channels=4, num_blocks=2, noise_channels=2)
    x = torch.randn(1, 3, 1, 17, 19)
    prediction = model(x, steps=2, ensemble_size=4)

    assert not torch.equal(prediction[:, :, 0], prediction[:, :, 1])


def test_unet_rejects_mismatched_input_steps() -> None:
    model = UNetModel(input_channels=1, input_steps=3, base_channels=4, num_blocks=2)
    with pytest.raises(ValueError, match="Expected 3 input steps"):
        model(torch.randn(1, 2, 1, 16, 16), steps=1)


def test_stochastic_unet_rejects_multi_variable_ensemble() -> None:
    model = StochasticUNetModel(input_channels=2, input_steps=3, base_channels=4, num_blocks=2)
    with pytest.raises(ValueError, match="only for one output channel"):
        model(torch.randn(1, 3, 2, 16, 16), steps=2, ensemble_size=3)


def test_sliding_window_preserves_channel_order() -> None:
    """One step drops both channels of the oldest frame and appends the prediction."""
    model = UNetModel(input_channels=2, input_steps=2, base_channels=4, num_blocks=1)
    x = torch.arange(4.0).reshape(1, 2, 2, 1, 1)
    with patch.object(model, "_predict_one_step", side_effect=lambda window: window[:, :2] + 10):
        result = model(x, steps=3)
    torch.testing.assert_close(result.flatten(), torch.tensor([10.0, 11.0, 12.0, 13.0, 20.0, 21.0]))


def test_stochastic_members_stay_with_their_sample() -> None:
    """Verify batch and time order without relying on learned weights."""
    model = StochasticUNetModel(input_steps=1, base_channels=4, num_blocks=1, noise_channels=1)
    x = torch.tensor([1.0, 7.0]).reshape(2, 1, 1, 1, 1)
    with patch.object(model, "_predict_one_step", side_effect=lambda window: window[:, :1] + 1):
        y = model(x, steps=2, ensemble_size=3)
    expected = torch.tensor([[2.0, 3.0], [8.0, 9.0]])
    torch.testing.assert_close(y[..., 0, 0], expected.unsqueeze(-1).expand(2, 2, 3))


@pytest.mark.parametrize("loss_class", ["mse", "crps", "afcrps"])
def test_unet_sequence_mask(loss_class: str) -> None:
    """A missing pixel stays excluded at every step and for every member."""
    cls = UNetModel if loss_class == "mse" else StochasticUNetModel
    model = cls(input_steps=4, base_channels=4, num_blocks=2)
    prediction = model(torch.randn(2, 4, 1, 13, 15), steps=3, ensemble_size=4)
    target = torch.randn(2, 3, 1, 13, 15)
    mask = torch.ones(2, 1, 1, 13, 15)
    mask[..., 0, 0] = 0
    params = None if loss_class == "mse" else {"temporal_lambda": 0.01}
    criterion = build_loss(loss_class, loss_params=params, masked_loss=True)
    loss = criterion(prediction, target, mask)
    changed = target.clone()
    changed[..., 0, 0] += 100
    torch.testing.assert_close(loss, criterion(prediction, changed, mask))
    assert torch.isfinite(loss)
    loss.backward()
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters())


@pytest.mark.parametrize("kernel_size", [0, 2, -1])
def test_bad_kernel_size(kernel_size: int) -> None:
    with pytest.raises(ValueError, match="positive odd"):
        UNetModel(kernel_size=kernel_size)


def test_bad_noise_scale() -> None:
    with pytest.raises(ValueError, match="noise_scale"):
        StochasticUNetModel(noise_scale=float("nan"))
