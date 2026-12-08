"""Samplers that run the reverse (denoising) process of a latent diffusion model."""

from abc import ABC, abstractmethod
from collections.abc import Callable

import torch
from beartype import beartype
from jaxtyping import Float, jaxtyped

from mlcast.models.diffusion.net import LatentDiffusionNet
from mlcast.models.diffusion.scheduler import extract_schedule_value

StepCallback = Callable[[int, torch.Tensor, torch.Tensor], None]


class BaseDiffusionSampler(ABC):
    """Interface for samplers that generate forecast latents with a diffusion net.

    A sampler starts from Gaussian noise and repeatedly calls the diffusion net
    to remove noise, ending with a sample of the forecast latent. Samplers differ
    in which diffusion steps they visit and how they move from one to the next.

    Parameters
    ----------
    net : LatentDiffusionNet
        Trained diffusion network.
    """

    def __init__(self, net: LatentDiffusionNet) -> None:
        self.net = net

    @abstractmethod
    def sample(
        self,
        input_latents: Float[torch.Tensor, "batch latent_channels input_steps height width"],
        output_shape: tuple[int, int, int, int, int],
        step_callback: StepCallback | None = None,
    ) -> Float[torch.Tensor, "batch latent_channels forecast_steps height width"]:
        """Sample forecast latents conditioned on input latents.

        Parameters
        ----------
        input_latents : Float[torch.Tensor, "batch latent_channels input_steps height width"]
            Encoded input-history latents.
        output_shape : tuple of int
            Shape of the forecast latent to sample, ordered as
            ``(batch, channels, forecast_steps, height, width)``.
        step_callback : callable or None, optional
            Called once per reverse step as
            ``step_callback(step, noisy_latent, predicted_clean_latent)``, with the
            diffusion step being denoised, the noisy latent at that step and the
            clean latent predicted from it. Used to inspect or visualise the
            reverse chain. Default is ``None``.

        Returns
        -------
        Float[torch.Tensor, "batch latent_channels forecast_steps height width"]
            Sampled forecast latent.
        """


class DDIMSampler(BaseDiffusionSampler):
    """DDIM sampler (Song et al., 2020), the sampler of the original latent diffusion work.

    Each reverse step uses the predicted noise to estimate the clean latent
    ``x0``, then moves to the next (lower) diffusion step ``s`` with

    ``x_s = sqrt(alpha_bar_s) * x0 + sqrt(1 - alpha_bar_s - sigma^2) * noise_pred + sigma * z``,

    where ``z`` is fresh Gaussian noise and
    ``sigma = eta * sqrt((1 - alpha_bar_s) / (1 - alpha_bar_k)) * sqrt(1 - alpha_bar_k / alpha_bar_s)``
    for the current step ``k``.

    - ``eta = 0`` is deterministic: the only randomness is the starting noise.
    - ``eta = 1`` adds fresh noise each step and matches ancestral DDPM sampling.

    The sampler can visit a subset of the training diffusion steps
    (``n_sampling_steps``), evenly spaced from the last step down to step 0,
    which makes sampling much faster than visiting all steps.

    Parameters
    ----------
    net : LatentDiffusionNet
        Trained diffusion network.
    n_sampling_steps : int or None, optional
        Number of diffusion steps to visit. ``None`` visits every step of the
        training schedule. Default is ``None``.
    eta : float, optional
        Amount of fresh noise per step, from ``0`` (deterministic) to ``1``
        (ancestral DDPM). Default is ``0.0``.

    Raises
    ------
    ValueError
        If ``n_sampling_steps`` is not between 1 and the number of diffusion
        steps, or ``eta`` is negative.
    """

    def __init__(self, net: LatentDiffusionNet, n_sampling_steps: int | None = None, eta: float = 0.0) -> None:
        super().__init__(net)
        if n_sampling_steps is not None and not 1 <= n_sampling_steps <= net.n_diffusion_steps:
            raise ValueError(
                f"n_sampling_steps ({n_sampling_steps}) must be between 1 and the number of "
                f"diffusion steps ({net.n_diffusion_steps})."
            )
        if eta < 0:
            raise ValueError(f"eta ({eta}) must not be negative.")
        self.n_sampling_steps = n_sampling_steps
        self.eta = eta

    def build_sampling_steps(self) -> list[int]:
        """Return the diffusion steps to visit, from the last step down to 0.

        Returns
        -------
        list of int
            Distinct diffusion step indices in decreasing order, always
            starting at the last step and ending at step 0.
        """
        n_diffusion_steps = self.net.n_diffusion_steps
        n_sampling_steps = self.n_sampling_steps or n_diffusion_steps
        steps = torch.linspace(n_diffusion_steps - 1, 0, n_sampling_steps).round().long().tolist()
        return list(dict.fromkeys(steps))

    @jaxtyped(typechecker=beartype)
    def sample(
        self,
        input_latents: Float[torch.Tensor, "batch latent_channels input_steps height width"],
        output_shape: tuple[int, int, int, int, int],
        step_callback: StepCallback | None = None,
    ) -> Float[torch.Tensor, "batch latent_channels forecast_steps height width"]:
        """Sample forecast latents conditioned on input latents.

        Parameters
        ----------
        input_latents : Float[torch.Tensor, "batch latent_channels input_steps height width"]
            Encoded input-history latents.
        output_shape : tuple of int
            Shape of the forecast latent to sample, ordered as
            ``(batch, channels, forecast_steps, height, width)``.
        step_callback : callable or None, optional
            Called once per reverse step as
            ``step_callback(step, noisy_latent, predicted_clean_latent)``.
            Default is ``None``.

        Returns
        -------
        Float[torch.Tensor, "batch latent_channels forecast_steps height width"]
            Sampled forecast latent.
        """
        batch_size = output_shape[0]
        device = input_latents.device

        def gather(values: torch.Tensor, step: int, shape: torch.Size) -> torch.Tensor:
            """Gather a schedule value for one diffusion step, broadcastable over ``shape``.

            Parameters
            ----------
            values : torch.Tensor
                One-dimensional schedule tensor.
            step : int
                Diffusion step index.
            shape : torch.Size
                Shape of the tensor the value is broadcast against.

            Returns
            -------
            torch.Tensor
                The value, shaped ``(batch, 1, ..., 1)``.
            """
            step_index = torch.full((batch_size,), step, device=device, dtype=torch.long)
            return extract_schedule_value(values, step_index, shape)

        steps = self.build_sampling_steps()
        x = torch.randn(output_shape, device=device, dtype=input_latents.dtype)
        for position, step in enumerate(steps):
            diffusion_step_index = torch.full((batch_size,), step, device=device, dtype=torch.long)
            predicted_noise = self.net(x, diffusion_step_index, input_latents)
            sqrt_alpha = gather(self.net.sqrt_alphas_cumprod, step, x.shape)
            sqrt_one_minus_alpha = gather(self.net.sqrt_one_minus_alphas_cumprod, step, x.shape)
            x0 = (x - sqrt_one_minus_alpha * predicted_noise) / sqrt_alpha.clamp_min(1e-6)
            if step_callback is not None:
                step_callback(step, x, x0)

            if position == len(steps) - 1:
                x = x0
                break

            next_step = steps[position + 1]
            alpha_bar = gather(self.net.alphas_cumprod, step, x.shape)
            alpha_bar_next = gather(self.net.alphas_cumprod, next_step, x.shape)
            sigma = (
                self.eta
                * torch.sqrt((1 - alpha_bar_next) / (1 - alpha_bar))
                * torch.sqrt(1 - alpha_bar / alpha_bar_next)
            )
            direction = torch.sqrt((1 - alpha_bar_next - sigma**2).clamp_min(0)) * predicted_noise
            x = torch.sqrt(alpha_bar_next) * x0 + direction + sigma * torch.randn_like(x)
        return x
