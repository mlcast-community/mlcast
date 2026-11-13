"""Latent diffusion network composed from conditioner and denoiser modules."""

import torch
import torch.nn as nn
from beartype import beartype
from jaxtyping import Float, Int, jaxtyped

from mlcast.models.diffusion.conditioner import ConditionerNet
from mlcast.models.diffusion.denoiser import DenoiserUNet
from mlcast.models.diffusion.scheduler import DiffusionScheduler, extract_schedule_value


class LatentDiffusionNet(nn.Module):
    """Trainable latent diffusion denoising network.

    The network learns to forecast future latents (from the autoencoder) by
    learning to remove noise from them, given the latents of the input history.
    It combines three parts:

    - ``scheduler`` defines the noise schedule: for each diffusion step index
      ``k`` in ``[0, n_diffusion_steps)`` how much of the clean signal is kept
      and how much Gaussian noise is mixed in. Noise grows with the index:
      index 0 is almost clean, and with enough steps (e.g. 1000 with the
      default betas) the last index is almost pure noise. The schedule tensors are copied into
      registered buffers at construction, so the scheduler object itself is
      not kept.
    - ``conditioner`` turns the input-history latents into a conditioning
      context. It is the only part that sees the input history.
    - ``denoiser`` predicts the noise in a noised forecast latent, given the
      diffusion step index and the conditioning context (which it resizes
      along time to the forecast length if they differ).

    Training (see ``LatentSpaceForecastingTaskModule``): pick a random
    diffusion step index per sample, noise the clean target latents to that
    step with :meth:`q_sample`, and train :meth:`forward` to predict the
    added noise (MSE). Only the conditioner and denoiser have trainable
    parameters.

    Sampling (see ``DiffusionSampler``): start from pure noise at the last
    diffusion step and repeatedly call :meth:`forward` to estimate the noise,
    stepping the index down to 0 to get a forecast latent, which the
    autoencoder then decodes.

    Parameters
    ----------
    conditioner : ConditionerNet
        Network that builds context from input-history latents. It must accept
        ``Float[Tensor, "batch latent_channels input_steps height width"]`` and
        return ``Float[Tensor, "batch condition_channels input_steps height width"]``.
    denoiser : DenoiserUNet
        Network that predicts noise from noised target latents. It must accept
        ``noisy`` with shape
        ``Float[Tensor, "batch latent_channels forecast_steps height width"]``,
        ``diffusion_step_index`` with shape ``Int[Tensor, "batch"]``, and
        ``context`` with shape
        ``Float[Tensor, "batch condition_channels input_steps height width"]``;
        it must return
        ``Float[Tensor, "batch latent_channels forecast_steps height width"]``.
    scheduler : DiffusionScheduler
        Diffusion noise scheduler. Calling ``scheduler.buffers(device, dtype)``
        must return one-dimensional tensors of length
        ``scheduler.n_diffusion_steps`` for ``sqrt_alphas_cumprod`` and
        ``sqrt_one_minus_alphas_cumprod`` so they can be gathered with
        diffusion step indices shaped ``(batch,)`` and broadcast over latent
        tensors shaped ``(batch, latent_channels, forecast_steps, height, width)``.
    """

    def __init__(self, conditioner: ConditionerNet, denoiser: DenoiserUNet, scheduler: DiffusionScheduler) -> None:
        super().__init__()
        # Stored as attributes so they are registered as submodules (trained, saved, moved to device).
        self.conditioner = conditioner
        self.denoiser = denoiser
        # The scheduler itself is not kept: its schedule is copied into registered buffers so it follows
        # the module's device and is saved in checkpoints, and only the number of steps is needed besides.
        self.n_diffusion_steps = scheduler.n_diffusion_steps
        for name, value in scheduler.buffers(device=torch.device("cpu")).items():
            self.register_buffer(name, value)

    @jaxtyped(typechecker=beartype)
    def q_sample(
        self,
        x0: Float[torch.Tensor, "batch channels time height width"],
        diffusion_step_index: Int[torch.Tensor, " batch"],
        noise: Float[torch.Tensor, "batch channels time height width"] | None = None,
    ) -> Float[torch.Tensor, "batch channels time height width"]:
        """Diffuse clean latents to a chosen diffusion step.

        Parameters
        ----------
        x0 : Float[torch.Tensor, "batch channels time height width"]
            Clean target latent.
        diffusion_step_index : Int[torch.Tensor, "batch"]
            Index into the diffusion schedule for each sample.
        noise : Float[torch.Tensor, "batch channels time height width"] or None, optional
            Noise to add. If ``None``, standard Gaussian noise is sampled.
            Default is ``None``.

        Returns
        -------
        Float[torch.Tensor, "batch channels time height width"]
            Noised target latent.
        """
        if noise is None:
            noise = torch.randn_like(x0)
        sqrt_alpha = extract_schedule_value(self.sqrt_alphas_cumprod, diffusion_step_index, x0.shape)
        sqrt_one_minus_alpha = extract_schedule_value(
            self.sqrt_one_minus_alphas_cumprod, diffusion_step_index, x0.shape
        )
        return sqrt_alpha * x0 + sqrt_one_minus_alpha * noise

    @jaxtyped(typechecker=beartype)
    def forward(
        self,
        noised_target: Float[torch.Tensor, "batch latent_channels forecast_steps height width"],
        diffusion_step_index: Int[torch.Tensor, " batch"],
        input_latents: Float[torch.Tensor, "batch latent_channels input_steps height width"],
    ) -> Float[torch.Tensor, "batch latent_channels forecast_steps height width"]:
        """Predict noise from a noised target latent and input context.

        Parameters
        ----------
        noised_target : Float[torch.Tensor, "batch latent_channels forecast_steps height width"]
            Noised target latent.
        diffusion_step_index : Int[torch.Tensor, "batch"]
            Index into the diffusion schedule for each sample.
        input_latents : Float[torch.Tensor, "batch latent_channels input_steps height width"]
            Encoded input-history latents.

        Returns
        -------
        Float[torch.Tensor, "batch latent_channels forecast_steps height width"]
            Predicted noise.
        """
        context = self.conditioner(input_latents)
        return self.denoiser(noised_target, diffusion_step_index, context=context)
