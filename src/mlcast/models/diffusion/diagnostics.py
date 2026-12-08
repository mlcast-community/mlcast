"""Diagnostics for checking that the latent diffusion components work.

The functions here are shared by the tests in ``tests/models/test_diffusion.py``
and the explanatory notebook ``docs/latent_diffusion.ipynb``, so that what is
asserted in the tests is exactly what is shown in the documentation.

matplotlib is only imported inside the plotting functions, so importing this
module does not require it.
"""

from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

import torch
import torch.nn as nn
from beartype import beartype
from jaxtyping import Float, Int, jaxtyped

from mlcast.models.diffusion.conditioner import ConditionerNet
from mlcast.models.diffusion.net import LatentDiffusionNet
from mlcast.models.diffusion.sampler import BaseDiffusionSampler
from mlcast.models.diffusion.scheduler import DiffusionScheduler, extract_schedule_value

if TYPE_CHECKING:
    from matplotlib.figure import Figure


class OracleDenoiser(nn.Module):
    """Denoiser that knows the clean target and returns the exact added noise.

    Given a noisy latent ``x_k`` at diffusion step ``k`` and the clean latent
    ``x_0`` it was made from, the noise follows from the forward process
    ``x_k = sqrt(alpha_bar_k) * x_0 + sqrt(1 - alpha_bar_k) * noise``. A
    sampler driven by this denoiser has no learning error, so any difference
    between its output and ``x_0`` comes from the schedule or sampler code.

    Parameters
    ----------
    clean_latent : Float[torch.Tensor, "batch latent_channels forecast_steps height width"]
        The clean latent the oracle denoises towards.
    scheduler : DiffusionScheduler
        The noise schedule, which must match the one used by the sampler.
    """

    def __init__(
        self,
        clean_latent: Float[torch.Tensor, "batch latent_channels forecast_steps height width"],
        scheduler: DiffusionScheduler,
    ) -> None:
        super().__init__()
        self.register_buffer("clean_latent", clean_latent.clone())
        for name, value in scheduler.buffers(device=clean_latent.device, dtype=clean_latent.dtype).items():
            self.register_buffer(name, value)

    @jaxtyped(typechecker=beartype)
    def forward(
        self,
        noisy: Float[torch.Tensor, "batch latent_channels forecast_steps height width"],
        diffusion_step_index: Int[torch.Tensor, " batch"],
        context: Float[torch.Tensor, "batch condition_channels input_steps height width"],
    ) -> Float[torch.Tensor, "batch latent_channels forecast_steps height width"]:
        """Return the exact noise in ``noisy`` (the context is ignored).

        Parameters
        ----------
        noisy : Float[torch.Tensor, "batch latent_channels forecast_steps height width"]
            Noisy latent at the given diffusion step.
        diffusion_step_index : Int[torch.Tensor, " batch"]
            Index into the diffusion schedule for each sample.
        context : Float[torch.Tensor, "batch condition_channels input_steps height width"]
            Conditioning context; unused, accepted for interface compatibility.

        Returns
        -------
        Float[torch.Tensor, "batch latent_channels forecast_steps height width"]
            The noise that turns the clean latent into ``noisy`` at this step.
        """
        sqrt_alpha = extract_schedule_value(self.sqrt_alphas_cumprod, diffusion_step_index, noisy.shape)
        sqrt_one_minus_alpha = extract_schedule_value(
            self.sqrt_one_minus_alphas_cumprod, diffusion_step_index, noisy.shape
        )
        return (noisy - sqrt_alpha * self.clean_latent) / sqrt_one_minus_alpha


def build_oracle_diffusion_net(
    clean_latent: Float[torch.Tensor, "batch latent_channels forecast_steps height width"],
    n_diffusion_steps: int,
) -> LatentDiffusionNet:
    """Build a ``LatentDiffusionNet`` whose denoiser is an ``OracleDenoiser``.

    The conditioner is a small untrained ``ConditionerNet``; its output is
    ignored by the oracle but still runs, so the full ``forward`` path is used.

    Parameters
    ----------
    clean_latent : Float[torch.Tensor, "batch latent_channels forecast_steps height width"]
        The clean latent the oracle denoises towards.
    n_diffusion_steps : int
        Number of diffusion steps in the noise schedule.

    Returns
    -------
    LatentDiffusionNet
        Diffusion network with an oracle denoiser.
    """
    scheduler = DiffusionScheduler(n_diffusion_steps=n_diffusion_steps)
    conditioner = ConditionerNet(latent_channels=clean_latent.shape[1], hidden_channels=4, num_blocks=1)
    return LatentDiffusionNet(
        conditioner=conditioner,
        denoiser=OracleDenoiser(clean_latent=clean_latent, scheduler=scheduler),
        scheduler=scheduler,
    )


def build_moving_blob_latent(
    n_steps: int,
    height: int = 16,
    width: int = 16,
    velocity: tuple[float, float] = (0.0, 2.0),
    amplitude: float = 2.0,
    blob_width: float = 3.0,
) -> Float[torch.Tensor, "1 1 n_steps height width"]:
    """Build a synthetic latent with a Gaussian blob moving at constant velocity.

    Parameters
    ----------
    n_steps : int
        Number of time steps.
    height, width : int, optional
        Spatial size of the latent. Defaults are ``16``.
    velocity : tuple of float, optional
        Displacement per time step as ``(dy, dx)`` in pixels. Default is
        ``(0.0, 2.0)``.
    amplitude : float, optional
        Peak value of the blob. Default is ``2.0``.
    blob_width : float, optional
        Standard deviation of the blob in pixels. Default is ``3.0``.

    Returns
    -------
    Float[torch.Tensor, "1 1 n_steps height width"]
        The latent, with a batch and a channel dimension of size one.
    """
    yy, xx = torch.meshgrid(
        torch.arange(height, dtype=torch.float32), torch.arange(width, dtype=torch.float32), indexing="ij"
    )
    start_y = height / 2 - velocity[0] * (n_steps - 1) / 2
    start_x = width / 2 - velocity[1] * (n_steps - 1) / 2
    frames = []
    for step in range(n_steps):
        centre_y = start_y + velocity[0] * step
        centre_x = start_x + velocity[1] * step
        squared_distance = (yy - centre_y) ** 2 + (xx - centre_x) ** 2
        frames.append(amplitude * torch.exp(-squared_distance / (2 * blob_width**2)))
    return torch.stack(frames)[None, None]


@dataclass
class ReverseChain:
    """Recorded states of one run of the reverse (denoising) process.

    Attributes
    ----------
    steps : list of int
        Diffusion step denoised at each record, from the last step down to 0.
    noisy_latents : torch.Tensor
        Noisy latent at each recorded step, shape ``(n_steps, *latent_shape)``.
    predicted_clean_latents : torch.Tensor
        Clean latent predicted at each recorded step, same shape.
    final_latent : torch.Tensor
        The sampler's output, shape ``latent_shape``.
    """

    steps: list[int]
    noisy_latents: torch.Tensor
    predicted_clean_latents: torch.Tensor
    final_latent: torch.Tensor


def run_reverse_chain(
    sampler: BaseDiffusionSampler,
    input_latents: Float[torch.Tensor, "batch latent_channels input_steps height width"],
    output_shape: tuple[int, int, int, int, int],
) -> ReverseChain:
    """Run a sampler and record every step of the reverse chain.

    Parameters
    ----------
    sampler : BaseDiffusionSampler
        Sampler (with its diffusion network) to run.
    input_latents : Float[torch.Tensor, "batch latent_channels input_steps height width"]
        Encoded input-history latents.
    output_shape : tuple of int
        Shape of the forecast latent, ``(batch, channels, forecast_steps, height, width)``.

    Returns
    -------
    ReverseChain
        The recorded chain and the final sample.
    """
    steps: list[int] = []
    noisy_latents: list[torch.Tensor] = []
    predicted_clean_latents: list[torch.Tensor] = []

    def record_step(step: int, noisy_latent: torch.Tensor, predicted_clean_latent: torch.Tensor) -> None:
        """Store one reverse step.

        Parameters
        ----------
        step : int
            Diffusion step being denoised.
        noisy_latent : torch.Tensor
            Noisy latent at that step.
        predicted_clean_latent : torch.Tensor
            Clean latent predicted from it.
        """
        steps.append(step)
        noisy_latents.append(noisy_latent.detach().clone())
        predicted_clean_latents.append(predicted_clean_latent.detach().clone())

    with torch.no_grad():
        final_latent = sampler.sample(input_latents, output_shape, step_callback=record_step)
    return ReverseChain(
        steps=steps,
        noisy_latents=torch.stack(noisy_latents),
        predicted_clean_latents=torch.stack(predicted_clean_latents),
        final_latent=final_latent,
    )


def _compute_rmse(a: torch.Tensor, b: torch.Tensor) -> float:
    """Compute the root-mean-square difference between two tensors.

    Parameters
    ----------
    a, b : torch.Tensor
        Tensors of the same shape.

    Returns
    -------
    float
        Root-mean-square difference.
    """
    return float(torch.sqrt(torch.mean((a - b) ** 2)))


def plot_reverse_chain_errors(chain: ReverseChain, clean_latent: torch.Tensor) -> "Figure":
    """Plot the error of the noisy and predicted clean latents along the reverse chain.

    Parameters
    ----------
    chain : ReverseChain
        Recorded reverse chain.
    clean_latent : torch.Tensor
        The clean latent the chain should arrive at.

    Returns
    -------
    matplotlib.figure.Figure
        Figure with RMSE against the clean latent vs diffusion step.
    """
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure

    noisy_rmse = [_compute_rmse(latent, clean_latent) for latent in chain.noisy_latents]
    predicted_rmse = [_compute_rmse(latent, clean_latent) for latent in chain.predicted_clean_latents]

    fig = Figure(figsize=(6, 3.5), layout="constrained")
    FigureCanvasAgg(fig)
    ax = fig.add_subplot()
    # Exact zeros cannot be shown on a log axis, so clip at a floor well below float32 precision.
    error_floor = 1e-9
    ax.plot(chain.steps, [max(value, error_floor) for value in noisy_rmse], label="noisy latent $x_k$")
    ax.plot(
        chain.steps,
        [max(value, error_floor) for value in predicted_rmse],
        label=r"predicted clean latent $\hat{x}_0$",
    )
    ax.set_xlim(max(chain.steps), min(chain.steps))
    ax.set_yscale("log")
    ax.set_ylim(bottom=error_floor)
    ax.set_xlabel("diffusion step $k$ (sampling runs left to right)")
    ax.set_ylabel("RMSE vs clean latent")
    ax.legend()
    return fig


def save_reverse_chain_animation(
    chain: ReverseChain,
    clean_latent: torch.Tensor,
    path: Path,
    n_frames: int = 20,
    time_index: int = 0,
    fps: int = 8,
    dpi: int = 60,
) -> Path:
    """Save a GIF of the noisy latent being denoised, next to the clean target.

    Parameters
    ----------
    chain : ReverseChain
        Recorded reverse chain.
    clean_latent : torch.Tensor
        The clean latent, shape ``(batch, channels, time, height, width)``.
    path : Path
        Output GIF path.
    n_frames : int, optional
        Number of reverse steps to show, evenly spaced. Default is ``20``.
    time_index : int, optional
        Forecast time step to show. Default is ``0``.
    fps : int, optional
        Frames per second. Default is ``8``.
    dpi : int, optional
        Resolution; kept low so the GIF stays small enough to embed in a
        notebook. Default is ``60``.

    Returns
    -------
    Path
        The path the animation was written to.
    """
    from matplotlib.animation import FuncAnimation, PillowWriter
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure

    target = clean_latent[0, 0, time_index].cpu().numpy()
    frame_indices = torch.linspace(0, len(chain.steps) - 1, min(n_frames, len(chain.steps))).round().long().tolist()
    vmax = float(target.max())

    fig = Figure(figsize=(5, 2.6), layout="constrained")
    FigureCanvasAgg(fig)
    ax_noisy, ax_target = fig.subplots(1, 2)
    image = ax_noisy.imshow(
        chain.noisy_latents[0, 0, 0, time_index].cpu().numpy(), vmin=-vmax, vmax=vmax, cmap="RdBu_r"
    )
    ax_target.imshow(target, vmin=-vmax, vmax=vmax, cmap="RdBu_r")
    ax_target.set_title("clean latent $x_0$")
    for ax in (ax_noisy, ax_target):
        ax.set_xticks([])
        ax.set_yticks([])
    fig.colorbar(image, ax=[ax_noisy, ax_target], shrink=0.8)

    def draw_frame(frame: int) -> list:
        """Draw one reverse step.

        Parameters
        ----------
        frame : int
            Index into the recorded chain.

        Returns
        -------
        list
            The updated artists.
        """
        image.set_data(chain.noisy_latents[frame, 0, 0, time_index].cpu().numpy())
        ax_noisy.set_title(f"noisy latent $x_k$, k = {chain.steps[frame]}")
        return [image]

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    FuncAnimation(fig, draw_frame, frames=frame_indices).save(path, writer=PillowWriter(fps=fps), dpi=dpi)
    return path
