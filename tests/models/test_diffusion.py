from pathlib import Path

import pytest
import torch
from loguru import logger

from mlcast.models.diffusion import (
    ConditionerNet,
    DDIMSampler,
    DenoiserUNet,
    DiffusionScheduler,
    LatentDiffusionNet,
)
from mlcast.models.diffusion.diagnostics import (
    build_moving_blob_latent,
    build_oracle_diffusion_net,
    plot_reverse_chain_errors,
    run_reverse_chain,
    save_reverse_chain_animation,
)
from mlcast.models.diffusion.scheduler import extract_schedule_value


def _build_diffusion_net(
    latent_channels: int = 1, hidden_channels: int = 8, n_diffusion_steps: int = 4
) -> LatentDiffusionNet:
    conditioner = ConditionerNet(latent_channels=latent_channels, hidden_channels=hidden_channels, num_blocks=1)
    denoiser = DenoiserUNet(
        latent_channels=latent_channels,
        condition_channels=hidden_channels,
        hidden_channels=hidden_channels,
        num_blocks=1,
    )
    scheduler = DiffusionScheduler(n_diffusion_steps=n_diffusion_steps)
    return LatentDiffusionNet(conditioner=conditioner, denoiser=denoiser, scheduler=scheduler)


def test_latent_diffusion_net_api() -> None:
    """LatentDiffusionNet should predict noise with the target latent shape."""
    input_steps = 2
    forecast_steps = 3
    latent_channels = 1
    height = 4
    width = 4
    diffusion_net = _build_diffusion_net(latent_channels=latent_channels, hidden_channels=4, n_diffusion_steps=2)
    noised_target = torch.randn(2, latent_channels, forecast_steps, height, width)
    input_latents = torch.randn(2, latent_channels, input_steps, height, width)
    diffusion_step_index = torch.zeros(2, dtype=torch.long)

    with torch.no_grad():
        predicted_noise = diffusion_net(noised_target, diffusion_step_index, input_latents)

    assert predicted_noise.shape == noised_target.shape


@pytest.mark.parametrize("n_sampling_steps", [None, 20])
def test_oracle_denoiser_recovers_clean_latent(plot_dir: Path | None, n_sampling_steps: int | None) -> None:
    """Deterministic DDIM with a perfect denoiser must follow the forward process back to the clean latent (0.1.1).

    With the exact noise, the sampler's predicted clean latent is exact at every step, and each
    reverse step must land on the forward-process state of the next visited step,
    ``x_k = sqrt(alpha_bar_k) * x_0 + sqrt(1 - alpha_bar_k) * noise``, for one fixed noise. This
    holds both when visiting every diffusion step and when skipping steps. Only checking the final
    output would not be enough: the last step recovers ``x_0`` whatever the earlier steps did.
    Checking every step catches wrong schedule indices or reverse-step formulas.
    """
    torch.manual_seed(0)
    n_diffusion_steps = 200
    clean_latent = build_moving_blob_latent(n_steps=3, height=32, width=32)
    net = build_oracle_diffusion_net(clean_latent, n_diffusion_steps=n_diffusion_steps)
    input_latents = torch.randn(1, 1, 2, *clean_latent.shape[-2:])
    sampler = DDIMSampler(net, n_sampling_steps=n_sampling_steps, eta=0.0)

    chain = run_reverse_chain(sampler, input_latents, output_shape=tuple(clean_latent.shape))

    expected_n_steps = n_sampling_steps or n_diffusion_steps
    assert len(chain.steps) == expected_n_steps
    assert chain.steps[0] == n_diffusion_steps - 1 and chain.steps[-1] == 0
    assert chain.steps == sorted(chain.steps, reverse=True)
    torch.testing.assert_close(chain.final_latent, clean_latent, atol=1e-4, rtol=0)
    for predicted_clean_latent in chain.predicted_clean_latents:
        torch.testing.assert_close(predicted_clean_latent, clean_latent, atol=1e-4, rtol=0)

    # The noise implied by the starting latent stays fixed along the chain.
    first_step_index = torch.full((1,), chain.steps[0], dtype=torch.long)
    sqrt_alpha = extract_schedule_value(net.sqrt_alphas_cumprod, first_step_index, clean_latent.shape)
    sqrt_one_minus_alpha = extract_schedule_value(
        net.sqrt_one_minus_alphas_cumprod, first_step_index, clean_latent.shape
    )
    noise = (chain.noisy_latents[0] - sqrt_alpha * clean_latent) / sqrt_one_minus_alpha
    for step, noisy_latent in zip(chain.steps, chain.noisy_latents, strict=True):
        step_index = torch.full((1,), step, dtype=torch.long)
        expected = (
            extract_schedule_value(net.sqrt_alphas_cumprod, step_index, clean_latent.shape) * clean_latent
            + extract_schedule_value(net.sqrt_one_minus_alphas_cumprod, step_index, clean_latent.shape) * noise
        )
        torch.testing.assert_close(noisy_latent, expected, atol=1e-4, rtol=0)

    if plot_dir is not None:
        suffix = "all_steps" if n_sampling_steps is None else f"{n_sampling_steps}_steps"
        plot_reverse_chain_errors(chain, clean_latent).savefig(
            plot_dir / f"0.1.1_oracle_reverse_chain_errors_{suffix}.png"
        )
        save_reverse_chain_animation(chain, clean_latent, plot_dir / f"0.1.1_oracle_reverse_chain_{suffix}.gif")


def test_oracle_denoiser_with_fresh_noise_recovers_clean_latent() -> None:
    """Stochastic DDIM (eta = 1, ancestral DDPM) with a perfect denoiser must still end at the clean latent.

    With fresh noise each step the intermediate states no longer follow one fixed noise, but the
    predicted clean latent must stay exact and the chain must end at it.
    """
    torch.manual_seed(0)
    clean_latent = build_moving_blob_latent(n_steps=3, height=32, width=32)
    net = build_oracle_diffusion_net(clean_latent, n_diffusion_steps=200)
    input_latents = torch.randn(1, 1, 2, *clean_latent.shape[-2:])

    chain = run_reverse_chain(
        DDIMSampler(net, n_sampling_steps=50, eta=1.0), input_latents, output_shape=tuple(clean_latent.shape)
    )

    torch.testing.assert_close(chain.final_latent, clean_latent, atol=1e-4, rtol=0)
    for predicted_clean_latent in chain.predicted_clean_latents:
        torch.testing.assert_close(predicted_clean_latent, clean_latent, atol=1e-4, rtol=0)


@pytest.mark.parametrize("n_sampling_steps", [0, 201])
def test_ddim_sampler_rejects_invalid_number_of_steps(n_sampling_steps: int) -> None:
    """DDIMSampler should reject step counts outside 1..n_diffusion_steps."""
    net = build_oracle_diffusion_net(build_moving_blob_latent(n_steps=1), n_diffusion_steps=200)
    with pytest.raises(ValueError, match="n_sampling_steps"):
        DDIMSampler(net, n_sampling_steps=n_sampling_steps)


def test_denoiser_warns_once_when_context_time_differs() -> None:
    """DenoiserUNet should warn (once) when it resizes a context with a different time length."""
    denoiser = DenoiserUNet(latent_channels=1, condition_channels=4, hidden_channels=4, num_blocks=1)
    noisy = torch.randn(1, 1, 3, 4, 4)
    context = torch.randn(1, 4, 2, 4, 4)
    diffusion_step_index = torch.zeros(1, dtype=torch.long)

    messages: list[str] = []
    handler_id = logger.add(messages.append, level="WARNING", format="{message}")
    try:
        with torch.no_grad():
            denoiser(noisy, diffusion_step_index, context)
            denoiser(noisy, diffusion_step_index, context)
    finally:
        logger.remove(handler_id)

    resize_warnings = [m for m in messages if "conditioning context has 2 time steps" in m]
    assert len(resize_warnings) == 1


def test_diffusion_model_improves_loss_on_generated_latents() -> None:
    """Diffusion model should reduce noise-prediction loss on generated latents."""
    torch.manual_seed(7)
    batch_size = 8
    latent_channels = 1
    input_steps = 2
    forecast_steps = 3
    height = 4
    width = 4
    diffusion_net = _build_diffusion_net(latent_channels=latent_channels, hidden_channels=8, n_diffusion_steps=1)
    optimizer = torch.optim.Adam(diffusion_net.parameters(), lr=5e-3)

    input_latents = torch.randn(batch_size, latent_channels, input_steps, height, width)
    target_base = input_latents.mean(dim=2, keepdim=True)
    target_latents = target_base.repeat(1, 1, forecast_steps, 1, 1)
    target_latents = target_latents + 0.05 * torch.randn_like(target_latents)

    def compute_loss() -> torch.Tensor:
        diffusion_step_index = torch.randint(
            0, diffusion_net.n_diffusion_steps, (target_latents.shape[0],), device=target_latents.device
        )
        noise = torch.randn_like(target_latents)
        noised_target = diffusion_net.q_sample(target_latents, diffusion_step_index=diffusion_step_index, noise=noise)
        predicted_noise = diffusion_net(noised_target, diffusion_step_index, input_latents)
        return torch.nn.functional.mse_loss(predicted_noise, noise)

    torch.manual_seed(42)
    with torch.no_grad():
        initial_loss = compute_loss().item()

    for _ in range(80):
        optimizer.zero_grad(set_to_none=True)
        loss = compute_loss()
        loss.backward()
        optimizer.step()

    torch.manual_seed(42)
    with torch.no_grad():
        final_loss = compute_loss().item()

    assert final_loss < initial_loss
