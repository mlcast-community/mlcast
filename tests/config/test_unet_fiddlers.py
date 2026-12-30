"""Fiddle graph integration tests for the U-Net architectures."""

import pytest

from mlcast.config import set_variables, training_experiment, use_unet, validate_config
from mlcast.losses import AFCRPS, CRPS, build_loss
from mlcast.models.unet import UNetModel


def test_use_unet_sets_deterministic_loss_and_network() -> None:
    cfg = training_experiment.as_buildable()
    use_unet(cfg, base_channels=8, num_blocks=2)

    assert cfg.pl_module.network.__fn_or_cls__ is UNetModel
    assert cfg.pl_module.network.input_steps == cfg.data.dataset_factory.input_steps
    assert cfg.pl_module.network.input_channels == len(cfg.data.dataset_factory.standard_names)
    assert cfg.pl_module.network.noise_channels == 0
    assert cfg.pl_module.ensemble_size == 1
    assert cfg.pl_module.loss_class == "mse"
    assert cfg.pl_module.loss_params is None
    validate_config(cfg)


def test_invalid_ensemble_settings() -> None:
    cfg = training_experiment.as_buildable()
    with pytest.raises(ValueError, match="ensemble_size"):
        use_unet(cfg, ensemble_size=0)
    with pytest.raises(ValueError, match="noise channel"):
        use_unet(cfg, ensemble_size=2, noise_channels=0)


def test_use_unet_sets_crps_and_ensemble() -> None:
    cfg = training_experiment.as_buildable()
    use_unet(cfg, ensemble_size=4)

    assert cfg.pl_module.network.__fn_or_cls__ is UNetModel
    assert cfg.pl_module.network.noise_channels == 4
    assert cfg.pl_module.ensemble_size == 4
    assert cfg.pl_module.loss_class == "crps"
    assert cfg.pl_module.loss_params == {"temporal_lambda": 0.01}
    validate_config(cfg)


@pytest.mark.parametrize("loss_class", ["crps", "afcrps"])
def test_stochastic_unet_builds_masked_loss(loss_class: str) -> None:
    """A loss override keeps the temporal term and uses the built-in afCRPS alpha."""
    cfg = training_experiment.as_buildable()
    use_unet(cfg, ensemble_size=4)
    module = cfg.pl_module
    module.loss_class = loss_class
    validate_config(cfg)
    loss = build_loss(module.loss_class, module.loss_params, module.masked_loss).elementwise_loss
    assert loss.temporal_lambda == 0.01
    if loss_class == "afcrps":
        assert isinstance(loss, AFCRPS)
        assert loss.alpha == 0.95
    else:
        assert isinstance(loss, CRPS)


def test_stochastic_fiddler_rejects_multivariable_crps() -> None:
    cfg = training_experiment.as_buildable()
    cfg.data.dataset_factory.standard_names = ["rainfall_flux", "equivalent_reflectivity_factor"]

    with pytest.raises(ValueError, match="exactly one dataset variable"):
        use_unet(cfg, ensemble_size=4)


def test_late_window_override_is_rejected() -> None:
    cfg = training_experiment.as_buildable()
    use_unet(cfg)
    cfg.data.dataset_factory.input_steps += 1
    with pytest.raises(ValueError, match="input_steps"):
        validate_config(cfg)


def test_late_variables_override() -> None:
    cfg = training_experiment.as_buildable()
    use_unet(cfg, ensemble_size=4)
    set_variables(cfg, ["rainfall_flux", "equivalent_reflectivity_factor"])
    with pytest.raises(ValueError, match="exactly one dataset variable"):
        validate_config(cfg)
    use_unet(cfg)
    assert cfg.pl_module.network.input_channels == 2
    assert cfg.pl_module.loss_params is None
    validate_config(cfg)


def test_late_ensemble_override() -> None:
    cfg = training_experiment.as_buildable()
    use_unet(cfg, ensemble_size=4)
    cfg.pl_module.ensemble_size = 1
    with pytest.raises(ValueError, match="ensemble_size"):
        validate_config(cfg)
    use_unet(cfg)
    cfg.pl_module.loss_class = "crps"
    cfg.pl_module.ensemble_size = 4
    with pytest.raises(ValueError, match="ensemble_size"):
        validate_config(cfg)


@pytest.mark.parametrize("loss_class", ["crps", "afcrps"])
def test_deterministic_unet_rejects_ensemble_loss(loss_class: str) -> None:
    cfg = training_experiment.as_buildable()
    if loss_class == "crps":
        set_variables(cfg, ["rainfall_flux", "equivalent_reflectivity_factor"])
    use_unet(cfg)
    cfg.pl_module.loss_class = loss_class
    with pytest.raises(ValueError, match="use_unet"):
        validate_config(cfg)


@pytest.mark.parametrize("loss_class", ["crps", "afcrps"])
def test_temporal_loss_needs_two_frames(loss_class: str) -> None:
    cfg = training_experiment.as_buildable()
    cfg.data.dataset_factory.forecast_steps = 1
    use_unet(cfg, ensemble_size=4)
    cfg.pl_module.loss_class = loss_class
    with pytest.raises(ValueError, match="temporal_lambda"):
        validate_config(cfg)
    use_unet(cfg, ensemble_size=4, temporal_lambda=0.0)
    cfg.pl_module.loss_class = loss_class
    validate_config(cfg)


@pytest.mark.parametrize("value", [-0.1, float("nan"), float("inf")])
def test_invalid_temporal_weight(value: float) -> None:
    cfg = training_experiment.as_buildable()
    with pytest.raises(ValueError, match="temporal_lambda"):
        use_unet(cfg, ensemble_size=4, temporal_lambda=value)
    use_unet(cfg, ensemble_size=4)
    cfg.pl_module.loss_params = {"temporal_lambda": value}
    with pytest.raises(ValueError, match="temporal_lambda"):
        validate_config(cfg)
