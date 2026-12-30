import pytest

from mlcast.config import set_variables, toggle_masking, training_experiment, use_unet, validate_config
from mlcast.losses import AFCRPS, CRPS, build_loss
from mlcast.models.unet import UNetModel


def test_fiddler_set_variables():
    """Verify set_variables syncs dataset variables and network input_channels."""
    cfg = training_experiment.as_buildable()

    # Apply fiddler
    set_variables(cfg, ["rainfall_rate", "rainfall_flux"])

    # Check sync
    assert cfg.data.dataset_factory.standard_names == ["rainfall_rate", "rainfall_flux"]
    assert cfg.pl_module.network.input_channels == 2


def test_fiddler_toggle_masking():
    """Verify toggle_masking syncs dataset mask return and module masked_loss."""
    cfg = training_experiment.as_buildable()

    # Disable masking
    toggle_masking(cfg, False)
    assert cfg.data.dataset_factory.return_mask is False
    assert cfg.pl_module.masked_loss is False

    # Enable masking
    toggle_masking(cfg, True)
    assert cfg.data.dataset_factory.return_mask is True
    assert cfg.pl_module.masked_loss is True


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


def test_use_unet_rejects_invalid_ensemble_settings() -> None:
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


def test_use_unet_rejects_multivariable_ensemble() -> None:
    cfg = training_experiment.as_buildable()
    cfg.data.dataset_factory.standard_names = ["rainfall_flux", "equivalent_reflectivity_factor"]

    with pytest.raises(ValueError, match="exactly one dataset variable"):
        use_unet(cfg, ensemble_size=4)
