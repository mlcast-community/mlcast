from types import SimpleNamespace

import pytest
from loguru import logger

from mlcast.config import set_variables, training_experiment, use_unet, validate_config
from mlcast.data.source_data_datasets import SourceDataIndexedDataset


def test_contract_1_input_channels() -> None:
    """Verify Contract 1: Network input_channels == len(dataset_factory.standard_names)."""
    cfg = training_experiment.as_buildable()
    # Break Contract 1
    cfg.pl_module.network.input_channels = 2
    cfg.data.dataset_factory.standard_names = ["rainfall_rate"]

    with pytest.raises(ValueError, match="Contract 1 violated:"):
        validate_config(cfg)


def test_contract_2_spatial_divisibility() -> None:
    """Verify Contract 2: Dataset width must be divisible by 2 \\*\\* network.num_blocks."""
    cfg = training_experiment.as_buildable()
    # Break Contract 2
    cfg.data.dataset_factory.width = 250
    cfg.pl_module.network.num_blocks = 4

    with pytest.raises(ValueError, match="Contract 2 violated:"):
        validate_config(cfg)


def test_contract_1_and_2_warn_when_network_lacks_attrs() -> None:
    """Verify Contracts 1 and 2 warn when the network lacks required attrs."""
    cfg = training_experiment.as_buildable()
    cfg.pl_module.network = SimpleNamespace()

    messages: list[str] = []

    def capture(message: object) -> None:
        messages.append(message.record["message"])

    sink_id = logger.add(capture)
    try:
        validate_config(cfg)
    finally:
        logger.remove(sink_id)

    assert any("can't ensure network input_channels" in message for message in messages)
    assert any("can't ensure dataset width is compatible" in message for message in messages)


def test_contract_3_probabilistic_loss() -> None:
    """Verify Contract 3: Ensemble models require CRPS or AFCRPS."""
    cfg = training_experiment.as_buildable()
    # Break Contract 3
    cfg.pl_module.ensemble_size = 5
    cfg.pl_module.loss_class = "mse"

    with pytest.raises(ValueError, match="Contract 3 violated:"):
        validate_config(cfg)


def test_contract_4_masking_sync() -> None:
    """Verify Contract 4: Dataset return_mask must match model masked_loss."""
    cfg = training_experiment.as_buildable()
    # Break Contract 4
    cfg.data.dataset_factory.return_mask = True
    cfg.pl_module.masked_loss = False

    with pytest.raises(ValueError, match="Contract 4 violated:"):
        validate_config(cfg)


def test_dataset_forecast_steps_guard() -> None:
    """Verify that dataset raises ValueError when input_steps=0."""
    with pytest.raises(ValueError, match="input_steps"):
        SourceDataIndexedDataset(
            zarr_path="dummy.zarr",
            index_path="dummy.csv",
            standard_names=["rainfall_rate"],
            input_steps=0,
            forecast_steps=5,
        )


def test_unet_rejects_input_window_override() -> None:
    cfg = training_experiment.as_buildable()
    use_unet(cfg)
    cfg.data.dataset_factory.input_steps += 1
    with pytest.raises(ValueError, match="input_steps"):
        validate_config(cfg)


def test_unet_variable_override() -> None:
    cfg = training_experiment.as_buildable()
    use_unet(cfg, ensemble_size=4)
    set_variables(cfg, ["rainfall_flux", "equivalent_reflectivity_factor"])
    with pytest.raises(ValueError, match="exactly one dataset variable"):
        validate_config(cfg)
    use_unet(cfg)
    assert cfg.pl_module.network.input_channels == 2
    assert cfg.pl_module.loss_params is None
    validate_config(cfg)


def test_unet_rejects_inconsistent_ensemble_size() -> None:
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
def test_unet_temporal_loss_needs_two_frames(loss_class: str) -> None:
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
def test_unet_rejects_invalid_temporal_weight(value: float) -> None:
    cfg = training_experiment.as_buildable()
    with pytest.raises(ValueError, match="temporal_lambda"):
        use_unet(cfg, ensemble_size=4, temporal_lambda=value)
    use_unet(cfg, ensemble_size=4)
    cfg.pl_module.loss_params = {"temporal_lambda": value}
    with pytest.raises(ValueError, match="temporal_lambda"):
        validate_config(cfg)
