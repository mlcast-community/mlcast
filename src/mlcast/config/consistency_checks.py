"""Cross-parameter validation constraints for Fiddle configurations.

Consistency checks are predicate functions that raise ``ValueError`` when
two or more config parameters that must stay in sync have drifted apart.
Unlike fiddlers (which *mutate* a config to enforce a policy), consistency
checks are *read-only* — they inspect the config and signal problems early,
before ``fdl.build()`` is called and before any heavyweight objects are
instantiated.

Call ``validate_config(cfg)`` explicitly after all fiddlers have been
applied and before handing the config off to the training orchestrator.
"""

import math

import fiddle as fdl
from loguru import logger

from ..models.unet import StochasticUNetModel, UNetModel


def validate_config(cfg: fdl.Config) -> None:
    """Validate cross-system constraints on a Fiddle configuration before training.

    Parameters
    ----------
    cfg : fdl.Config
        Fiddle configuration.

    Raises
    ------
    ValueError
        If any configuration contract is violated.
    """
    dataset_factory = cfg.data.dataset_factory
    network = cfg.pl_module.network
    pl_module = cfg.pl_module

    # Contract 1: Network input_channels == len(dataset_factory.standard_names)
    # If the network does not expose input_channels, emit a warning because
    # this contract cannot be checked.
    num_vars = len(dataset_factory.standard_names)
    try:
        net_input_channels = network.input_channels
    except AttributeError:
        logger.warning(
            "Warning: can't ensure network input_channels matches the number of dataset variables, "
            "because network {} doesn't expose 'input_channels'.",
            network.__class__.__name__,
        )
        net_input_channels = None
    if net_input_channels is not None and net_input_channels != num_vars:
        raise ValueError(
            f"Contract 1 violated: network input_channels ({net_input_channels}) "
            f"must equal the number of standard_names ({num_vars})."
        )

    # Contract 2: Dataset width must be divisible by 2 ** network.num_blocks
    # If the network does not expose num_blocks, emit a warning because this
    # contract cannot be checked.
    try:
        num_blocks = network.num_blocks
    except AttributeError:
        logger.warning(
            "Warning: can't ensure dataset width is compatible with the network downsampling factor, "
            "because network {} doesn't expose 'num_blocks'.",
            network.__class__.__name__,
        )
        num_blocks = None
    if num_blocks is not None:
        width = getattr(dataset_factory, "width", 256)
        divisor = 2**num_blocks
        if width % divisor != 0:
            raise ValueError(
                f"Contract 2 violated: Dataset width ({width}) must be divisible by "
                f"2 ** network.num_blocks ({divisor})."
            )

    # Contract 3: Ensemble models require CRPS or AFCRPS
    if pl_module.ensemble_size > 1:
        if str(pl_module.loss_class).lower() not in ["crps", "afcrps"]:
            raise ValueError(
                f"Contract 3 violated: Ensemble models (ensemble_size={pl_module.ensemble_size}) "
                f"require 'crps' or 'afcrps' loss, got '{pl_module.loss_class}'."
            )

    # Contract 4: Dataset return_mask must match model masked_loss
    if bool(dataset_factory.return_mask) != bool(pl_module.masked_loss):
        raise ValueError(
            f"Contract 4 violated: dataset_factory.return_mask ({dataset_factory.return_mask}) "
            f"must match pl_module.masked_loss ({pl_module.masked_loss})."
        )

    # Contract 5: The U-Net stacks a fixed number of frames in its first convolution.
    network_cls = fdl.get_callable(network) if isinstance(network, fdl.Buildable) else None
    if network_cls in (UNetModel, StochasticUNetModel) and network.input_steps != dataset_factory.input_steps:
        raise ValueError(
            f"U-Net input_steps ({network.input_steps}) must match dataset input_steps "
            f"({dataset_factory.input_steps}). Set the dataset window before selecting the U-Net."
        )

    # Later flags can override the settings chosen by a fiddler.
    if network_cls is UNetModel:
        if pl_module.ensemble_size != 1:
            raise ValueError("Deterministic U-Net training requires ensemble_size=1.")
        # CRPS treats the channel axis as members. For a deterministic model these are variables.
        loss = str(pl_module.loss_class).lower()
        if loss == "afcrps" or (loss == "crps" and num_vars > 1):
            raise ValueError("Select the ensemble with use_stochastic_unet for afCRPS or ensemble CRPS.")
    elif network_cls is StochasticUNetModel:
        temporal_lambda = (pl_module.loss_params or {}).get("temporal_lambda", 0)
        validate_unet_ensemble(num_vars, pl_module.ensemble_size, temporal_lambda)
        if temporal_lambda > 0 and dataset_factory.forecast_steps < 2:
            raise ValueError("A positive temporal_lambda requires at least two forecast steps.")


def validate_unet_ensemble(num_vars: int, ensemble_size: int, temporal_lambda: float) -> None:
    """Check the U-Net ensemble settings shared by the fiddler and final config."""
    if num_vars != 1:
        raise ValueError("U-Net ensembles require exactly one dataset variable.")
    if ensemble_size < 2:
        raise ValueError("U-Net ensemble training requires ensemble_size >= 2.")
    if not math.isfinite(temporal_lambda) or temporal_lambda < 0:
        raise ValueError("temporal_lambda must be finite and non-negative.")
