import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import xarray as xr
from fiddle._src.experimental.yaml_serialization import dump_yaml

from mlcast.config import load_yaml_config, training_experiment, validate_config
from mlcast.config.fiddlers import use_random_sampler
from mlcast.models import UNetModel


def test_cli_train_command(fp_test_dataset: Path, tmp_path: Path) -> None:
    """Test that the end-to-end training pipeline works via the CLI.

    This ensures that the dynamically generated configs, semantic mutators
    (like `use_random_sampler`), and overridden standard names all play
    nicely together under the `fast_dev_run` flag.
    """
    cmd = [
        sys.executable,
        "-m",
        "mlcast",
        "train",
        "--config",
        "fiddler:use_random_sampler",
        "--config",
        f"set:data.dataset_factory.zarr_path='{fp_test_dataset.absolute()}'",
        "--config",
        "set:data.dataset_factory.standard_names=['rainfall_flux']",
        "--config",
        "set:data.splits={'time': {'train': 0.4, 'val': 0.3, 'test': 0.3}}",
        "--config",
        "set:trainer.fast_dev_run=True",
        "--config",
        "set:data.batch_size=1",
        "--config",
        "set:data.num_workers=0",
        "--config",
        f"set:trainer.default_root_dir='{tmp_path}'",
    ]

    result = subprocess.run(cmd, capture_output=True, text=True)

    # Print stdout and stderr to help debug if the test fails
    print("STDOUT:", result.stdout)
    print("STDERR:", result.stderr)

    assert result.returncode == 0, f"CLI training failed. Stderr: {result.stderr}"


def test_cli_train_from_yaml_config(fp_test_dataset: Path, tmp_path: Path) -> None:
    """Test that training works when a pre-saved YAML config is passed via --config.

    Builds the base config in-process, applies all fast-dev overrides (including
    the dataset path) before dumping to YAML, so the subprocess call needs no
    additional --config flags. This exercises the pure load-from-YAML path.
    """
    cfg = training_experiment.as_buildable()
    # Switch to random sampler (no CSV required) and use the correct variable name
    use_random_sampler(cfg)
    cfg.data.dataset_factory.standard_names = ["rainfall_flux"]
    cfg.data.dataset_factory.zarr_path = str(fp_test_dataset.absolute())
    cfg.data.splits = {"time": {"train": 0.4, "val": 0.3, "test": 0.3}}
    cfg.trainer.fast_dev_run = True
    cfg.data.batch_size = 1
    cfg.data.num_workers = 0
    cfg.trainer.default_root_dir = str(tmp_path)

    config_path = tmp_path / "config.yaml"
    config_path.write_text(dump_yaml(cfg))

    cmd = [sys.executable, "-m", "mlcast", "train", "--config", str(config_path)]
    result = subprocess.run(cmd, capture_output=True, text=True)

    print("STDOUT:", result.stdout)
    print("STDERR:", result.stderr)

    assert result.returncode == 0, f"CLI training from YAML config failed.\nStderr: {result.stderr}"


@pytest.mark.parametrize(
    "members, loss_class",
    [(1, "mse"), (4, "crps"), (4, "afcrps")],
)
def test_unet_cli(tmp_path: Path, members: int, loss_class: str) -> None:
    """Run one train, validation and test batch without a remote dataset."""
    store = tmp_path / "rain.zarr"
    index = tmp_path / "index.parquet"
    rain = np.random.default_rng(42).gamma(1, 2, (120, 16, 16)).astype(np.float32)
    rain[0, 0, 0] = np.nan
    ds = xr.Dataset(
        {"rain": (("time", "y", "x"), rain, {"standard_name": "rainfall_rate", "units": "mm/h"})},
        coords={"time": pd.date_range("2020-01-01", periods=120, freq="5min"), "y": range(16), "x": range(16)},
    )
    ds.to_zarr(store, zarr_format=2)
    # One 24-frame window inside each split. Retain the single evaluation candidate.
    pd.DataFrame({"t": [0, 48, 84], "x": 0, "y": 0, "mean": 2.0}).to_parquet(index, index=False)
    overrides = [
        f"set:data.dataset_factory.zarr_path={str(store)!r}",
        f"set:data.dataset_factory.index_path={str(index)!r}",
        "set:data.splits={'time': {'train': 0.4, 'val': 0.3, 'test': 0.3}}",
        "set:data.eval_selector.keep_fraction=1.0",
        "fiddler:set_variables(standard_names=['rainfall_rate'])",
        "set:data.dataset_factory.input_steps=4",
        "set:data.dataset_factory.forecast_steps=20",
        "set:data.dataset_factory.width=16",
        "set:data.dataset_factory.height=16",
        f"fiddler:use_unet(base_channels=4,num_blocks=2,ensemble_size={members})",
        "set:data.batch_size=1",
        "set:data.num_workers=0",
        "set:trainer.accelerator='cpu'",
        "set:trainer.fast_dev_run=True",
        f"set:trainer.default_root_dir={str(tmp_path)!r}",
    ]
    if loss_class == "afcrps":
        overrides.append("set:pl_module.loss_class='afcrps'")
    cmd = [sys.executable, "-m", "mlcast", "train"]
    for override in overrides:
        cmd.extend(["--config", override])
    result = subprocess.run(cmd, capture_output=True, text=True, timeout=180)
    assert result.returncode == 0, result.stdout + result.stderr
    cfg = load_yaml_config(tmp_path / "config.yaml")
    validate_config(cfg)
    assert cfg.pl_module.network.__fn_or_cls__ is UNetModel
    assert cfg.pl_module.ensemble_size == members
    assert cfg.pl_module.network.noise_channels == (0 if members == 1 else 4)
    assert cfg.pl_module.network.input_steps == 4
    assert cfg.pl_module.loss_class == loss_class
    assert cfg.pl_module.loss_params == (None if loss_class == "mse" else {"temporal_lambda": 0.01})
    assert cfg.data.dataset_factory.forecast_steps == 20
