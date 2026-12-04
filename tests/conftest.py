import os
from pathlib import Path

import pytest
import xarray as xr

PLOT_DIR_ENV_VAR = "MLCAST_TEST_PLOT_DIR"


def pytest_addoption(parser: pytest.Parser) -> None:
    """Add the ``--plot-dir`` option for writing diagnostic plots from tests.

    Parameters
    ----------
    parser : pytest.Parser
        The pytest command-line parser.
    """
    parser.addoption(
        "--plot-dir",
        default=None,
        help=(
            "Directory to write diagnostic plots and animations to. "
            f"Can also be set with the {PLOT_DIR_ENV_VAR} environment variable. "
            "Without it, tests skip plotting."
        ),
    )


@pytest.fixture(scope="session")
def plot_dir(request: pytest.FixtureRequest) -> Path | None:
    """Return the directory for diagnostic plots, or ``None`` to skip plotting.

    Parameters
    ----------
    request : pytest.FixtureRequest
        The pytest request, used to read the ``--plot-dir`` option.

    Returns
    -------
    Path or None
        The (created) plot directory, or ``None`` if plotting is disabled.
    """
    value = request.config.getoption("--plot-dir") or os.environ.get(PLOT_DIR_ENV_VAR)
    if not value:
        return None
    path = Path(value)
    path.mkdir(parents=True, exist_ok=True)
    return path


@pytest.fixture(scope="session")
def fp_test_dataset() -> Path:
    """Download and cache the Italian DPC dataset, returning the local zarr path.

    Returns the path rather than an open dataset so that each test (and each
    dataloader worker) can open the store independently, avoiding shared-state
    issues across processes.
    """
    cache_path = Path(".pytest_cache/italian_dataset_v0.1.0_100t.zarr")

    if not cache_path.exists():
        url = "s3://mlcast-source-datasets/IT-DPC-SRI/v0.1.0/italian-radar-dpc-sri.zarr/"
        storage_options = {
            "anon": True,
            "client_kwargs": {
                "endpoint_url": "https://object-store.os-api.cci2.ecmwf.int",
                "verify": False,
            },
            "config_kwargs": {"signature_version": "s3v4"},
        }

        print(f"\nDownloading dataset to local cache at {cache_path}...")
        ds = xr.open_zarr(url, storage_options=storage_options)

        # Restrict to the first 100 timesteps to ensure random sampling stays within a cached bound
        ds = ds.isel(time=slice(0, 100))

        # Clear encoding to avoid Zarr 3 codec conflicts when writing
        for v in ds.variables:
            ds[v].encoding.clear()

        ds.to_zarr(cache_path, zarr_format=2)
        print("Download and cache complete.")

    return cache_path
