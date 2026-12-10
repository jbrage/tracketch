"""Package-level configuration helpers."""

import copy
from functools import lru_cache

import yaml
from pathlib import Path


def load_config(cfg_name: str, folder_name: str = "config") -> dict:
    """Load a YAML configuration file from the package ``config/`` directory.

    Each file is parsed once per process (the radial dose model asks for its configuration
    on every call, thousands of times per dose map) and every call returns its own copy.

    Parameters
    ----------
    cfg_name : str
        Filename, e.g. ``"cfg_libamtrack.yaml"``.
    folder_name : str
        Subdirectory inside the package root (default ``"config"``).

    Returns
    -------
    dict
        Parsed YAML content.

    Raises
    ------
    FileNotFoundError
        If the config file does not exist.
    """
    return copy.deepcopy(_parse_config(cfg_name, folder_name))


def read_config(cfg_name: str, folder_name: str = "config") -> dict:
    """The parsed YAML file itself, shared between callers, for code that only reads it.

    load_config's copy costs more than the radial dose it configures, which is evaluated once
    per energy of a dose map.  The caller must not modify the result.
    """
    return _parse_config(cfg_name, folder_name)


@lru_cache(maxsize=None)
def _parse_config(cfg_name: str, folder_name: str) -> dict:
    cfg_path = get_project_root() / folder_name / cfg_name

    if not cfg_path.exists():
        raise FileNotFoundError(
            f"Config file not found: {cfg_path}. Expected in 'tracketch/config/*.yaml'."
        )

    with open(cfg_path, "r") as f:
        config = yaml.safe_load(f)
    return config


def get_project_root() -> Path:
    """Return the path to the ``tracketch/`` package directory."""
    return Path(__file__).parent
