"""
Configuration loader for the TFG project.

Resolves paths relative to the project root (detected via pyproject.toml),
making it independent of where scripts are invoked from.
"""
import yaml
from pathlib import Path


def _find_project_root() -> Path:
    """
    Walk up from this file's location until we find pyproject.toml.
    This gives us a reliable project root regardless of the caller's cwd.
    """
    current = Path(__file__).resolve()
    for parent in current.parents:
        if (parent / "pyproject.toml").exists():
            return parent
    raise RuntimeError(
        "Could not find project root (no pyproject.toml found in any parent directory)."
    )


PROJECT_ROOT = _find_project_root()


def load_config(config_path: str) -> dict:
    """
    Load a YAML config file and resolve all data paths to absolute paths
    rooted at the project root.

    Parameters
    ----------
    config_path : str
        Path to the YAML config, relative to the project root.
        Example: "configs/training/attention_unet3d_baseline.yaml"

    Returns
    -------
    dict
        Parsed config dictionary with absolute paths under config["data"].
    """
    abs_config_path = PROJECT_ROOT / config_path

    with open(abs_config_path, "r") as f:
        config = yaml.safe_load(f)

    # Resolve all string values under config["data"] as paths from project root
    if "data" in config:
        for key, value in config["data"].items():
            if isinstance(value, str):
                config["data"][key] = str(PROJECT_ROOT / value)

    return config


def read_config(config_path: str) -> dict:
    """
    Read a YAML config file as-is, without any path resolution.

    Parameters
    ----------
    config_path : str
        Absolute or relative path to the YAML config file.

    Returns
    -------
    dict
    """
    with open(config_path, "r") as f:
        return yaml.safe_load(f)
