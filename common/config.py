"""Load a package's config.yaml into frozen dataclasses, rejecting unknown or missing keys."""

import dataclasses
import os
import types
import typing
from pathlib import Path
from typing import Any, TypeVar

import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]
MACHINE_FILE = REPO_ROOT / "machine.yaml"
STEPS_VARIABLE = "IRIS_STEPS"

ConfigT = TypeVar("ConfigT")


class ConfigError(ValueError):
    """A config file does not match its dataclass."""


@dataclasses.dataclass(frozen=True)
class RunSettings:
    """The fields every package config starts with."""

    run_name: str
    runs_root: Path
    seed: int
    steps: tuple[str, ...]


def load_config(config_file: Path, config_type: type[ConfigT]) -> ConfigT:
    """Read config_file, apply this machine's overrides and the IRIS_STEPS variable, and build config_type from it."""
    package = config_file.parent.name
    raw = _merged(_read_yaml(config_file), _machine_overrides(package))
    raw = _merged(raw, _steps_override(package))
    return _build(config_type, raw, config_type.__name__)


def config_to_dict(config: Any) -> dict[str, Any]:
    """Plain-data view of a config (paths as strings, tuples as lists), for saving beside a run."""
    return _plain(config)


def _read_yaml(file: Path) -> dict[str, Any]:
    content = yaml.safe_load(file.read_text())
    if not isinstance(content, dict):
        raise ConfigError(f"{file}: expected a mapping at the top level")
    return content


def _merged(base: dict[str, Any], overrides: dict[str, Any]) -> dict[str, Any]:
    """base with overrides applied; a mapping on both sides is merged key by key, anything else is replaced."""
    merged = dict(base)
    for key, value in overrides.items():
        merged[key] = _merged(base[key], value) if isinstance(value, dict) and isinstance(base.get(key), dict) else value
    return merged


def _machine_overrides(package: str) -> dict[str, Any]:
    """machine.yaml holds what differs per computer: runs_root for all packages, plus one section per package."""
    if not MACHINE_FILE.exists():
        return {}
    machine = _read_yaml(MACHINE_FILE)
    stray = [key for key, value in machine.items() if key != "runs_root" and not isinstance(value, dict)]
    if stray:
        raise ConfigError(f"{MACHINE_FILE}: unknown keys {stray}; use runs_root or a section per package")
    shared = {"runs_root": machine["runs_root"]} if "runs_root" in machine else {}
    return {**shared, **machine.get(package, {})}


def _steps_override(package: str) -> dict[str, Any]:
    """IRIS_STEPS=<package>:<step>,<step> replaces `steps` of that one package for a single run, so config.yaml is not edited per stage."""
    name, _, steps = os.environ.get(STEPS_VARIABLE, "").partition(":")
    return {"steps": steps.split(",")} if name == package and steps else {}


def _build(target: Any, value: Any, where: str) -> Any:
    origin = typing.get_origin(target)
    if dataclasses.is_dataclass(target):
        return _build_dataclass(target, value, where)
    if origin in (typing.Union, types.UnionType):
        return _build_optional(typing.get_args(target), value, where)
    if origin is tuple:
        return _build_tuple(typing.get_args(target)[0], value, where)
    if origin is dict:
        return _build_dict(typing.get_args(target)[1], value, where)
    return _build_scalar(target, value, where)


def _build_dataclass(cls: type, value: Any, where: str) -> Any:
    if not isinstance(value, dict):
        raise ConfigError(f"{where}: expected a mapping, got {value!r}")
    fields = {field.name: field for field in dataclasses.fields(cls)}
    unknown = sorted(str(key) for key in value.keys() - fields.keys())
    if unknown:
        raise ConfigError(f"{where}: unknown keys {unknown}")
    hints = typing.get_type_hints(cls)
    built = {}
    for name, field in fields.items():
        if name in value:
            built[name] = _build(hints[name], value[name], f"{where}.{name}")
        elif field.default is dataclasses.MISSING and field.default_factory is dataclasses.MISSING:
            raise ConfigError(f"{where}: missing key {name!r}")
    return cls(**built)


def _build_optional(options: tuple, value: Any, where: str) -> Any:
    """Only `X | None` unions are supported."""
    if value is None and type(None) in options:
        return None
    (inner,) = [option for option in options if option is not type(None)]
    return _build(inner, value, where)


def _build_tuple(item_type: Any, value: Any, where: str) -> tuple:
    """Only `tuple[X, ...]` is supported; YAML lists become tuples."""
    if not isinstance(value, list):
        raise ConfigError(f"{where}: expected a list, got {value!r}")
    return tuple(_build(item_type, item, f"{where}[{index}]") for index, item in enumerate(value))


def _build_dict(value_type: Any, value: Any, where: str) -> dict[str, Any]:
    if not isinstance(value, dict):
        raise ConfigError(f"{where}: expected a mapping, got {value!r}")
    return {str(key): _build(value_type, item, f"{where}.{key}") for key, item in value.items()}


def _build_scalar(target: type, value: Any, where: str) -> Any:
    if target is Path and isinstance(value, str):
        return _absolute(Path(value))
    if target is float and isinstance(value, int) and not isinstance(value, bool):
        return float(value)
    if isinstance(value, target) and not (target is int and isinstance(value, bool)):
        return value
    raise ConfigError(f"{where}: expected {target.__name__}, got {value!r}")


def _absolute(path: Path) -> Path:
    """Relative paths are resolved from the repository root."""
    path = path.expanduser()
    return path if path.is_absolute() else REPO_ROOT / path


def _plain(value: Any) -> Any:
    if dataclasses.is_dataclass(value):
        return {field.name: _plain(getattr(value, field.name)) for field in dataclasses.fields(value)}
    if isinstance(value, (tuple, list)):
        return [_plain(item) for item in value]
    if isinstance(value, dict):
        return {key: _plain(item) for key, item in value.items()}
    return str(value) if isinstance(value, Path) else value
