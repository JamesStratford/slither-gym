"""Expose every TrainConfig field as a `--section.field` command-line override."""

import argparse
from dataclasses import fields, replace

from slither_gym.config import TrainConfig


def add_config_arguments(parser: argparse.ArgumentParser) -> None:
    defaults = TrainConfig()
    for section in fields(defaults):
        group = parser.add_argument_group(section.name)
        for option in fields(getattr(defaults, section.name)):
            default = getattr(getattr(defaults, section.name), option.name)
            flag = f"--{section.name}.{option.name}"
            if isinstance(default, bool):
                group.add_argument(flag, type=_parse_bool, default=None, metavar="BOOL", help=f"default {default}")
            elif isinstance(default, tuple):
                group.add_argument(flag, type=float, nargs=len(default), default=None, help=f"default {default}")
            else:
                group.add_argument(flag, type=type(default), default=None, help=f"default {default}")


def apply_config_arguments(args: argparse.Namespace, config: TrainConfig) -> TrainConfig:
    """Return a copy of `config` with every explicitly passed override applied."""
    sections = {}
    for section in fields(config):
        current = getattr(config, section.name)
        overrides = {}
        for option in fields(current):
            value = getattr(args, f"{section.name}.{option.name}", None)
            if value is not None:
                overrides[option.name] = tuple(value) if isinstance(value, list) else value
        sections[section.name] = replace(current, **overrides)
    return TrainConfig(**sections)


def _parse_bool(text: str) -> bool:
    lowered = text.lower()
    if lowered in ("1", "true", "yes", "on"):
        return True
    if lowered in ("0", "false", "no", "off"):
        return False
    raise argparse.ArgumentTypeError(f"expected a boolean, got {text!r}")
