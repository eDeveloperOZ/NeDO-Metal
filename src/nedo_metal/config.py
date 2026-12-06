"""Locate bundled data and read example settings in editable and wheel installs."""

from dataclasses import dataclass
from pathlib import Path

import yaml


def data_file(relative):
    package = Path(__file__).resolve().parent
    bundled = package / "data" / relative
    if bundled.is_file():
        return bundled
    return package.parents[1] / relative


@dataclass(frozen=True)
class Example:
    grid_size: int
    steps: int
    iterations: int


def read_example(path=None):
    path = Path(path) if path else data_file("examples/configs/hanging-cloth.yaml")
    scene = yaml.safe_load(path.read_text())
    if scene["scene"] != "hanging-cloth":
        raise ValueError(f"Unknown scene {scene['scene']!r}")
    defaults = yaml.safe_load((path.parent / scene["base_config"]).read_text())
    solver = {**defaults["solver"], **scene.get("solver", {})}
    example = Example(scene["grid_size"], scene["steps"], solver["iterations"])
    for key, minimum in [("grid_size", 2), ("steps", 1), ("iterations", 1)]:
        value = getattr(example, key)
        if type(value) is not int or value < minimum:
            raise ValueError(f"{key} must be an integer >= {minimum}")
    return example
