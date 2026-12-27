"""Registry for QyroTech embodiment plugins."""

from __future__ import annotations

from .base import RobotSpec
from .q1 import Q1_SPEC
from .t1 import T1_SPEC

_REGISTRY: dict[str, RobotSpec] = {
    Q1_SPEC.id: Q1_SPEC,
    T1_SPEC.id: T1_SPEC,
}


def register_embodiment(spec: RobotSpec) -> None:
    _REGISTRY[spec.id] = spec


def get_embodiment(embodiment_id: str) -> RobotSpec:
    if embodiment_id not in _REGISTRY:
        raise KeyError(f"Unknown embodiment {embodiment_id!r}. Available: {sorted(_REGISTRY)}")
    return _REGISTRY[embodiment_id]


def list_embodiments() -> list[RobotSpec]:
    return [_REGISTRY[k] for k in sorted(_REGISTRY)]
