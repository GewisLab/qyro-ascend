"""Unified RobotSpec contract shared by Q1, T1, and future QyroTech embodiments."""

from __future__ import annotations

import dataclasses


@dataclasses.dataclass(frozen=True)
class RobotSpec:
    id: str
    name: str
    dof: int | None  # Explicit None prevents accidentally reusing another robot's DoF
    num_links: int | None
    obs_dim: int | None
    action_dim: int | None
    physics_dt_s: float
    decimation: int
    form_factors: tuple[str, ...]
    urdf_repo: str
    sdk_repo: str
    asset_env_vars: tuple[str, ...]
    mode_transition_contract_required: bool = False
    default_golden_dimensions: tuple[str, ...] = (
        "D1_op_isolated",
        "D2_short_update",
        "D3_physics_multi_regime",
        "D4_cross_motion_ood",
        "D5_export_and_sim2sim",
        "D6_invariants_and_faults",
    )
    known_drift_watch: tuple[str, ...] = ()

    @property
    def is_dimension_locked(self) -> bool:
        return all(x is not None for x in (self.dof, self.obs_dim, self.action_dim))
