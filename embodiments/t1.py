"""Qyro T1 embodiment specification (wheel-legged humanoid / quadruped transformable).

Dimensions stay explicitly None until pinned T1 V3.0 URDF/MJCF is parsed, so Q1's
22-DoF / 119-obs contract is NEVER silently reused for T1.
"""

from __future__ import annotations

from .base import RobotSpec

T1_SPEC = RobotSpec(
    id="t1",
    name="Qyro T1 (Wheel-Legged Humanoid / Quadruped Transformable)",
    dof=None,
    num_links=None,
    obs_dim=None,
    action_dim=None,
    physics_dt_s=0.002,
    decimation=10,
    form_factors=("wheel_legged_humanoid", "quadruped"),
    urdf_repo="QyroTech/qyro-t1-urdf",
    sdk_repo="QyroTech/qyro-t1-sdk",
    asset_env_vars=("T1_XML", "T1_MOTION"),
    mode_transition_contract_required=True,
    known_drift_watch=(
        "Pin T1 V3.0 URDF/MJCF SHA and mode-switching safety limits before training.",
    ),
)
