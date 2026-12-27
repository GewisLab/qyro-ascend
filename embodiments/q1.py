"""Qyro Q1 embodiment specification (backward-compatible with ascend/src/q1_ascend)."""

from __future__ import annotations

from .base import RobotSpec

Q1_SPEC = RobotSpec(
    id="q1",
    name="Qyro Q1 (Exploration Edition)",
    dof=22,
    num_links=26,
    obs_dim=119,
    action_dim=22,
    physics_dt_s=0.002,
    decimation=10,
    form_factors=("humanoid",),
    urdf_repo="QyroTech/qyro-q1-urdf",
    sdk_repo="QyroTech/qyro-q1-sdk",
    asset_env_vars=("Q1_XML", "Q1_MOTION"),
    mode_transition_contract_required=False,
    known_drift_watch=(
        "QyroTech/qyro_rl_mjlab#3: armature 0.002 (training) vs 0.004 (sim2sim)",
        "QyroTech/q1-sdk#3: joint limit doc table vs URDF/MJCF mismatch",
    ),
)
