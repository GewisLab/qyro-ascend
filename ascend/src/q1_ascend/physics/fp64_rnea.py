"""FP64 eager NPU Newton-Euler recursion for tree rigid-body topologies."""

from __future__ import annotations

import weakref

import torch

from .topology import JOINT_FREE, JOINT_HINGE, JOINT_SLIDE, Q1Topology

_CACHE: dict[tuple[int, str], tuple[weakref.ReferenceType, dict[str, torch.Tensor]]] = {}


def _cross(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    return torch.stack(
        (
            a[..., 1] * b[..., 2] - a[..., 2] * b[..., 1],
            a[..., 2] * b[..., 0] - a[..., 0] * b[..., 2],
            a[..., 0] * b[..., 1] - a[..., 1] * b[..., 0],
        ),
        dim=-1,
    )


def _quat_mul(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    aw, ax, ay, az = a.unbind(-1)
    bw, bx, by, bz = b.unbind(-1)
    return torch.stack(
        (
            aw * bw - ax * bx - ay * by - az * bz,
            aw * bx + ax * bw + ay * bz - az * by,
            aw * by - ax * bz + ay * bw + az * bx,
            aw * bz + ax * by - ay * bx + az * bw,
        ),
        dim=-1,
    )


def _quat_apply(q: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
    if q.ndim == v.ndim - 1:
        q = q.unsqueeze(-2)
    qw = q[..., 0:1]
    qv = q[..., 1:4]
    t = 2.0 * _cross(qv, v)
    return v + qw * t + _cross(qv, t)


def _normalize(q: torch.Tensor) -> torch.Tensor:
    return q / torch.sqrt((q * q).sum(-1, keepdim=True))


def _conjugate(q: torch.Tensor) -> torch.Tensor:
    return torch.stack((q[..., 0], -q[..., 1], -q[..., 2], -q[..., 3]), dim=-1)


def _constants(topology: Q1Topology, device: torch.device) -> dict[str, torch.Tensor]:
    key = (id(topology), str(device))
    cached = _CACHE.get(key)
    if cached is not None and cached[0]() is topology:
        return cached[1]
    values = {
        name: torch.as_tensor(value, dtype=torch.float64, device=device)
        for name, value in (
            ("body_pos", topology.body_pos),
            ("body_quat", topology.body_quat),
            ("joint_anchors", topology.joint_anchors),
            ("joint_axes", topology.joint_axes),
            ("body_mass", topology.body_mass),
            ("body_inertia", topology.body_inertia),
            ("body_ipos", topology.body_ipos),
            ("body_iquat", topology.body_iquat),
            ("dof_armature", topology.dof_armature),
        )
    }
    values["gravity"] = torch.tensor([0.0, 0.0, 9.81], dtype=torch.float64, device=device)

    def cleanup(_ref, key=key):
        _CACHE.pop(key, None)

    _CACHE[key] = (weakref.ref(topology, cleanup), values)
    return values


def _dimensions(topology: Q1Topology) -> tuple[int, int]:
    """Derive generalized dimensions from the topology, not a robot name."""
    widths = {JOINT_FREE: 7, JOINT_HINGE: 1, JOINT_SLIDE: 1}
    addresses = [
        address + widths[joint_type]
        for joint_type, address in zip(topology.joint_types, topology.qpos_addresses)
        if joint_type in widths
    ]
    if not addresses or any(address < 0 for address in addresses):
        raise ValueError("topology has invalid joint qpos addresses")
    return max(addresses), len(topology.dof_armature)


def _validate(qpos: torch.Tensor, qvel: torch.Tensor, topology: Q1Topology) -> int:
    nq, nv = _dimensions(topology)
    if not isinstance(qpos, torch.Tensor) or not qpos.is_npu or qpos.dtype != torch.float64:
        raise ValueError("qpos 必须为 FP64 NPU tensor")
    if qpos.ndim != 2 or qpos.shape[1] != nq or qpos.shape[0] == 0 or not qpos.is_contiguous():
        raise ValueError(f"qpos 必须为非空连续 (N,{nq}) FP64 NPU tensor")
    if not isinstance(qvel, torch.Tensor) or not qvel.is_npu or qvel.dtype != torch.float64:
        raise ValueError("qvel 必须为 FP64 NPU tensor")
    if qvel.shape != (qpos.shape[0], nv) or not qvel.is_contiguous() or qvel.device != qpos.device:
        raise ValueError(f"qvel 必须为同设备连续 (N,{nv}) FP64 NPU tensor")
    if not topology.parents or topology.parents[0] != -1:
        raise ValueError("FP64 RNEA requires a rooted body topology")
    return qpos.shape[0]


def _fk(qpos: torch.Tensor, topology: Q1Topology, constants: dict[str, torch.Tensor]) -> torch.Tensor:
    nenv = qpos.shape[0]
    identity = torch.tensor([1.0, 0.0, 0.0, 0.0], dtype=qpos.dtype, device=qpos.device)
    poses = []
    for body, parent in enumerate(topology.parents):
        if parent < 0:
            parent_pos = torch.zeros((nenv, 3), dtype=qpos.dtype, device=qpos.device)
            parent_quat = identity.expand(nenv, -1)
        else:
            parent_pos = poses[parent][:, :3]
            parent_quat = poses[parent][:, 3:]
        pos = parent_pos + _quat_apply(parent_quat, constants["body_pos"][body])
        quat = _normalize(_quat_mul(parent_quat, constants["body_quat"][body]))
        joint_type = topology.joint_types[body]
        address = topology.qpos_addresses[body]
        if joint_type == 1:
            pos = qpos[:, address : address + 3]
            quat = _normalize(qpos[:, address + 3 : address + 7])
        elif joint_type == 2:
            pos = pos + _quat_apply(quat, constants["joint_anchors"][body])
            half = 0.5 * qpos[:, address : address + 1]
            axis_quat = torch.cat(
                (torch.cos(half), constants["joint_axes"][body] * torch.sin(half)), dim=-1
            )
            quat = _normalize(_quat_mul(quat, axis_quat))
        elif joint_type == 3:
            pos = pos + _quat_apply(
                quat, constants["joint_axes"][body] * qpos[:, address : address + 1]
            )
        poses.append(torch.cat((pos, quat), dim=-1))
    return torch.stack(poses, dim=1)


def _inertia_mul(
    quat: torch.Tensor,
    body_iquat: torch.Tensor,
    inertia: torch.Tensor,
    vector: torch.Tensor,
) -> torch.Tensor:
    local = _quat_apply(_conjugate(quat), vector)
    local = _quat_apply(_conjugate(body_iquat), local)
    local = local * inertia
    local = _quat_apply(body_iquat, local)
    return _quat_apply(quat, local)


def fk_fp64_npu(qpos: torch.Tensor, topology: Q1Topology) -> torch.Tensor:
    """Return FP64 body-origin poses [N,num_bodies,7] on NPU."""
    if not isinstance(qpos, torch.Tensor):
        raise TypeError("qpos 必须为 FP64 NPU tensor")
    nv = _dimensions(topology)[1]
    _validate(qpos, torch.zeros((qpos.shape[0], nv), dtype=torch.float64, device=qpos.device), topology)
    return _fk(qpos, topology, _constants(topology, qpos.device))


def rnea_fp64_npu(
    qpos: torch.Tensor,
    qvel: torch.Tensor,
    qacc: torch.Tensor,
    topology: Q1Topology,
) -> torch.Tensor:
    """Return M(q)qacc + C(q,qvel) + gravity for qacc [N,nv,B]."""
    nenv = _validate(qpos, qvel, topology)
    nv = _dimensions(topology)[1]
    if (
        not isinstance(qacc, torch.Tensor)
        or not qacc.is_npu
        or qacc.dtype != torch.float64
        or qacc.device != qpos.device
        or qacc.ndim != 3
        or qacc.shape[:2] != (nenv, nv)
        or not qacc.is_contiguous()
    ):
        raise ValueError(f"qacc 必须为同设备连续 (N,{nv},B) FP64 NPU tensor")
    basis = qacc.shape[2]
    constants = _constants(topology, qpos.device)
    poses = _fk(qpos, topology, constants)
    qvel_e = qvel[:, None, :].expand(nenv, basis, nv)
    omega, velocity, alpha, acceleration, forces, moments = [], [], [], [], [], []
    for body, parent in enumerate(topology.parents):
        pos = poses[:, body, :3]
        quat = poses[:, body, 3:]
        joint_type = topology.joint_types[body]
        dof = topology.dof_addresses[body]
        if parent < 0:
            body_omega = _quat_apply(quat[:, None], qvel_e[:, :, 3:6])
            body_velocity = qvel_e[:, :, :3]
            body_alpha = _quat_apply(quat[:, None], qacc[:, 3:6, :].transpose(1, 2))
            body_acceleration = qacc[:, :3, :].transpose(1, 2)
        else:
            parent_omega = omega[parent]
            parent_velocity = velocity[parent]
            parent_alpha = alpha[parent]
            parent_acceleration = acceleration[parent]
            offset = pos - poses[:, parent, :3]
            if joint_type == 0:
                body_omega = parent_omega
                body_velocity = parent_velocity + _cross(parent_omega, offset[:, None])
                body_alpha = parent_alpha
                body_acceleration = (
                    parent_acceleration
                    + _cross(parent_alpha, offset[:, None])
                    + _cross(parent_omega, _cross(parent_omega, offset[:, None]))
                )
            else:
                axis = _quat_apply(quat[:, None], constants["joint_axes"][body])
                qd = qvel_e[:, :, dof : dof + 1]
                qdd = qacc[:, dof : dof + 1, :].transpose(1, 2)
                if joint_type == 2:
                    anchor = _quat_apply(quat[:, None], constants["joint_anchors"][body])
                    joint_offset = offset[:, None] + anchor
                    lever = -anchor
                    joint_omega = axis * qd
                    joint_alpha = axis * qdd
                    body_omega = parent_omega + joint_omega
                    body_velocity = (
                        parent_velocity
                        + _cross(parent_omega, joint_offset)
                        + _cross(joint_omega, lever)
                    )
                    body_alpha = parent_alpha + joint_alpha + _cross(parent_omega, joint_omega)
                    body_acceleration = (
                        parent_acceleration
                        + _cross(parent_alpha, joint_offset)
                        + _cross(parent_omega, _cross(parent_omega, joint_offset))
                        + _cross(joint_alpha, lever)
                        + _cross(joint_omega, _cross(joint_omega, lever))
                        + 2.0 * _cross(parent_omega, _cross(joint_omega, lever))
                    )
                else:
                    body_omega = parent_omega
                    body_velocity = parent_velocity + _cross(parent_omega, offset[:, None]) + axis * qd
                    body_alpha = parent_alpha
                    body_acceleration = (
                        parent_acceleration
                        + _cross(parent_alpha, offset[:, None])
                        + _cross(parent_omega, _cross(parent_omega, offset[:, None]))
                        + axis * qdd
                        + 2.0 * _cross(parent_omega, axis * qd)
                    )
        omega.append(body_omega)
        velocity.append(body_velocity)
        alpha.append(body_alpha)
        acceleration.append(body_acceleration)
        com = _quat_apply(quat[:, None], constants["body_ipos"][body])
        force = constants["body_mass"][body] * (
            body_acceleration
            + _cross(body_alpha, com)
            + _cross(body_omega, _cross(body_omega, com))
            + constants["gravity"]
        )
        moment = (
            _inertia_mul(quat[:, None], constants["body_iquat"][body], constants["body_inertia"][body], body_alpha)
            + _cross(
                body_omega,
                _inertia_mul(quat[:, None], constants["body_iquat"][body], constants["body_inertia"][body], body_omega),
            )
            + _cross(com, force)
        )
        forces.append(force)
        moments.append(moment)

    for body in range(topology.num_bodies - 1, -1, -1):
        parent = topology.parents[body]
        if parent >= 0:
            offset = (poses[:, body, :3] - poses[:, parent, :3])[:, None]
            forces[parent] = forces[parent] + forces[body]
            moments[parent] = moments[parent] + moments[body] + _cross(offset, forces[body])

    out = torch.zeros((nenv, nv, basis), dtype=qpos.dtype, device=qpos.device)
    for body in range(topology.num_bodies):
        joint_type = topology.joint_types[body]
        dof = topology.dof_addresses[body]
        if joint_type == 1:
            offset = (poses[:, body, :3] - poses[:, 0, :3])[:, None]
            out[:, :3] += forces[body].permute(0, 2, 1)
            world_moment = moments[body] + _cross(offset, forces[body])
            out[:, 3:6] += _quat_apply(
                _conjugate(poses[:, 0, 3:])[:, None], world_moment
            ).permute(0, 2, 1)
        elif joint_type == 2:
            quat = poses[:, body, 3:][:, None]
            axis = _quat_apply(quat, constants["joint_axes"][body])
            anchor = _quat_apply(quat, constants["joint_anchors"][body])
            lever = -anchor
            linear_projection = torch.sum(_cross(lever, forces[body]) * axis, dim=-1)
            angular_projection = torch.sum(axis * moments[body], dim=-1)
            projected = (linear_projection + angular_projection).unsqueeze(-1)
            out[:, dof : dof + 1] = projected.permute(0, 2, 1)
        elif joint_type == 3:
            axis = _quat_apply(poses[:, body, 3:][:, None], constants["joint_axes"][body])
            out[:, dof : dof + 1] = torch.sum(
                axis * forces[body], dim=-2, keepdim=True
            ).permute(0, 2, 1)
    return out


def mass_matrix_fp64_npu(qpos: torch.Tensor, topology: Q1Topology) -> torch.Tensor:
    if not isinstance(qpos, torch.Tensor):
        raise TypeError("qpos 必须为 FP64 NPU tensor")
    nv = _dimensions(topology)[1]
    nenv = _validate(qpos, torch.zeros((qpos.shape[0], nv), dtype=torch.float64, device=qpos.device), topology)
    basis = torch.eye(nv, dtype=torch.float64)[None].expand(nenv, -1, -1).to(qpos.device)
    zero = torch.zeros((nenv, nv), dtype=torch.float64, device=qpos.device)
    bias = rnea_fp64_npu(qpos, zero, zero[:, :, None], topology)[:, :, 0]
    inertial = rnea_fp64_npu(qpos, zero, basis, topology) - bias[:, :, None]
    return inertial + torch.diag_embed(_constants(topology, qpos.device)["dof_armature"])[None]
