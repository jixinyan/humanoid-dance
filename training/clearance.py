"""Clearance barrier between a robot's own body parts, for SuperMimic's world-model rollouts.

The idea and the constants come from MimicNow (arXiv 2612.39768, eq. 4). MimicNow learns a distance network; every
collision shape used here is a capsule or a sphere, so the distance can be computed exactly and differentiated.

    cost = 0.1 * h(leg distance, 5 cm) + 0.01 * sum over other body pairs of h(distance, 1 cm)
    h(d, margin) = clip(1 - d / margin, 0, 3)
"""

from __future__ import annotations

import mujoco
import numpy as np
import torch
from mjlab.utils.forward_kinematics import ForwardKinematics

LEG_WORDS = ("hip", "knee", "ankle", "foot", "shank", "thigh")
LEG_MARGIN, LEG_WEIGHT = 0.05, 0.1
BODY_MARGIN, BODY_WEIGHT = 0.01, 0.01


def capsule_distance(p0, u, r0, q0, v, r1):
    """Surface distance of two capsules with core segments p0 + s u and q0 + t v, where s and t run from 0 to 1."""
    w = p0 - q0
    a, e, b = (u * u).sum(-1) + 1e-9, (v * v).sum(-1) + 1e-9, (u * v).sum(-1)
    c, f = (u * w).sum(-1), (v * w).sum(-1)
    s = ((b * f - c * e) / (a * e - b * b + 1e-7)).clamp(0, 1)
    t = ((b * s + f) / e).clamp(0, 1)
    s = ((b * t - c) / a).clamp(0, 1)
    gap = w + s.unsqueeze(-1) * u - t.unsqueeze(-1) * v
    return ((gap * gap).sum(-1) + 1e-10).sqrt() - r0 - r1


def side_of(name: str) -> str | None:
    name = name.lower()
    return next((s for s in ("left", "right") if name.startswith(s) or name.endswith(s)), None)


def on_opposite_legs(a: str, b: str) -> bool:
    is_leg = all(any(w in n.lower() for w in LEG_WORDS) for n in (a, b))
    return is_leg and {side_of(a), side_of(b)} == {"left", "right"}


class Clearance:
    def __init__(self, model: mujoco.MjModel, body_ids, joint_q_adr, device):
        robot = {int(b) for b in body_ids}
        geoms = [
            g
            for g in range(model.ngeom)
            if int(model.geom_bodyid[g]) in robot and model.geom(g).name.endswith("_collision")
        ]
        capsule, sphere = int(mujoco.mjtGeom.mjGEOM_CAPSULE), int(mujoco.mjtGeom.mjGEOM_SPHERE)
        if not {int(model.geom_type[g]) for g in geoms} <= {capsule, sphere}:
            raise ValueError("the clearance barrier supports only capsules and spheres")

        # Forward kinematics of the bodies that carry shapes, root first.
        body_of = [int(model.geom_bodyid[g]) for g in geoms]
        root = int(body_ids[0])
        used = [root] + sorted(set(body_of) - {root})
        row = {int(b): i for i, b in enumerate(body_ids)}
        self.fk = ForwardKinematics(model, body_ids, joint_q_adr, torch.tensor([row[b] for b in used]), device=device)

        # Capsule cores in body coordinates; a sphere is a capsule of length zero.
        starts, ends, radii = [], [], []
        for g in geoms:
            rotation = np.zeros(9)
            mujoco.mju_quat2Mat(rotation, model.geom_quat[g])
            half = model.geom_size[g][1] if model.geom_type[g] == capsule else 0.0
            axis = rotation.reshape(3, 3)[:, 2] * half
            starts.append(model.geom_pos[g] - axis)
            ends.append(model.geom_pos[g] + axis)
            radii.append(model.geom_size[g][0])

        legs, others = self._pairs(model, geoms, body_of)
        self.num_leg_pairs, self.num_body_pairs = len(legs), len(others)
        pairs = legs + [p for group in others for p in group]

        # For each remaining pair of bodies only its closest pair of shapes counts: a padded index table.
        width, first, table = max(map(len, others)), len(legs), []
        for group in others:
            table.append([first + min(i, len(group) - 1) for i in range(width)])
            first += len(group)

        def tensor(x, dtype=torch.float32):
            return torch.as_tensor(np.array(x), dtype=dtype, device=device)

        self.table = tensor(table, torch.long)
        self.first, self.second = (tensor([p[k] for p in pairs], torch.long) for k in (0, 1))
        self.body_row = tensor([used.index(b) for b in body_of], torch.long)
        self.starts, self.ends, self.radii = tensor(starts), tensor(ends), tensor(radii)

    @staticmethod
    def _pairs(model, geoms, body_of):
        """Shape pairs that must stay apart: opposite legs, and all other bodies more than three joints apart."""

        def ancestors(body):
            chain = [body]
            for _ in range(3):
                chain.append(int(model.body_parentid[chain[-1]]))
            return chain

        name = [model.body(b).name.split("/")[-1] for b in body_of]
        excluded = {tuple(sorted((int(s) >> 16, int(s) & 0xFFFF))) for s in model.exclude_signature}
        legs, others = [], {}
        for i in range(len(geoms)):
            for j in range(i + 1, len(geoms)):
                a, b = body_of[i], body_of[j]
                key = tuple(sorted((a, b)))
                if a in ancestors(b) or b in ancestors(a) or key in excluded:
                    continue
                if on_opposite_legs(name[i], name[j]):
                    legs.append((i, j))
                else:
                    others.setdefault(key, []).append((i, j))
        return legs, list(others.values())

    def distances(self, joint_pos: torch.Tensor):
        """Smallest leg-to-leg distance (...,) and the distance of every other body pair (..., P)."""
        zero = joint_pos.new_zeros(*joint_pos.shape[:-1], 3)
        upright = torch.cat([torch.ones_like(zero[..., :1]), zero], -1)
        pos, quat, _, _ = self.fk(zero, upright, joint_pos, zero, zero, torch.zeros_like(joint_pos))
        pos, quat = pos.index_select(-2, self.body_row), quat.index_select(-2, self.body_row)
        w, xyz = quat[..., :1], quat[..., 1:]

        def to_world(v):
            v = v.expand_as(xyz)
            t = 2 * torch.linalg.cross(xyz, v)
            return pos + v + w * t + torch.linalg.cross(xyz, t)

        start = to_world(self.starts)
        core = to_world(self.ends) - start
        i, j = self.first, self.second
        d = capsule_distance(
      start.index_select(-2, i), core.index_select(-2, i), self.radii[i],
      start.index_select(-2, j), core.index_select(-2, j), self.radii[j],
    )  # fmt: skip
        return d[..., : self.num_leg_pairs].amin(-1), d[..., self.table].amin(-1)

    def __call__(self, joint_pos: torch.Tensor) -> torch.Tensor:
        legs, others = self.distances(joint_pos)

        def h(d, margin):
            return (1 - d / margin).clamp(0, 3)

        return LEG_WEIGHT * h(legs, LEG_MARGIN) + BODY_WEIGHT * h(others, BODY_MARGIN).sum(-1)
