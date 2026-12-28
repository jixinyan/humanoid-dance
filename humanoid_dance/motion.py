"""Reference motions: a robot's root pose and joint angles over time, as SuperMimic's motion loader reads them."""

from dataclasses import dataclass

import numpy as np
from scipy.spatial.transform import Rotation, Slerp

FIELDS = ("joint_pos", "joint_vel", "root_pos_w", "root_quat_w", "root_lin_vel_w", "root_ang_vel_w")


@dataclass
class Motion:
    fps: float
    joint_names: list
    joint_pos: np.ndarray  # (T, J) rad
    joint_vel: np.ndarray
    root_pos_w: np.ndarray  # (T, 3) m
    root_quat_w: np.ndarray  # (T, 4) w, x, y, z
    root_lin_vel_w: np.ndarray
    root_ang_vel_w: np.ndarray

    def __len__(self):
        return len(self.joint_pos)

    @property
    def duration(self):
        return (len(self) - 1) / self.fps

    @classmethod
    def load(cls, path):
        z = np.load(path)
        arrays = {k: z[k].astype(float) for k in FIELDS}
        return cls(fps=float(np.ravel(z["fps"])[0]), joint_names=[str(n) for n in z["joint_names"]], **arrays)

    @classmethod
    def from_poses(cls, fps, joint_names, root_pos, root_quat, joint_pos):
        """Build a motion from poses; velocities are finite differences."""
        dt = 1.0 / fps
        rotation = Rotation.from_quat(root_quat[:, [1, 2, 3, 0]])
        spin = (rotation[2:] * rotation[:-2].inv()).as_rotvec() / (2 * dt)
        return cls(
            fps=fps,
            joint_names=list(joint_names),
            joint_pos=joint_pos,
            joint_vel=np.gradient(joint_pos, dt, axis=0),
            root_pos_w=root_pos,
            root_quat_w=root_quat,
            root_lin_vel_w=np.gradient(root_pos, dt, axis=0),
            root_ang_vel_w=np.concatenate([spin[:1], spin, spin[-1:]]),
        )

    def save(self, path):
        arrays = {k: getattr(self, k).astype(np.float32) for k in FIELDS}
        np.savez_compressed(path, fps=np.array([self.fps]), joint_names=np.array(self.joint_names), **arrays)

    def with_poses(self, root_pos=None, root_quat=None, joint_pos=None):
        """Same motion with some poses replaced and all velocities recomputed."""
        return Motion.from_poses(
            self.fps,
            self.joint_names,
            self.root_pos_w if root_pos is None else root_pos,
            self.root_quat_w if root_quat is None else root_quat,
            self.joint_pos if joint_pos is None else joint_pos,
        )


def from_retargeter_csv(path, fps_in, fps_out=50.0, joint_order=None):
    """SOMA Retargeter CSV (centimetres, XYZ Euler angles in degrees) resampled to the control rate."""
    with open(path) as f:
        names = [n.removesuffix("_dof") for n in f.readline().strip().split(",")[7:]]
    table = np.loadtxt(path, delimiter=",", skiprows=1)
    root_pos = table[:, 1:4] * 0.01
    root_rot = Rotation.from_euler("xyz", table[:, 4:7], degrees=True)
    joints = np.deg2rad(table[:, 7:])
    if joint_order:
        joints = joints[:, [names.index(n) for n in joint_order]]
        names = list(joint_order)

    t_in = np.arange(len(table)) / fps_in
    count = int(np.floor(t_in[-1] * fps_out + 1e-6)) + 1
    t_out = np.minimum(np.arange(count) / fps_out, t_in[-1])
    resample = lambda x: np.stack([np.interp(t_out, t_in, column) for column in x.T], 1)
    quat = Slerp(t_in, root_rot)(t_out).as_quat()[:, [3, 0, 1, 2]]
    return Motion.from_poses(fps_out, names, resample(root_pos), quat, resample(joints))
