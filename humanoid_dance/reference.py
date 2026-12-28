"""Turn retargeted motion into a reference a real body could follow.

One camera cannot tell how far a dancer leans towards it, so a retargeted motion often leans in a way that no robot
could hold. Two passes repair that and leave the dance itself alone:

  balance   lean the body about the feet until the centre of pressure, computed from the centre-of-mass acceleration,
            lies under the planted feet; planted soles are laid flat with the ankle joints
  ground    lift or lower the robot so that the lowest foot touches the floor, except while it is in the air

    python -m humanoid_dance.reference unitree_h2 dance.csv dance.npz --fps 30
"""

import argparse

import mujoco
import numpy as np
from scipy.interpolate import CubicSpline
from scipy.ndimage import gaussian_filter1d
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation

from .motion import from_retargeter_csv
from .robots import model_path

GRAVITY = 9.81
SIDES = ("left", "right")
MARGIN = 0.02  # m the sole extends beyond the centres of its contact capsules
UP = np.array([0.0, 0.0, 1.0])


class Kinematics:
    """Poses the robot and reads off its centre of mass and feet. The dancer faces -y, so y is depth."""

    def __init__(self, robot):
        self.model = mujoco.MjModel.from_xml_path(str(model_path(robot)))
        self.data = mujoco.MjData(self.model)
        m = self.model
        geoms = range(m.ngeom)
        self.soles = [[g for g in geoms if f"{s}_foot" in m.geom(g).name] for s in SIDES]
        self.feet = [m.geom_bodyid[s[0]] for s in self.soles]
        joints = [m.joint(j) for j in range(1, m.njnt)]
        self.ankles = [[j for j in joints if s in j.name.lower() and "ankle" in j.name.lower()] for s in SIDES]
        self.joint_names = [j.name for j in joints]

    def pose(self, root_pos, root_quat, joint_pos):
        self.data.qpos[:3], self.data.qpos[3:7], self.data.qpos[7:] = root_pos, root_quat, joint_pos
        mujoco.mj_kinematics(self.model, self.data)
        mujoco.mj_comPos(self.model, self.data)

    def scan(self, motion):
        """Centre of mass (T, 3), sole capsules (T, 2, K, 3) and foot orientation (T, 2, 3, 3) over the clip."""
        com, soles, frames = [], [], []
        for t in range(len(motion)):
            self.pose(motion.root_pos_w[t], motion.root_quat_w[t], motion.joint_pos[t])
            com.append(self.data.subtree_com[0].copy())
            soles.append([self.data.geom_xpos[s].copy() for s in self.soles])
            frames.append([self.data.xmat[f].reshape(3, 3).copy() for f in self.feet])
        return np.array(com), np.array(soles), np.array(frames)

    def lowest_point(self, motion):
        """Height of the lowest point of the soles in every frame."""
        m, d, out = self.model, self.data, []
        capsules = [g for s in self.soles for g in s]
        for t in range(len(motion)):
            self.pose(motion.root_pos_w[t], motion.root_quat_w[t], motion.joint_pos[t])
            axis_z = np.abs(d.geom_xmat[capsules][:, 8])
            radius, half_length = m.geom_size[capsules, 0], m.geom_size[capsules, 1]
            out.append((d.geom_xpos[capsules, 2] - axis_z * half_length - radius).min())
        return np.array(out)


def planted_feet(soles, fps):
    """(T, 2) mask: a foot is planted when it is slow and low. At least one foot always is."""
    centre = soles.mean(2)
    speed = np.linalg.norm(np.gradient(centre, 1 / fps, axis=0), axis=2)
    height = centre[..., 2]
    lowest = height.min(1, keepdims=True)
    planted = (speed < 0.3) & (height < lowest + 0.035)
    none = ~planted.any(1)
    planted[none] = height[none] <= lowest[none] + 0.02
    return planted


def pivot_point(soles, planted, fps):
    """The point on the floor about which the body leans: the middle of the planted feet, smoothed."""
    centre = soles.mean(2)
    weight = planted / planted.sum(1, keepdims=True)
    path = np.column_stack(
        [(centre[..., 0] * weight).sum(1), (centre[..., 1] * weight).sum(1), soles[..., 2].min((1, 2))]
    )
    return gaussian_filter1d(path, 0.1 * fps, axis=0, mode="nearest")


def pressure_in_depth(com, soles, planted, fps, lean=0.0):
    """Centre of pressure along y if the body leans by `lean` rad, and the near and far edge of the support."""
    pivot = pivot_point(soles, planted, fps)
    height = com[:, 2] - pivot[:, 2]
    y = pivot[:, 1] + np.cos(lean) * (com[:, 1] - pivot[:, 1]) + np.sin(lean) * height
    acceleration = np.gradient(np.gradient(gaussian_filter1d(y, 0.06 * fps, mode="nearest"), 1 / fps), 1 / fps)
    acceleration[:4], acceleration[-4:] = acceleration[4], acceleration[-5]
    near = np.where(planted, soles[..., 1].min(2) - MARGIN, 9).min(1)
    far = np.where(planted, soles[..., 1].max(2) + MARGIN, -9).max(1)
    return y - acceleration * height / GRAVITY, near, far


def outside(pressure, near, far):
    """How far the centre of pressure lies outside the support (m)."""
    return np.maximum(np.maximum(near - pressure, pressure - far), 0.0)


def find_lean(com, soles, planted, fps, stiffness):
    """Lean angle over time: a slow spline that keeps the centre of pressure in the middle half of the support."""
    frames = len(com)
    knots = np.linspace(0, frames - 1, max(5, int(frames / fps / 0.16) + 1))
    curve = lambda k: CubicSpline(knots, k)(np.arange(frames))

    def cost(k):
        pressure, near, far = pressure_in_depth(com, soles, planted, fps, curve(k))
        excess = np.maximum(np.abs(pressure - (near + far) / 2) - 0.25 * (far - near), 0)
        return np.concatenate(
            [
                np.tanh(excess / 0.2) * 20 / np.sqrt(frames),  # saturates, so a jump does not bend the whole clip
                np.diff(k) * stiffness,
                (k - k.mean()) * 0.5,
                [k.mean() * 0.15],
            ]
        )

    constant = least_squares(lambda c: cost(np.full(len(knots), c[0])), [0.0]).x[0]
    return np.clip(curve(least_squares(cost, np.full(len(knots), constant), max_nfev=60).x), -0.4, 0.7)


def turn_ankles(kin, side, goal, root_pos, root_quat, joint_pos, iterations=6):
    """Move one foot to orientation `goal` with its ankle joints only (damped least squares)."""
    m, d, ankles = kin.model, kin.data, kin.ankles[side]
    dofs = [j.dofadr[0] for j in ankles]
    for _ in range(iterations):
        kin.pose(root_pos, root_quat, joint_pos)
        jacobian = np.zeros((3, m.nv))
        mujoco.mj_jacBody(m, d, None, jacobian, kin.feet[side])
        jacobian = jacobian[:, dofs]
        error = Rotation.from_matrix(goal @ d.xmat[kin.feet[side]].reshape(3, 3).T).as_rotvec()
        step = np.linalg.solve(jacobian.T @ jacobian + 1e-4 * np.eye(len(ankles)), jacobian.T @ error)
        for joint, change in zip(ankles, step):
            i = joint.qposadr[0] - 7
            joint_pos[i] = np.clip(joint_pos[i] + change, joint.range[0] + 0.02, joint.range[1] - 0.02)


def balance(kin, motion, stiffness=1.5):
    """Lean the body until it could stand on its planted feet. Returns the new motion and a one-line report."""
    fps = motion.fps
    com, soles, frames = kin.scan(motion)
    planted = planted_feet(soles, fps)
    before = outside(*pressure_in_depth(com, soles, planted, fps))
    lean = find_lean(com, soles, planted, fps, stiffness)
    pivot = pivot_point(soles, planted, fps)
    flat = gaussian_filter1d(planted.astype(float), 0.06 * fps, axis=0, mode="nearest")

    root_pos, root_quat, joint_pos = motion.root_pos_w.copy(), motion.root_quat_w.copy(), motion.joint_pos.copy()
    for t in range(len(motion)):
        tilt = Rotation.from_rotvec([-lean[t], 0, 0])
        root_pos[t] = pivot[t] + tilt.apply(root_pos[t] - pivot[t])
        root_quat[t] = (tilt * Rotation.from_quat(root_quat[t][[1, 2, 3, 0]])).as_quat()[[3, 0, 1, 2]]
        for side in range(2):  # the feet keep their own orientation, flat on the floor while planted
            normal = frames[t, side][:, 2]
            axis = np.cross(normal, UP)
            angle = np.arcsin(np.clip(np.linalg.norm(axis), 0, 1)) * min(1, flat[t, side])
            level = Rotation.from_rotvec(axis / (np.linalg.norm(axis) + 1e-9) * angle)
            goal = (level * Rotation.from_matrix(frames[t, side])).as_matrix()
            turn_ankles(kin, side, goal, root_pos[t], root_quat[t], joint_pos[t])

    result = motion.with_poses(root_pos, root_quat, joint_pos)
    com, soles, _ = kin.scan(result)
    after = outside(*pressure_in_depth(com, soles, planted_feet(soles, fps), fps))
    return result, (
        f"balance: leaned {np.degrees(lean.mean()):.1f} deg on average, centre of pressure outside the feet "
        f"{100 * before.mean():.1f} -> {100 * after.mean():.1f} cm"
    )


def ground(kin, motion, airborne=0.06):
    """Put the lowest foot on the floor; frames more than `airborne` metres up are jumps and keep their height."""
    low = kin.lowest_point(motion)
    base = np.median(low)
    in_air = low - base > airborne
    lift = gaussian_filter1d(-np.where(in_air, base, low), 0.04 * motion.fps, mode="nearest")
    result = motion.with_poses(root_pos=motion.root_pos_w + lift[:, None] * UP)
    low = 100 * kin.lowest_point(result)
    return result, f"ground: lowest point {low.min():.1f}..{low.max():.1f} cm, {in_air.sum()} frames in the air"


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("robot")
    p.add_argument("csv", help="robot motion written by SOMA Retargeter")
    p.add_argument("out", help="motion file for training and simulation (.npz, 50 Hz)")
    p.add_argument("--fps", type=float, default=30.0, help="frame rate of the CSV")
    args = p.parse_args()

    kin = Kinematics(args.robot)
    motion = from_retargeter_csv(args.csv, args.fps, joint_order=kin.joint_names)
    motion, note = balance(kin, motion)
    print(note)
    motion, note = ground(kin, motion)
    print(note)
    motion.save(args.out)
    print(f"{args.out}: {len(motion)} frames, {motion.duration:.2f} s, {len(motion.joint_names)} joints")


if __name__ == "__main__":
    main()
