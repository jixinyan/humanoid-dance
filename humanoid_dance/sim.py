"""Policies dancing in plain CPU MuJoCo: physics at 200 Hz, one policy step per robot every 20 ms.

Nothing here comes from the training code. A robot is driven only through its joint motors; the reference motion enters
as an input of the policy and is never written into the simulation state after the first frame.
"""

import mujoco
import numpy as np

from . import rotations as rot
from .robots import add_visual_meshes, model_path

GOAL_STRIDE = 5  # goal frames are this many control steps (0.1 s) apart
VISUAL, COLLISION = 2, 3  # geom groups


class Dancer:
    """One robot in the world: its policy, its reference motion and where it stands."""

    def __init__(self, robot, policy, motion, position=(0.0, 0.0), heading=0.0, prefix="", soma_root=None):
        self.robot, self.policy, self.prefix, self.soma_root = robot, policy, prefix, soma_root
        c = self.controller = policy.controller
        self.joints = c["joints"]
        self.motion_length, self.fps = len(motion), motion.fps

        order = [motion.joint_names.index(n) for n in self.joints]
        self.ref_joint_pos, self.ref_joint_vel = motion.joint_pos[:, order], motion.joint_vel[:, order]
        start = np.array([*motion.root_pos_w[0, :2], 0.0])
        turn = rot.about_z(heading)
        self.ref_root_pos = rot.rotate(turn, motion.root_pos_w - start) + [*position, 0.0]
        self.ref_root_quat = rot.multiply(np.broadcast_to(turn, motion.root_quat_w.shape), motion.root_quat_w)
        self.ref_root_vel = rot.rotate(turn, motion.root_lin_vel_w)
        self.ref_root_spin = rot.rotate(turn, motion.root_ang_vel_w)

        self.goal_frames = policy.goal_size // (2 * len(self.joints) + 9)
        self.action_offset, self.action_scale = np.array(c["action_offset"]), np.array(c["action_scale"])
        self.last_action = np.zeros(len(c["action_joints"]))

    def spec(self):
        """The robot's MuJoCo model with the motors and contact settings used in training."""
        spec = mujoco.MjSpec.from_file(str(model_path(self.robot)))
        contact = {g["name"]: g for g in self.controller["geoms"]}
        for g in spec.geoms:
            c = contact[g.name]
            g.condim, g.priority, g.margin = c["condim"], c["priority"], c["margin"]
            g.friction, g.solref, g.solimp = c["friction"], c["solref"], c["solimp"]
            g.group = COLLISION
        passive = {j["name"]: j for j in self.controller["joint"]}
        for j in spec.joints:
            if j.name in passive:
                p = passive[j.name]
                j.armature, j.frictionloss = p["armature"], p["friction"]
                j.damping = [p["damping"], 0, 0] if np.ndim(j.damping) else p["damping"]
        for a in self.controller["actuators"]:
            motor = spec.add_actuator(name=a["joint"], target=a["joint"], trntype=mujoco.mjtTrn.mjTRN_JOINT)
            motor.gaintype, motor.biastype = mujoco.mjtGain.mjGAIN_FIXED, mujoco.mjtBias.mjBIAS_AFFINE
            motor.gainprm[:3], motor.biasprm[:3] = a["gain"], a["bias"]
            motor.forcelimited, motor.forcerange, motor.ctrllimited = 1, a["force"], 0
        if self.soma_root:
            add_visual_meshes(spec, self.robot, self.soma_root)
        return spec

    def bind(self, model):
        """Look up this robot's addresses in the compiled world."""
        named = lambda n: self.prefix + n
        self.qpos_ids = np.array([model.joint(named(n)).qposadr[0] for n in self.joints])
        self.qvel_ids = np.array([model.joint(named(n)).dofadr[0] for n in self.joints])
        self.motor_ids = np.array([model.actuator(named(n)).id for n in self.controller["action_joints"]])
        self.torque_limit = model.actuator_forcerange[self.motor_ids, 1]
        free = next(
            j
            for j in range(model.njnt)
            if model.jnt_type[j] == mujoco.mjtJoint.mjJNT_FREE and model.joint(j).name.startswith(self.prefix)
        )
        self.root_qpos, self.root_qvel = model.jnt_qposadr[free], model.jnt_dofadr[free]
        self.root = model.jnt_bodyid[free]
        self.mass = model.body_subtreemass[self.root]
        self.bodies = np.flatnonzero(model.body_rootid == self.root)
        self.feet = {
            g for g in range(model.ngeom) if model.geom_bodyid[g] in self.bodies and "_foot" in model.geom(g).name
        }

    def put_on_reference(self, data, t, moving=True):
        """Set the state to reference frame t. The dance itself starts from rest (`moving=False`)."""
        q, v = self.root_qpos, self.root_qvel
        data.qpos[q : q + 3], data.qpos[q + 3 : q + 7] = self.ref_root_pos[t], self.ref_root_quat[t]
        data.qpos[self.qpos_ids] = self.ref_joint_pos[t]
        on = float(moving)
        data.qvel[v : v + 3] = on * self.ref_root_vel[t]
        data.qvel[v + 3 : v + 6] = on * rot.rotate(rot.conjugate(self.ref_root_quat[t]), self.ref_root_spin[t])
        data.qvel[self.qvel_ids] = on * self.ref_joint_vel[t]

    def reset(self, data, t=0, moving=False):
        self.put_on_reference(data, t, moving)
        self.last_action = np.zeros_like(self.last_action)

    def state(self, data):
        """Root height, gravity direction and root velocity in the robot's own frame, joints, last action."""
        q, v = self.root_qpos, self.root_qvel
        to_body = rot.conjugate(data.qpos[q + 3 : q + 7])
        return np.concatenate(
            [
                data.qpos[q + 2 : q + 3],
                rot.rotate(to_body, np.array([0.0, 0.0, -1.0])),
                rot.rotate(to_body, data.qvel[v : v + 3]),
                data.qvel[v + 3 : v + 6],
                data.qpos[self.qpos_ids],
                data.qvel[self.qvel_ids],
                self.last_action,
            ]
        )

    def goal(self, data, t):
        """The next reference frames as seen from the robot: joint motion, root offset and orientation."""
        q = self.root_qpos
        frames = np.minimum(t + 1 + np.arange(self.goal_frames) * GOAL_STRIDE, self.motion_length - 1)
        to_body = np.broadcast_to(rot.conjugate(data.qpos[q + 3 : q + 7]), (self.goal_frames, 4))
        joints = np.concatenate([self.ref_joint_pos[frames], self.ref_joint_vel[frames]], 1)
        offset = rot.rotate(to_body, self.ref_root_pos[frames] - data.qpos[q : q + 3])
        orientation = rot.to_matrix(rot.multiply(to_body, self.ref_root_quat[frames]))[:, :, :2]
        return np.concatenate([joints.ravel(), offset.ravel(), orientation.ravel()])

    def act(self, data, t):
        """One policy step: joint targets for the next 20 ms."""
        self.last_action = self.policy(self.state(data), self.goal(data, t))
        data.ctrl[self.motor_ids] = self.action_offset + self.action_scale * self.last_action

    def replay(self, data, t):
        """The baseline without a policy: send the reference joint angles straight to the motors."""
        order = [self.joints.index(n) for n in self.controller["action_joints"]]
        data.ctrl[self.motor_ids] = self.ref_joint_pos[min(t + 1, self.motion_length - 1)][order]


def build_world(dancers, decorate=None):
    """All dancers in one MuJoCo world. Robots can hit the floor, each other and their own limbs."""
    world = mujoco.MjSpec()
    c, option = dancers[0].controller, world.option
    option.timestep, option.impratio = c["timestep"], c["impratio"]
    option.iterations, option.ls_iterations = max(c["iterations"], 50), max(c["ls_iterations"], 50)
    option.cone, option.integrator, option.solver = c["cone"], c["integrator"], c["solver"]
    floor = world.worldbody.add_geom(name="floor", type=mujoco.mjtGeom.mjGEOM_PLANE, size=[0, 0, 0.05])
    floor.contype = floor.conaffinity = 1
    if decorate:
        decorate(world)
    for i, dancer in enumerate(dancers):
        dancer.prefix = dancer.prefix or f"r{i}_"
        world.worldbody.add_frame().attach_body(dancer.spec().worldbody.first_body(), dancer.prefix, "")
    everyone = (1 << (len(dancers) + 1)) - 2
    for i, dancer in enumerate(dancers):
        for g in world.geoms:
            if g.name.startswith(dancer.prefix) and g.group == COLLISION:
                g.contype, g.conaffinity = 1 << (i + 1), 1 | everyone
    model = world.compile()
    data = mujoco.MjData(model)
    for dancer in dancers:
        dancer.bind(model)
    return model, data


class Tracker:
    """Measures one dancer: tracking error, drift, torque, and whether it has fallen."""

    def __init__(self, model, dancer):
        self.model, self.dancer = model, dancer
        self.reference = mujoco.MjData(model)
        self.links = [b for b in dancer.bodies if b != dancer.root]
        self.floor = model.geom("floor").id
        self.error, self.drift, self.saturated, self.fell_at = [], [], [], None
        self._force = np.zeros(6)

    def update(self, data, t):
        """Compare with reference frame t. Body error: mean distance of all links, relative to the pelvis."""
        d, ref = self.dancer, self.reference
        frame = min(t, d.motion_length - 1)
        d.put_on_reference(ref, frame)
        mujoco.mj_kinematics(self.model, ref)
        gap = (data.xpos[self.links] - data.xpos[d.root]) - (ref.xpos[self.links] - ref.xpos[d.root])
        self.error.append(np.linalg.norm(gap, axis=1).mean())
        self.drift.append(np.linalg.norm(data.xpos[d.root][:2] - ref.xpos[d.root][:2]))
        self.saturated.append((np.abs(data.actuator_force[d.motor_ids]) > 0.99 * d.torque_limit).mean())
        if self.fell_at is None and (self._on_the_floor(data) or data.xpos[d.root][2] < 0.65 * ref.xpos[d.root][2]):
            self.fell_at = data.time

    def _on_the_floor(self, data):
        """True if any part other than the feet carries load on the floor."""
        for i in range(data.ncon):
            pair = {data.contact[i].geom1, data.contact[i].geom2}
            other = next(iter(pair - {self.floor}), None)
            if self.floor not in pair or other in self.dancer.feet:
                continue
            if self.model.geom_bodyid[other] in self.dancer.bodies:
                mujoco.mj_contactForce(self.model, data, i, self._force)
                if self._force[0] > 1.0:
                    return True
        return False

    def summary(self):
        return {
            "fell_at": self.fell_at,
            "error_cm": 100 * float(np.mean(self.error)),
            "max_error_cm": 100 * float(np.max(self.error)),
            "drift_cm": 100 * float(self.drift[-1]),
            "torque_saturated": float(np.mean(self.saturated)),
        }


def simulate(model, data, dancers, seconds, use_policy=True, disturb=None, on_step=None, stop_on_fall=False):
    """Run the closed loop and return one Tracker per dancer.

    `disturb(model, data, time)` may push robots; `on_step(data, t)` is called at 50 Hz, e.g. to record or render.
    """
    decimation = dancers[0].controller["decimation"]
    trackers = [Tracker(model, d) for d in dancers]
    for d in dancers:
        d.reset(data)
    mujoco.mj_forward(model, data)
    for t in range(int(round(seconds / (decimation * model.opt.timestep)))):
        for d, tracker in zip(dancers, trackers):
            tracker.update(data, t)
            (d.act if use_policy else d.replay)(data, t)
        if on_step:
            on_step(data, t)
        if stop_on_fall and any(tracker.fell_at is not None for tracker in trackers):
            break
        for _ in range(decimation):
            if disturb:
                disturb(model, data, data.time)
            mujoco.mj_step(model, data)
    return trackers
