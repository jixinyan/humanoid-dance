"""Maker's URDF -> the small training model in robots/<name>/robot.xml.

Meshes are dropped. Every link in `collision_links` gets one capsule fitted to its mesh; each foot gets seven parallel
capsules that cover its sole, so that contact forces can move the centre of pressure anywhere under the foot.

    python -m humanoid_dance.build_robot H2.urdf robots/my_h2      # reads and completes robots/my_h2/profile.json

profile.json names the links (`feet`, `torso`, `tracked`, `collision_links` as a regular expression) and holds the
motor data (`gains`: kp, kd, effort, armature and home angle per joint). The published models additionally carry
five-finger hands as one rigid piece per wrist, which this script does not add.
"""

import argparse
import json
import re
from pathlib import Path

import mujoco
import numpy as np
from scipy.spatial import ConvexHull

from .robots import load_urdf
from .sim import COLLISION

SOLE_RADIUS = 0.01
SOLE_CAPSULES = 7
CAPSULE = mujoco.mjtGeom.mjGEOM_CAPSULE


def link_vertices(spec):
    """All mesh vertices of every link, in the link's own frame."""
    m = spec.compile()
    d = mujoco.MjData(m)
    mujoco.mj_kinematics(m, d)
    points = {}
    for g in range(m.ngeom):
        if m.geom_type[g] != mujoco.mjtGeom.mjGEOM_MESH:
            continue
        body, mesh = m.geom_bodyid[g], m.geom_dataid[g]
        start = m.mesh_vertadr[mesh]
        v = m.mesh_vert[start : start + m.mesh_vertnum[mesh]]
        world = d.geom_xpos[g] + v @ d.geom_xmat[g].reshape(3, 3).T
        points.setdefault(m.body(body).name, []).append((world - d.xpos[body]) @ d.xmat[body].reshape(3, 3))
    return {k: np.concatenate(v) for k, v in points.items()}


def add_sole(body, vertices, side):
    """Parallel capsules along the foot, trimmed to the outline of its underside."""
    r = SOLE_RADIUS
    low = vertices[:, 2].min()
    underside = vertices[vertices[:, 2] < low + 0.008][:, :2]
    outline = underside[ConvexHull(underside).vertices]
    edges = list(zip(outline, np.roll(outline, -1, 0)))
    lanes = np.linspace(outline[:, 1].min() + r + 0.004, outline[:, 1].max() - r - 0.004, SOLE_CAPSULES)
    for i, y in enumerate(lanes, 1):
        x = [
            a[0] + (y - a[1]) / (b[1] - a[1]) * (b[0] - a[0])
            for a, b in edges
            if a[1] != b[1] and (a[1] - y) * (b[1] - y) <= 0
        ]
        ends = [min(x) + r, y, low + r, max(x) - r, y, low + r]
        body.add_geom(
            name=f"{side}_foot{i}_collision", type=CAPSULE, size=[r, 0, 0], fromto=ends, density=0, group=COLLISION
        )


def add_capsule(body, vertices):
    """One capsule along the longest side of the link's bounding box."""
    low, high = vertices.min(0), vertices.max(0)
    centre, half = (low + high) / 2, (high - low) / 2
    longest = int(np.argmax(half))
    radius = 0.75 * float(np.mean(np.delete(half, longest)))
    reach = np.eye(3)[longest] * max(half[longest] - radius, 0.005)
    body.add_geom(
        name=f"{body.name}_collision",
        type=CAPSULE,
        size=[radius, 0, 0],
        fromto=[*(centre - reach), *(centre + reach)],
        density=0,
        group=COLLISION,
    )


def build(urdf, profile):
    """Training model as an MjSpec; also sets profile['root'], ['joints'] and ['height'] (pelvis height at home)."""
    spec = load_urdf(urdf)
    vertices = link_vertices(spec)
    for geom in list(spec.geoms):
        spec.delete(geom)
    for mesh in list(spec.meshes):
        spec.delete(mesh)
    for foot, side in zip(profile["feet"], ("left", "right")):
        add_sole(spec.body(foot), vertices[foot], side)
    for link, v in vertices.items():
        if link not in profile["feet"] and re.search(profile["collision_links"], link, re.I):
            add_capsule(spec.body(link), v)

    root = spec.worldbody.first_body()
    root.add_site(name="imu_in_pelvis", size=[0.01] * 3)
    sensor = mujoco.mjtSensor
    for name, kind in (
        ("imu_ang_vel", sensor.mjSENS_GYRO),
        ("imu_lin_vel", sensor.mjSENS_VELOCIMETER),
        ("imu_lin_acc", sensor.mjSENS_ACCELEROMETER),
    ):
        spec.add_sensor(name=name, type=kind, objtype=mujoco.mjtObj.mjOBJ_SITE, objname="imu_in_pelvis")

    m = spec.compile()
    d = mujoco.MjData(m)
    joints = [m.joint(j).name for j in range(1, m.njnt)]
    d.qpos[:7] = [0, 0, 0, 1, 0, 0, 0]
    d.qpos[7:] = [profile["gains"][j]["home"] for j in joints]
    mujoco.mj_kinematics(m, d)
    lowest = min(d.geom_xpos[g][2] for g in range(m.ngeom) if "_foot" in m.geom(g).name) - SOLE_RADIUS
    profile |= {"root": root.name, "joints": joints, "height": -lowest + 0.005}
    root.pos = [0, 0, profile["height"]]
    spec.compile()
    for link in profile["tracked"]:
        m.body(link)  # raises if the profile names a link that does not exist
    return spec


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("urdf")
    p.add_argument("folder", type=Path, help="folder with profile.json; robot.xml is written there")
    args = p.parse_args()
    path = args.folder / "profile.json"
    profile = json.loads(path.read_text())
    spec = build(args.urdf, profile)
    (args.folder / "robot.xml").write_text(spec.to_xml())
    path.write_text(json.dumps(profile, indent=1))
    m = spec.compile()
    print(f"{args.folder}: {m.njnt - 1} joints, {m.ngeom} contact capsules, {m.body_mass.sum():.1f} kg")


if __name__ == "__main__":
    main()
