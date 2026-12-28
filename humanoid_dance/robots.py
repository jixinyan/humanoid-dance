"""The five robots: where their models live and how to dress them in the makers' visual meshes.

`robots/<name>/robot.xml` holds only links, joints, inertias and contact capsules, so it is small and needs no
mesh files. Policies are trained and simulated on exactly these models. Visual meshes are optional and are read
from a checkout of NVIDIA's SOMA Retargeter, which redistributes the makers' models.
"""

import os
import tempfile
import xml.etree.ElementTree as ET
from pathlib import Path

import mujoco
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
ROBOTS = {
    "unitree_g1": "Unitree G1",
    "unitree_h2": "Unitree H2",
    "agibot_a3": "AgiBot A3",
    "agibot_x2": "AgiBot X2 Ultra",
    "booster_t1": "Booster T1",
}
# Paths below <soma-retargeter>/soma_retargeter/assets/robotics
MESH_MODELS = {
    "unitree_g1": "unitree/g1/desc/mjcf/g1_29dof_rev_1_0.xml",
    "unitree_h2": "unitree/h2/desc/H2.urdf",
    "agibot_a3": "agibot/a3/desc/agibot-a3t3.urdf",
    "agibot_x2": "agibot/x2/desc/agibot_x2ultra.urdf",
    "booster_t1": "booster/t1/desc/T1_29dof.urdf",
}


def model_path(robot):
    return ROOT / "robots" / robot / "robot.xml"


def load_urdf(path, visual=True):
    """URDF (or MJCF) as an MjSpec with a free root joint; `visual` keeps only the visual geometry."""
    path = Path(path).resolve()
    if path.suffix == ".xml":
        return mujoco.MjSpec.from_file(str(path))
    tree = ET.parse(path)
    root = tree.getroot()
    for old in root.findall("mujoco"):
        root.remove(old)
    ET.SubElement(
        ET.SubElement(root, "mujoco"),
        "compiler",
        fusestatic="false",
        discardvisual="false" if visual else "true",
        balanceinertia="true",
        strippath="false",
    )
    for mesh in root.iter("mesh"):
        mesh.set("filename", str(path.parent / mesh.get("filename")))
    if visual:
        for link in root.findall("link"):
            for collision in link.findall("collision"):
                link.remove(collision)
    with tempfile.NamedTemporaryFile("w", suffix=".urdf", delete=False) as f:
        tree.write(f, encoding="unicode")
    try:
        spec = mujoco.MjSpec.from_file(f.name)
    finally:
        os.unlink(f.name)
    spec.worldbody.first_body().add_freejoint(name="floating_base")
    return spec


def add_visual_meshes(spec, robot, soma_root):
    """Attach the maker's shells to the matching links of `spec`. They have no mass and touch nothing."""
    source = Path(soma_root) / "soma_retargeter/assets/robotics" / MESH_MODELS[robot]
    if not source.exists():
        raise FileNotFoundError(f"{source} not found; is {soma_root} a soma-retargeter checkout (with git-lfs files)?")
    shells = load_urdf(source).compile()
    links = {b.name for b in spec.bodies}
    seen = set()
    for g in range(shells.ngeom):
        if shells.geom_type[g] != mujoco.mjtGeom.mjGEOM_MESH:
            continue
        link = shells.body(shells.geom_bodyid[g]).name
        k = shells.geom_dataid[g]
        start, count = shells.mesh_vertadr[k], shells.mesh_vertnum[k]
        vertices = shells.mesh_vert[start : start + count]
        start, count = shells.mesh_faceadr[k], shells.mesh_facenum[k]
        faces = shells.mesh_face[start : start + count]
        key = (link, count, *np.round(shells.geom_pos[g] * 1e4).astype(int))
        if link not in links or key in seen:  # visual and collision copies of the same shell
            continue
        seen.add(key)
        name = f"shell_{g}"
        mesh = spec.add_mesh(name=name)
        mesh.uservert = vertices.astype(np.float32).ravel()
        mesh.userface = faces.ravel()
        mesh.inertia = mujoco.mjtMeshInertia.mjMESH_INERTIA_SHELL
        material = shells.geom_matid[g]
        spec.body(link).add_geom(
            name=name,
            type=mujoco.mjtGeom.mjGEOM_MESH,
            meshname=name,
            pos=shells.geom_pos[g],
            quat=shells.geom_quat[g],
            rgba=shells.mat_rgba[material] if material >= 0 else shells.geom_rgba[g],
            contype=0,
            conaffinity=0,
            group=2,
            density=0,
            mass=0,
        )
