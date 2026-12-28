"""SuperMimic tasks for robots other than the G1.

Reads $HUMANOID_ROBOTS/<name>/{robot.xml,profile.json} and registers `SuperMimic-GenCoord-<task>` for each. Apart from
the robot itself everything is the official G1 task: observations, rewards, randomisation and terminations.
"""

import json
import os
from pathlib import Path

import mujoco
from mjlab.actuator import BuiltinPositionActuatorCfg
from mjlab.entity import EntityArticulationInfoCfg, EntityCfg
from mjlab.tasks.registry import load_rl_cfg, register_mjlab_task
from mjlab.utils.spec_config import CollisionCfg

from .env_cfgs import gencoord_env_cfg

FEET = r"^(left|right)_foot[1-7]_collision$"


def robot_cfg(folder: Path, profile: dict) -> EntityCfg:
    xml = str(folder / "robot.xml")
    gains = profile["gains"]
    return EntityCfg(
        init_state=EntityCfg.InitialStateCfg(
            pos=(0, 0, profile["height"]),
            joint_pos={name: g["home"] for name, g in gains.items()},
            joint_vel={".*": 0.0},
        ),
        collisions=(
            CollisionCfg(
                geom_names_expr=(".*_collision",),
                contype=1,  # own links collide, as in the official G1 task
                conaffinity=1,
                condim={FEET: 3, ".*_collision": 1},
                priority={FEET: 1, ".*": 0},
                friction={FEET: (0.6,)},
            ),
        ),
        spec_fn=lambda: mujoco.MjSpec.from_file(xml),
        articulation=EntityArticulationInfoCfg(
            actuators=tuple(
                BuiltinPositionActuatorCfg(
                    target_names_expr=(name,),
                    stiffness=g["kp"],
                    damping=g["kd"],
                    effort_limit=g["effort"],
                    armature=g["armature"],
                )
                for name, g in gains.items()
            ),
            soft_joint_pos_limit_factor=0.9,
        ),
    )


def env_cfg(folder: Path, profile: dict, play: bool = False):
    cfg = gencoord_env_cfg(play=play)
    cfg.scene.entities = {"robot": robot_cfg(folder, profile)}
    cfg.scene.sensors = ()  # only the self-collision reward read it, and SuperMimic drops that reward
    cfg.actions["joint_pos"].scale = {name: 0.25 * g["effort"] / g["kp"] for name, g in profile["gains"].items()}
    motion = cfg.commands["motion"]
    motion.anchor_body_name = profile["root"]
    motion.body_names = tuple(profile["tracked"])
    cfg.events["foot_friction"].params["asset_cfg"].geom_names = FEET
    cfg.events["base_com"].params["asset_cfg"].body_names = (profile["torso"],)
    cfg.viewer.body_name = profile["torso"]
    return cfg


for path in sorted(Path(os.environ.get("HUMANOID_ROBOTS", "/nonexistent")).glob("*/profile.json")):
    robot = json.loads(path.read_text())
    try:
        register_mjlab_task(
            task_id=f"SuperMimic-GenCoord-{robot['task']}",
            env_cfg=env_cfg(path.parent, robot),
            play_env_cfg=env_cfg(path.parent, robot, play=True),
            rl_cfg=load_rl_cfg("Mjlab-Tracking-Flat-Unitree-G1"),
        )
    except ValueError:  # already registered
        pass
