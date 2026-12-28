"""Freeze a trained SuperMimic actor into files that `humanoid_dance` can run without PyTorch.

Run it inside SuperMimic's environment, with the same variables as train.sh:
    uv run python export_policy.py SuperMimic-GenCoord-H2 --run <log dir> --motion <clip.npz> \
        --weights policies/unitree_h2.npz --controller robots/unitree_h2/controller.json

It writes the weights, the controller settings read back from the compiled training model (gains, torque limits, joint
order, contact parameters), and checks the result against the live actor over one clip.
"""

import argparse
import json
from pathlib import Path

import mjlab.tasks  # noqa: F401
import numpy as np
import supermimic.tasks  # noqa: F401
import torch
from mjlab.envs import ManagerBasedRlEnv
from mjlab.rl import RslRlVecEnvWrapper
from mjlab.tasks.registry import load_env_cfg
from supermimic.runners.supermimic_runner import SuperMimicRunnerCfg, build_actor, build_world_model
from supermimic.tasks.task_spec import build_actor_obs_td
from torch import nn


def network_weights(prefix, normalizer, network):
    """Flatten `normalizer -> Linear, LayerNorm, GELU, Linear, ...` into named arrays."""
    # The normaliser divides by (std + eps); eps is folded into the scale.
    weights = {f"{prefix}.mean": normalizer._mean[0], f"{prefix}.scale": normalizer._std[0] + normalizer.eps}
    index = -1
    for module in network:
        if isinstance(module, nn.Linear):
            index += 1
            weights[f"{prefix}.{index}.weight"], weights[f"{prefix}.{index}.bias"] = module.weight, module.bias
        elif isinstance(module, nn.LayerNorm):
            weights[f"{prefix}.{index}.norm_weight"], weights[f"{prefix}.{index}.norm_bias"] = (
                module.weight,
                module.bias,
            )
        elif not isinstance(module, nn.GELU):
            raise TypeError(f"unexpected layer {module}")
    return {k: v.detach().cpu().numpy().astype(np.float32) for k, v in weights.items()}


def controller_settings(task, env, decimation):
    """Everything a plain MuJoCo program needs to reproduce the training robot."""
    m, robot = env.sim.mj_model, env.scene["robot"]
    action = env.action_manager.get_term("joint_pos")

    def short(name):
        return name.split("/")[-1]

    def per_joint(value):
        value = value[0] if torch.is_tensor(value) else [value] * len(action.target_names)
        return [float(v) for v in value]

    geoms = [
        g
        for g in range(m.ngeom)
        if m.geom(g).name.startswith("robot/") and (m.geom_contype[g] or m.geom_conaffinity[g])
    ]
    hinges = [j for j in range(m.njnt) if m.jnt_type[j] != 0]
    return dict(
        task=task,
        joints=[short(n) for n in robot.joint_names],
        action_joints=[short(n) for n in action.target_names],
        action_scale=per_joint(action._scale),
        action_offset=per_joint(action._offset),
        actuators=[
            dict(
                joint=short(m.joint(m.actuator_trnid[i, 0]).name),
                gain=m.actuator_gainprm[i, :3].tolist(),
                bias=m.actuator_biasprm[i, :3].tolist(),
                force=m.actuator_forcerange[i].tolist(),
            )
            for i in range(m.nu)
        ],
        joint=[
            dict(
                name=short(m.joint(j).name),
                armature=float(m.dof_armature[m.jnt_dofadr[j]]),
                damping=float(m.dof_damping[m.jnt_dofadr[j]]),
                friction=float(m.dof_frictionloss[m.jnt_dofadr[j]]),
            )
            for j in hinges
        ],
        geoms=[
            dict(
                name=short(m.geom(g).name),
                condim=int(m.geom_condim[g]),
                priority=int(m.geom_priority[g]),
                friction=m.geom_friction[g].tolist(),
                solref=m.geom_solref[g].tolist(),
                solimp=m.geom_solimp[g].tolist(),
                margin=float(m.geom_margin[g]),
            )
            for g in geoms
        ],
        timestep=float(m.opt.timestep),
        decimation=int(decimation),
        iterations=int(m.opt.iterations),
        ls_iterations=int(m.opt.ls_iterations),
        cone=int(m.opt.cone),
        impratio=float(m.opt.impratio),
        integrator=int(m.opt.integrator),
        solver=int(m.opt.solver),
    )


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("task")
    p.add_argument("--run", type=Path, required=True, help="folder with actor.pt and world_model.pt")
    p.add_argument("--motion", required=True)
    p.add_argument("--weights", type=Path, required=True)
    p.add_argument("--controller", type=Path, required=True)
    p.add_argument("--samples", type=Path, help="also save a few inputs and outputs, for tests/data")
    args = p.parse_args()

    device = "cuda:0"
    cfg = load_env_cfg(args.task, play=True)
    cfg.scene.num_envs = 1
    cfg.commands["motion"].motion_file = args.motion
    env = RslRlVecEnvWrapper(ManagerBasedRlEnv(cfg=cfg, device=device))
    runner = SuperMimicRunnerCfg(representation="gencoord")
    world_model = build_world_model(runner, env, device)
    world_model.load_bundle(torch.load(args.run / "world_model.pt", map_location=device))
    actor = build_actor(runner, world_model, device)
    actor.load_state_dict(torch.load(args.run / "actor.pt", map_location=device))
    actor.eval()
    actor.set_slot_mix({"motion": 1.0})

    weights = network_weights("encoder", actor.goal_normalizers["motion"], actor.encoders["motion"])
    weights |= network_weights("decoder", actor.obs_normalizer, actor.decoder)
    args.weights.parent.mkdir(parents=True, exist_ok=True)
    np.savez(args.weights, **weights)
    settings = controller_settings(args.task, env.unwrapped, cfg.decimation)
    args.controller.parent.mkdir(parents=True, exist_ok=True)
    args.controller.write_text(json.dumps(settings, indent=1))

    # Dance one clip in the training simulator and record what goes in and out of the actor.
    spec = next(s for s in actor.task_specs if s.name == "motion")
    representation = world_model.representation
    motion = env.unwrapped.command_manager.get_term("motion")
    obs, _ = env.reset()
    states, goals, actions = [], [], []
    with torch.inference_mode():
        for _ in range(motion.motion.time_step_total - 1):
            full = obs["full_state"]
            goal = spec.extract_training_goal(
                motion.motion, motion.time_steps.clone(), representation.extract_aux_state(full)
            )
            state = representation.compute_actor_sensor(representation.represent(full), obs["actor"])
            action = actor(build_actor_obs_td({"motion": goal}, state.unsqueeze(1)))
            for store, value in ((states, state), (goals, goal), (actions, action)):
                store.append(value[0].cpu().numpy())
            obs, *_ = env.step(action)
            if bool(env.unwrapped.termination_manager.terminated[0]):
                print(f"the robot fell after {len(actions)} steps")
                break
    env.close()

    from humanoid_dance.policy import Policy

    policy = Policy(args.weights, args.controller)
    worst = max(np.abs(policy(s, g) - a).max() for s, g, a in zip(states, goals, actions))
    print(f"{args.weights}: NumPy policy differs from the live actor by at most {worst:.1e} over {len(actions)} steps")
    if args.samples:
        pick = np.linspace(0, len(actions) - 1, 6).astype(int)
        rows = {k: np.array(v)[pick] for k, v in (("state", states), ("goal", goals), ("action", actions))}
        np.savez_compressed(args.samples, **rows)


if __name__ == "__main__":
    main()
