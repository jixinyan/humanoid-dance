#!/bin/bash
# Train one robot on all of its clips, with the settings of the published policies.
#   training/train.sh <robot> [workspace] [extra SuperMimic options, e.g. --num-envs 1024]
# 10,001 steps of 4,096 parallel robots (228 h of simulated practice) take 30-45 min on an RTX PRO 6000.
set -euo pipefail
repo=$(cd "$(dirname "$0")/.." && pwd)
robot=$1
workspace=$(cd "${2:-supermimic_ws}" && pwd)
shift $(($# > 1 ? 2 : 1))

declare -A task=([unitree_g1]=G1 [unitree_h2]=H2 [agibot_a3]=A3 [agibot_x2]=X2Ultra [booster_t1]=T1)

export HUMANOID_ROBOTS=$repo/robots
export G1_XML=$repo/robots/unitree_g1/robot.xml
export CLEARANCE_BARRIER=1
export FINE_REWARDS=motion_global_root_pos:1.0:0.08,motion_body_pos:1.0:0.08
export MUJOCO_GL=egl WANDB_MODE=${WANDB_MODE:-offline}

cd "$workspace/supermimic"
exec uv run --no-sync src/supermimic/scripts/train.py "SuperMimic-GenCoord-${task[$robot]}" \
  --motion-file "$repo/motions/$robot/*.npz" \
  --runner.run-name "$robot" \
  --runner.max-iterations 10001 "$@"
