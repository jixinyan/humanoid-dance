#!/bin/bash
# BVH motion capture -> joint angles of one robot, with NVIDIA's SOMA Retargeter.
#   scripts/retarget.sh <robot> <folder with .bvh files> <output folder> <soma-retargeter checkout>
set -euo pipefail
declare -A target=([unitree_g1]=unitree_g1 [unitree_h2]=unitree_h2 [agibot_a3]=agibot-a3t3 [agibot_x2]=agibot_x2ultra [booster_t1]=booster_t1)
robot=${target[$1]}
bvh=$(cd "$2" && pwd)
mkdir -p "$3"
csv=$(cd "$3" && pwd)
config=$(mktemp --suffix .json)
trap 'rm -f "$config"' EXIT

cat > "$config" <<JSON
{
  "import_folder": "$bvh",
  "export_folder": "$csv",
  "batch_size": 1,
  "retargeter": "Newton",
  "retarget_source": "soma",
  "retarget_target": "$robot",
  "retarget_source_facing_direction": "Mujoco",
  "extra_robot_paths": []
}
JSON
cd "$4" && uv run --no-sync python app/bvh_to_csv_converter.py --config "$config" --viewer null
