#!/bin/bash
# Fetch SuperMimic and its physics library at the commits used here, and add the robots and reward changes.
#   training/setup.sh [folder]      (default: ./supermimic_ws; needs git and uv)
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
workspace=${1:-supermimic_ws}

mkdir -p "$workspace" && cd "$workspace"
git clone https://github.com/HybridRobotics/supermimic.git
git clone https://github.com/HybridRobotics/mjlab_research.git
git -C supermimic checkout --quiet 9de62fb
git -C mjlab_research checkout --quiet 379c55e

git -C supermimic apply "$here/supermimic.patch"
git -C mjlab_research apply "$here/mjlab_research.patch"
cp "$here/multi_robot.py" supermimic/src/supermimic/tasks/
cp "$here/clearance.py" supermimic/src/supermimic/utils/

cd supermimic && uv sync
echo "ready: training/train.sh <robot> $workspace"
