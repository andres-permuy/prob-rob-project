#!/bin/bash
# Phase 0 (M1) driver: one headless Gazebo run per configuration, probed by phase0_probe.py.
# usage: run_phase0.sh NAME RTF ENGINE WHEEL_SLIP|none [DOMAIN_ID]
# Results: ~/eskf_runs/phase0/NAME/{summary.json,raw.npz,*.log,world.sdf,model.sdf,bridge.yaml}
NAME=$1; RTF=$2; ENGINE=$3; SLIP=$4; DOMAIN=${5:-61}
HERE=$(cd "$(dirname "$0")" && pwd)
OUT=$HOME/eskf_runs/phase0/$NAME
rm -rf "$OUT"; mkdir -p "$OUT"

source /opt/ros/jazzy/setup.bash
source "$HOME/eskf_ws/install/setup.bash"
export TURTLEBOT3_MODEL=waffle_pi
export ROS_DOMAIN_ID=$DOMAIN
export ROS_AUTOMATIC_DISCOVERY_RANGE=LOCALHOST
export GZ_PARTITION=phase0_${NAME}_$$
export GZ_SIM_RESOURCE_PATH=$(ros2 pkg prefix turtlebot3_gazebo)/share/turtlebot3_gazebo/models${GZ_SIM_RESOURCE_PATH:+:$GZ_SIM_RESOURCE_PATH}

SLIP_ARG=(); [ "$SLIP" != "none" ] && SLIP_ARG=(--wheel-slip "$SLIP")
python3 -m eskf_sim.sdf_patch --out "$OUT" --rtf "$RTF" --engine "$ENGINE" --cmd-topic cmd_vel "${SLIP_ARG[@]}" > "$OUT/patch.log"

cleanup() {
  for pid in ${BRPID:-} ${GZPID:-}; do kill -INT -- -"$pid" 2>/dev/null; done
  sleep 3
  for pid in ${BRPID:-} ${GZPID:-}; do kill -KILL -- -"$pid" 2>/dev/null; done
  pkill -KILL -f "gz sim -s -r .*$OUT/world.sdf" 2>/dev/null
  true
}
trap cleanup EXIT

setsid gz sim -s -r -v 2 --seed 1 "$OUT/world.sdf" > "$OUT/gz.log" 2>&1 &
GZPID=$!
sleep 4
ros2 run ros_gz_sim create -world default -file "$OUT/model.sdf" -name waffle_pi -z 0.01 > "$OUT/create.log" 2>&1
setsid ros2 run ros_gz_bridge parameter_bridge --ros-args -p config_file:="$OUT/bridge.yaml" > "$OUT/bridge.log" 2>&1 &
BRPID=$!

python3 "$HERE/phase0_probe.py" --out "$OUT" --timeout 300 > "$OUT/probe.log" 2>&1
STATUS=$?
echo "[$NAME] probe exit=$STATUS"
tail -n 3 "$OUT/probe.log"
exit $STATUS
