#!/usr/bin/env bash
# Container entrypoint: starts Xvfb + noVNC (:6080), PX4 SITL + Gazebo Harmonic 3D
# on yard_inventory_world.sdf, ros_gz_bridge for the downward camera, and v0 inventory mission.

set -Eeuo pipefail
IFS=$'\n\t'

log_info() { printf '[SIM] %s\n' "$*"; }
log_warn() { printf '[SIM][WARN] %s\n' "$*" >&2; }

PIDS=()
cleanup() {
    log_info "Shutting down simulation processes..."
    for pid in "${PIDS[@]}"; do
        kill "${pid}" 2>/dev/null || true
    done
    wait 2>/dev/null || true
}
trap cleanup SIGINT SIGTERM EXIT

safe_source() {
    if [[ -f "$1" ]]; then
        set +u
        # shellcheck disable=SC1090
        source "$1"
        set -u
    fi
}

export DISPLAY="${DISPLAY:-:1}"
export LIBGL_ALWAYS_SOFTWARE="${LIBGL_ALWAYS_SOFTWARE:-1}"
export QT_X11_NO_MITSHM=1

# 1. Start virtual X11 display + window manager + noVNC browser viewer on port 6080
log_info "Starting virtual display (${DISPLAY}) and noVNC web viewer on http://localhost:6080 ..."
Xvfb "${DISPLAY}" -screen 0 "${SCREEN_RESOLUTION:-1280x800x24}" -ac +extension GLX +render -noreset >/tmp/xvfb.log 2>&1 &
PIDS+=($!)
sleep 1

fluxbox >/tmp/fluxbox.log 2>&1 &
PIDS+=($!)

x11vnc -display "${DISPLAY}" -forever -shared -nopw -rfbport 5900 -bg -o /tmp/x11vnc.log >/dev/null 2>&1
websockify --web=/usr/share/novnc/ 6080 localhost:5900 >/tmp/novnc.log 2>&1 &
PIDS+=($!)

log_info "=========================================================================="
log_info "  OPEN GAZEBO 3D IN YOUR BROWSER:"
log_info "  http://localhost:6080/vnc.html?autoconnect=true&resize=scale"
log_info "=========================================================================="

# 2. Optional rebuild of ROS 2 package inside a subshell so ROS 2 Jazzy gz_tools_vendor
#    never pollutes PATH/GZ_CONFIG_PATH for system Gazebo Harmonic (/usr/bin/gz).
if [[ "${REBUILD_ON_START:-0}" == "1" ]]; then
    log_info "Rebuilding yard_inventory_drone from mounted workspace..."
    (
        safe_source "/opt/ros/jazzy/setup.bash"
        cd /ros2_ws
        colcon build --packages-select yard_inventory_drone
    )
fi

# 3. Install yard_inventory_world.sdf + 24 AprilTag textures + 3D Xanh SM meshes into PX4 Gazebo worlds dir
WORLD_SHARE="/ros2_ws/install/yard_inventory_drone/share/yard_inventory_drone/worlds"
PX4_WORLDS="/opt/px4-gazebo/share/gz/worlds"
cp "${WORLD_SHARE}/yard_inventory_world.sdf" "${PX4_WORLDS}/yard_inventory_world.sdf"
cp -r "${WORLD_SHARE}/textures" "${PX4_WORLDS}/"
if [[ -d "${WORLD_SHARE}/models" ]]; then
    cp -r "${WORLD_SHARE}/models" "${PX4_WORLDS}/"
fi

# 4. Launch PX4 SITL + Gazebo Harmonic GUI using clean system PATH (/usr/bin/gz = Harmonic 8.x)
log_info "Starting PX4 SITL + Gazebo Harmonic (model=${PX4_SIM_MODEL:-gz_x500_mono_cam_down}, world=${PX4_GZ_WORLD:-yard_inventory_world})..."
env \
    -u GZ_CONFIG_PATH \
    DISPLAY="${DISPLAY}" \
    LIBGL_ALWAYS_SOFTWARE="${LIBGL_ALWAYS_SOFTWARE}" \
    QT_X11_NO_MITSHM=1 \
    PATH="/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin:/opt/px4-gazebo/bin" \
    GZ_SIM_RESOURCE_PATH="${WORLD_SHARE}:${PX4_WORLDS}" \
    PX4_SYS_AUTOSTART="${PX4_SYS_AUTOSTART:-4001}" \
    PX4_SIM_MODEL="${PX4_SIM_MODEL:-gz_x500_mono_cam_down}" \
    PX4_GZ_WORLD="${PX4_GZ_WORLD:-yard_inventory_world}" \
    PX4_HOME_LAT=20.9921 \
    PX4_HOME_LON=105.9447 \
    PX4_HOME_ALT=12.0 \
    /opt/px4-gazebo/bin/px4-gazebo -d >/tmp/px4.log 2>&1 &
PX4_PID=$!
PIDS+=("${PX4_PID}")

# 5. Wait for Gazebo downward camera topic via system /usr/bin/gz
log_info "Waiting for Gazebo camera sensor topic..."
CAM_GZ_TOPIC=""
for _ in $(seq 1 60); do
    CAM_GZ_TOPIC="$(/usr/bin/gz topic -l 2>/dev/null | grep -i 'image' | grep -v 'info' | head -n 1 || true)"
    if [[ -n "${CAM_GZ_TOPIC}" ]]; then
        break
    fi
    sleep 1
done

# 6. Source ROS 2 Jazzy for ros_gz_bridge, mission_node, perception_node, and rqt_image_view
safe_source "/opt/ros/jazzy/setup.bash"
safe_source "/ros2_ws/install/setup.bash"

if [[ -n "${CAM_GZ_TOPIC}" ]]; then
    log_info "Bridging Gazebo camera '${CAM_GZ_TOPIC}' -> ROS 2 '/camera/image_raw'"
    ros2 run ros_gz_bridge parameter_bridge \
        "${CAM_GZ_TOPIC}@sensor_msgs/msg/Image[gz.msgs.Image" \
        --ros-args -r "${CAM_GZ_TOPIC}:=/camera/image_raw" \
        >/tmp/ros_gz_bridge.log 2>&1 &
    PIDS+=($!)
else
    log_warn "Camera topic not detected within 60s; perception_node will wait for /camera/image_raw."
fi

# 7. Auto-launch the v0 pre-mapped flight & AprilTag perception mission
if [[ "${AUTO_LAUNCH_MISSION:-1}" == "1" ]]; then
    log_info "Waiting 12s for PX4 EKF2 & preflight checks to settle..."
    sleep 12
    cd /output
    log_info "Launching yard_inventory_drone (focal_length_px=${FOCAL_LENGTH_PX:-540.0})..."
    ros2 launch yard_inventory_drone yard_scan.launch.py \
        "focal_length_px:=${FOCAL_LENGTH_PX:-540.0}" \
        >/tmp/yard_scan.log 2>&1 &
    PIDS+=($!)

    if [[ "${OPEN_DEBUG_VIEWER:-1}" == "1" ]]; then
        sleep 3
        ros2 run rqt_image_view rqt_image_view /yard_inventory/debug_image >/tmp/rqt.log 2>&1 &
        PIDS+=($!)
    fi

    log_info "Streaming mission logs (Ctrl+C to stop container)..."
    tail -f /tmp/yard_scan.log &
    PIDS+=($!)
else
    log_info "AUTO_LAUNCH_MISSION=0: Gazebo + PX4 running idle. Exec into container to launch mission."
    tail -f /tmp/px4.log &
    PIDS+=($!)
fi

wait "${PX4_PID}"
