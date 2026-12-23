#!/usr/bin/env bash
# Automated one-command installer and verifier for yard_inventory_drone (v0)
# on Leet Robotics Workspaces (ROS 2 Jazzy + PX4 + Gazebo Harmonic).

set -Eeuo pipefail
IFS=$'\n\t'

WS_DIR="${HOME}/ros2_ws"
REPO_URL="https://github.com/wadiobao/yard_inventory_drone.git"
BRANCH="v0"
SKIP_DRY_RUN=0
PREVIEW_ONLY=0

log_info() { printf '[INFO] %s\n' "$*"; }
log_warn() { printf '[WARN] %s\n' "$*" >&2; }
log_err()  { printf '[ERROR] %s\n' "$*" >&2; }

on_error() {
    local exit_code="$1"
    local line_no="$2"
    log_err "Setup failed at line ${line_no} (exit code ${exit_code})."
    exit "${exit_code}"
}
trap 'on_error $? $LINENO' ERR

usage() {
    cat <<'EOF'
Usage: setup_leet_robotics.sh [options]
  --ws <dir>           ROS 2 workspace root (default: $HOME/ros2_ws)
  --branch <name>      Git branch to install (default: v0)
  --repo <url>         Git repository URL
  --skip-dry-run       Skip final ROS 2 dry_run launch verification
  --dry-run-preview    Print planned actions without modifying files
  -h, --help           Show this help message
EOF
}

while [[ $# -gt 0 ]]; do
    case "$1" in
        --ws)              WS_DIR="${2:?Missing value for --ws}"; shift 2 ;;
        --branch)          BRANCH="${2:?Missing value for --branch}"; shift 2 ;;
        --repo)            REPO_URL="${2:?Missing value for --repo}"; shift 2 ;;
        --skip-dry-run)    SKIP_DRY_RUN=1; shift ;;
        --dry-run-preview) PREVIEW_ONLY=1; shift ;;
        -h|--help)         usage; exit 0 ;;
        *)                 log_err "Unknown option: $1"; usage; exit 2 ;;
    esac
done

SRC_DIR="${WS_DIR}/src"
PKG_DIR="${SRC_DIR}/yard_inventory_drone"

if [[ "${PREVIEW_ONLY}" -eq 1 ]]; then
    log_info "[PREVIEW] Workspace: ${WS_DIR}"
    log_info "[PREVIEW] Clone/update ${REPO_URL} (branch ${BRANCH}) -> ${PKG_DIR}"
    log_info "[PREVIEW] Install Python deps: pydantic, mavsdk, PyYAML"
    log_info "[PREVIEW] Run 26 core/SDF unit tests"
    log_info "[PREVIEW] Build with: colcon build --packages-select yard_inventory_drone"
    log_info "[PREVIEW] Configure ~/.bashrc and run ROS 2 dry_run smoke test"
    exit 0
fi

# ROS 2 setup scripts reference unset variables; relax nounset strictly while sourcing.
safe_source() {
    local target="$1"
    if [[ -f "${target}" ]]; then
        set +u
        # shellcheck disable=SC1090
        source "${target}"
        set -u
    fi
}

log_info "Step 1/6: Preparing workspace at ${WS_DIR}..."
mkdir -p "${SRC_DIR}"

if [[ -d "${PKG_DIR}/.git" ]]; then
    log_info "Updating existing repository at ${PKG_DIR} (branch ${BRANCH})..."
    git -C "${PKG_DIR}" fetch origin "${BRANCH}"
    git -C "${PKG_DIR}" checkout "${BRANCH}"
    git -C "${PKG_DIR}" pull --ff-only origin "${BRANCH}"
elif [[ -e "${PKG_DIR}" ]]; then
    log_err "Path exists but is not a git repo: ${PKG_DIR}. Move or remove it manually and retry."
    exit 1
else
    log_info "Cloning ${REPO_URL} (branch ${BRANCH})..."
    git clone --branch "${BRANCH}" "${REPO_URL}" "${PKG_DIR}"
fi

log_info "Step 2/6: Installing Python dependencies (pydantic, mavsdk, PyYAML)..."
if command -v leet-add >/dev/null 2>&1; then
    for pkg in pydantic "mavsdk<4" PyYAML; do
        leet-add pip "${pkg}"
    done
else
    log_warn "'leet-add' not found; falling back to pip --user."
    python3 -m pip install --user --break-system-packages --quiet pydantic "mavsdk<4" PyYAML
fi

log_info "Step 3/6: Running core unit & SDF texture tests..."
(
    cd "${PKG_DIR}"
    python3 -m unittest discover -s "${PKG_DIR}/tests" -t "${PKG_DIR}" -p "test_*.py" -v
)

log_info "Step 4/6: Building ROS 2 package with colcon..."
safe_source "/opt/ros/jazzy/setup.bash"
if ! command -v colcon >/dev/null 2>&1; then
    log_err "'colcon' not found. Run this script inside a ROS 2 Jazzy / Leet Robotics terminal."
    exit 1
fi

(
    cd "${WS_DIR}"
    colcon build --packages-select yard_inventory_drone
)
safe_source "${WS_DIR}/install/setup.bash"

log_info "Step 5/6: Configuring ~/.bashrc for ROS 2 workspace and Gazebo SDF textures..."
WORLD_SHARE="$(ros2 pkg prefix yard_inventory_drone)/share/yard_inventory_drone/worlds"
BASHRC="${HOME}/.bashrc"
touch "${BASHRC}"

SOURCE_LINE="source \"${WS_DIR}/install/setup.bash\""
if ! grep -Fq "${SOURCE_LINE}" "${BASHRC}"; then
    printf '\n# yard_inventory_drone ROS 2 workspace\n%s\n' "${SOURCE_LINE}" >> "${BASHRC}"
fi

GZ_LINE="export GZ_SIM_RESOURCE_PATH=\"${WORLD_SHARE}:\${GZ_SIM_RESOURCE_PATH:-}\""
if ! grep -Fq "${WORLD_SHARE}" "${BASHRC}"; then
    printf '%s\n' "${GZ_LINE}" >> "${BASHRC}"
fi
export GZ_SIM_RESOURCE_PATH="${WORLD_SHARE}:${GZ_SIM_RESOURCE_PATH:-}"

if [[ "${SKIP_DRY_RUN}" -eq 0 ]]; then
    log_info "Step 6/6: Running ROS 2 dry_run smoke test on yard_inventory_world.sdf..."
    TMP_LOG_DIR="$(mktemp -d)"
    LAUNCH_RC=0
    timeout --signal=SIGINT 25 \
        ros2 launch yard_inventory_drone yard_scan.launch.py \
        dry_run:=true \
        > "${TMP_LOG_DIR}/dry_run.log" 2>&1 || LAUNCH_RC=$?
    cat "${TMP_LOG_DIR}/dry_run.log"
    FOUND_DONE=0
    if grep -Fq "DRY_RUN completed." "${TMP_LOG_DIR}/dry_run.log"; then
        FOUND_DONE=1
    fi
    rm -rf "${TMP_LOG_DIR}"
    if [[ "${LAUNCH_RC}" -ne 0 && "${LAUNCH_RC}" -ne 124 && "${LAUNCH_RC}" -ne 130 ]]; then
        log_err "dry_run launch exited unexpectedly with code ${LAUNCH_RC}."
        exit "${LAUNCH_RC}"
    fi
    if [[ "${FOUND_DONE}" -ne 1 ]]; then
        log_warn "Did not observe 'DRY_RUN completed.' within 25s; check logs above."
    fi
else
    log_info "Step 6/6: Skipped dry_run smoke test (--skip-dry-run)."
fi

log_info "Installation complete!"
log_info "Next steps in Leet Robotics:"
log_info "  source ~/.bashrc"
log_info "  ros2 launch yard_inventory_drone yard_scan.launch.py dry_run:=true"
log_info "  # Or with PX4 SITL + Gazebo Harmonic running:"
log_info "  ros2 launch yard_inventory_drone yard_scan.launch.py"
