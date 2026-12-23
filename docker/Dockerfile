# Local Windows/Linux Docker image for yard_inventory_drone v0
# Bundles official PX4 SITL + Gazebo Harmonic + ROS 2 Jazzy with noVNC web desktop (:6080)
# so 3D Gazebo GUI and live AprilTag debug frames open directly in a browser without X11 setup.

FROM px4io/px4-sitl-gazebo-ros2:latest

ENV DEBIAN_FRONTEND=noninteractive \
    ROS_DISTRO=jazzy \
    DISPLAY=:1 \
    LIBGL_ALWAYS_SOFTWARE=1

RUN apt-get update && apt-get install -y --no-install-recommends \
    ros-jazzy-cv-bridge \
    ros-jazzy-ros-gz-bridge \
    ros-jazzy-rqt-image-view \
    xvfb \
    x11vnc \
    novnc \
    websockify \
    fluxbox \
    xterm \
    libgl1-mesa-dri \
    mesa-utils \
    && rm -rf /var/lib/apt/lists/*

RUN pip3 install --no-cache-dir --break-system-packages --retries 5 --timeout 60 \
    pydantic \
    "mavsdk>=2.0,<4.0" \
    PyYAML \
    "numpy<2" \
    "opencv-python-headless==4.10.0.84"

WORKDIR /ros2_ws
COPY . /ros2_ws/src/yard_inventory_drone

RUN bash -c "source /opt/ros/jazzy/setup.bash && colcon build --packages-select yard_inventory_drone"

COPY docker/start_sim.sh /usr/local/bin/start_sim.sh
RUN chmod +x /usr/local/bin/start_sim.sh

RUN mkdir -p /output
WORKDIR /output

EXPOSE 6080 14550/udp

ENTRYPOINT ["/usr/local/bin/start_sim.sh"]
