# yard_inventory_drone (v0 — ROS 2 Jazzy + PX4 + Gazebo Harmonic + AprilTag/QR)

Package ROS 2 kiểm kê bãi đỗ xe bằng drone theo kịch bản **v0: bay trên bản đồ nạp sẵn (`.sdf` / `.yaml`) và đường bay vẽ sẵn**, hỗ trợ kiểm tra an toàn vùng cấm/vật cản, nhận diện kép **AprilTag + QR code**, gán ô đỗ, đối soát **6 trạng thái** theo VIN và ghi nhật ký bay JSON.

## Cấu trúc thư mục
- `yard_inventory_drone/core/`: Tầng lõi thuần Python (không phụ thuộc ROS 2 — chạy và test được trực tiếp trên Windows):
  - `models.py`, `geometry.py`, `io_loader.py`, `sdf_parser.py`, `route_validator.py`, `detectors.py`, `slot_assigner.py`, `reconciler.py`, `flight_logger.py`, `local_simulator.py`.
- `yard_inventory_drone/mission_node.py` & `perception_node.py`: Hai node ROS 2 mỏng dùng chung tầng `core/`.
- `yard_inventory_drone/worlds/`: Bản đồ Gazebo Harmonic `yard_inventory_world.sdf`, bộ 24 texture `textures/tag36h11_00..23.png` và `yard_ground_truth.csv`.
- `config/v0_sdf/`: Tuyến vẽ sẵn (`flight_route_sdf.yaml`) và snapshot đối soát (`expected_snapshot_sdf.yaml`) khớp với `yard_inventory_world.sdf`.
- `config/v0_demo/`: Bộ bản đồ/tuyến YAML 12 ô mẫu bao phủ đủ 6 trạng thái đối soát.
- `tests/`: Bộ 26 unit & integration tests (`python -m unittest discover -s tests -v`).

---

## 1. Chạy giả lập 3D Gazebo + PX4 + ROS 2 ngay trên Windows bằng Docker (Khuyên dùng)

Không cần cài WSL Ubuntu hay biên dịch PX4; chỉ cần bật **Docker Desktop**:
```powershell
docker compose up -d --build
```
- **Xem giao diện 3D Gazebo Harmonic & camera nhận diện trực tiếp trên trình duyệt:**
  `http://localhost:6080/vnc.html?autoconnect=true&resize=scale`
- **Theo dõi log bay theo thời gian thực:**
  ```powershell
  docker logs -f yard_inventory_sim
  ```
- **Xem kết quả kiểm kê tự động xuất ra máy Windows:**
  - `docker_sim_out/yard_inventory_results.csv`
  - `docker_sim_out/reconciliation_report.json`
  - `docker_sim_out/flight_log.json`
- **Dừng giả lập:**
  ```powershell
  docker compose down
  ```

---

## 2. Chạy mô phỏng Python siêu nhẹ trên Windows (không cần Docker / 3D)
```powershell
# Chạy toàn bộ 26 kiểm thử tự động
python -m unittest discover -s tests -p "test_*.py" -v

# Chạy mô phỏng toàn trình v0 trực tiếp trên bản đồ Gazebo .sdf
python -m yard_inventory_drone.core.local_simulator `
  --map yard_inventory_drone/worlds/yard_inventory_world.sdf `
  --route config/v0_sdf/flight_route_sdf.yaml `
  --snapshot config/v0_sdf/expected_snapshot_sdf.yaml `
  --output-dir build_v0_sdf_out `
  --save-debug-frames
```

---

## 2. Cài đặt & chạy trên Leet Robotics Workspaces (ROS 2 Jazzy + PX4 + Gazebo Harmonic)

### Bước 2.1: Cài đặt tự động bằng 1 lệnh (khuyên dùng)
Mở terminal trên **Leet Robotics Workspaces** và chạy đúng 1 dòng sau:
```bash
curl -fsSL https://raw.githubusercontent.com/wadiobao/yard_inventory_drone/v0/scripts/setup_leet_robotics.sh | bash
```
Script tự động thực hiện trọn gói:
- Clone (hoặc cập nhật) nhánh `v0` vào `~/ros2_ws/src/yard_inventory_drone`.
- Cài `pydantic`, `mavsdk`, `PyYAML` qua `leet-add pip`.
- Chạy 26 unit test (bao gồm kiểm chứng giải mã 24 ảnh texture AprilTag).
- Build `colcon build --packages-select yard_inventory_drone`.
- Tự cấu hình `source ~/ros2_ws/install/setup.bash` và `GZ_SIM_RESOURCE_PATH` vào `~/.bashrc`.
- Chạy kiểm chứng `ros2 launch yard_inventory_drone yard_scan.launch.py dry_run:=true`.

*(Tùy chọn xem trước trước khi cài: `curl -fsSL https://raw.githubusercontent.com/wadiobao/yard_inventory_drone/v0/scripts/setup_leet_robotics.sh | bash -s -- --dry-run-preview`)*

### Bước 2.2: Cài thủ công (nếu không dùng script)
```bash
mkdir -p ~/ros2_ws/src
cd ~/ros2_ws/src
git clone -b v0 https://github.com/wadiobao/yard_inventory_drone.git
cd ~/ros2_ws

# Cài phụ thuộc Python nếu môi trường chưa có sẵn
leet-add pip pydantic mavsdk PyYAML

rosdep install --from-paths src -y -i || true
colcon build --packages-select yard_inventory_drone
source install/setup.bash
```

### Bước 2.3: Chạy thử không cần PX4 (Dry Run theo tuyến vẽ sẵn trên bản đồ `.sdf`)
```bash
ros2 launch yard_inventory_drone yard_scan.launch.py dry_run:=true
```

### Bước 2.4: Chạy toàn trình với Gazebo Harmonic + PX4 SITL
1. **Khởi chạy Gazebo Harmonic nạp bản đồ `yard_inventory_world.sdf` cùng PX4 SITL** (đảm bảo đường dẫn `GZ_SIM_RESOURCE_PATH` trỏ tới thư mục `worlds` để Gazebo đọc `textures/tag36h11_*.png`):
   ```bash
   WORLD_DIR=$(ros2 pkg prefix yard_inventory_drone)/share/yard_inventory_drone/worlds
   export GZ_SIM_RESOURCE_PATH="$WORLD_DIR:${GZ_SIM_RESOURCE_PATH}"
   # Chạy PX4 SITL với model có camera nhìn xuống (ví dụ x500_mono_cam_down) trong world yard_inventory_world.sdf
   ```
2. **Cầu nối topic camera Gazebo sang ROS 2** (nếu topic camera Gazebo chưa được bridge sang `/camera/image_raw`):
   ```bash
   ros2 run ros_gz_bridge parameter_bridge \
     /world/yard_inventory_world/model/x500_mono_cam_down_0/link/camera_link/sensor/imager/image@sensor_msgs/msg/Image[gz.msgs.Image \
     --ros-args -r /world/yard_inventory_world/model/x500_mono_cam_down_0/link/camera_link/sensor/imager/image:=/camera/image_raw
   ```
3. **Chạy package kiểm kê (mặc định dùng `yard_inventory_world.sdf` + `flight_route_sdf.yaml`):**
   ```bash
   ros2 launch yard_inventory_drone yard_scan.launch.py
   ```
4. **Quan sát & kiểm tra kết quả:**
   - Mở **Foxglove** xem topic `/yard_inventory/debug_image` (hiện khung ô đỗ + mã AprilTag/QR + `slot_id`).
   - Kiểm tra 3 tệp đầu ra: `yard_inventory_results.csv`, `reconciliation_report.json`, `flight_log.json`.
