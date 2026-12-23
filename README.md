# yard_inventory_drone (ROS 2 Jazzy + PX4 + Gazebo + AprilTag)

Package ROS 2 mẫu cho bài toán **drone tự hành kiểm kê bãi đỗ ô tô**, thiết kế để chạy trực tiếp trong **Leet Robotics Workspaces** (đã cài sẵn ROS 2 Jazzy, PX4 1.17, Gazebo Harmonic, MAVSDK, OpenCV, `cv_bridge`).

## Cấu trúc thư mục
- `package.xml`, `setup.py`, `setup.cfg`: Khai báo ROS 2 `ament_python` package.
- `config/yard_params.yaml`: Tham số bãi xe, độ cao bay, cổng MAVSDK và thông số quy chiếu camera Nadir.
- `yard_inventory_drone/mission_node.py`: Tự sinh tuyến bay lưới (lawnmower), kết nối PX4 qua MAVSDK, giám sát pin (tự RTL khi pin thấp) và phát tọa độ `/yard_inventory/drone_pose`.
- `yard_inventory_drone/perception_node.py`: Đọc ảnh `/camera/image_raw`, giải mã **AprilTag** (`DICT_APRILTAG_36h11` tích hợp trong OpenCV), quy chiếu pixel sang tọa độ thực tế `(East, North)` theo quy tắc **ưu tiên khung hình gần tâm ảnh nhất**, phát ảnh debug lên `/yard_inventory/debug_image` (xem trên Foxglove) và xuất `yard_inventory_results.csv`.
- `launch/yard_scan.launch.py`: Chạy song song cả 2 node.

## 1. Đẩy lên GitHub từ máy cá nhân
```bash
unzip yard_inventory_drone_ros2.zip
cd yard_inventory_drone
git init && git add . && git commit -m "Initial ROS 2 yard inventory package"
git branch -M main
git remote add origin https://github.com/<user>/<ten_repo>.git
git push -u origin main
```

## 2. Clone và build trong Leet Robotics Workspaces
Mở terminal trong VS Code trên Leet Robotics:
```bash
git clone https://github.com/<user>/<ten_repo>.git ~/ros2_ws/src/yard_inventory_drone
cd ~/ros2_ws
rosdep install --from-paths src -y -i
colcon build --packages-select yard_inventory_drone
source install/setup.bash
```

## 3. Chạy thử
- **Test nhanh không cần bật PX4 (Dry Run):**
  ```bash
  ros2 launch yard_inventory_drone yard_scan.launch.py dry_run:=true
  ```
- **Chạy thật với PX4 SITL + Gazebo Harmonic trong Leet Robotics:**
  1. Khởi chạy PX4 SITL + Gazebo theo hướng dẫn *Flight Drones* có sẵn trong Leet Robotics (cổng mặc định `udpin://0.0.0.0:14540`).
  2. Chạy package kiểm kê:
     ```bash
     ros2 launch yard_inventory_drone yard_scan.launch.py
     ```
  3. Mở panel **Foxglove** xem topic `/yard_inventory/debug_image` và kiểm tra file kết quả `yard_inventory_results.csv`.
