"""2D metric geometry, ENU/NED frame conversions, and nadir pinhole projection.

Implemented with pure standard-library math so route safety checks and pixel
projection behave identically on Windows dev machines and ROS 2 Jazzy targets
without native GIS binary dependencies.
"""

from __future__ import annotations

import math
from typing import Sequence, Tuple

from .models import CameraModel, Point2D, PoseEnu

_EPSILON = 1e-9


def enu_to_ned(east_m: float, north_m: float, alt_m: float) -> Tuple[float, float, float]:
    """Convert Local ENU (East, North, Up) meters to PX4 Local NED (North, East, Down)."""
    return (float(north_m), float(east_m), -float(alt_m))


def ned_to_enu(north_m: float, east_m: float, down_m: float) -> Tuple[float, float, float]:
    """Convert PX4 Local NED (North, East, Down) meters to Local ENU (East, North, Up)."""
    return (float(east_m), float(north_m), -float(down_m))


def yaw_to_quaternion(yaw_rad: float) -> Tuple[float, float, float, float]:
    """Encode planar yaw angle (radians) into an (x, y, z, w) quaternion."""
    half = yaw_rad * 0.5
    return (0.0, 0.0, math.sin(half), math.cos(half))


def quaternion_to_yaw_rad(x: float, y: float, z: float, w: float) -> float:
    """Decode planar yaw angle (radians) from an (x, y, z, w) quaternion."""
    siny_cosp = 2.0 * (w * z + x * y)
    cosy_cosp = 1.0 - 2.0 * (y * y + z * z)
    return math.atan2(siny_cosp, cosy_cosp)


def distance_2d(a: Point2D, b: Point2D) -> float:
    """Compute Euclidean horizontal distance in meters between two ENU points."""
    return math.hypot(a.east_m - b.east_m, a.north_m - b.north_m)


def effective_nadir_gsd(drone_alt_m: float, camera: CameraModel) -> float:
    """Compute meters-per-pixel on the vehicle roof plane for a nadir camera."""
    height_above_target = max(0.5, drone_alt_m - camera.ground_elevation_m - camera.vehicle_height_m)
    return height_above_target / camera.focal_length_px


def project_nadir_pixel_to_enu(
    pixel_uv: Tuple[float, float],
    image_size_wh: Tuple[int, int],
    pose_enu: PoseEnu,
    camera: CameraModel,
) -> Tuple[float, float, float, float]:
    """Project a nadir image pixel (u, v) to ENU world coordinates.

    Uses compass heading (0 deg = North/+Y, clockwise = East/+X) to match PX4
    NED yaw telemetry and existing ROS 2 node conventions.
    Returns (world_east_m, world_north_m, center_dist_px, gsd_m_per_px).
    """
    u, v = pixel_uv
    img_w, img_h = image_size_wh
    gsd = effective_nadir_gsd(pose_enu.alt_m, camera)

    u0 = img_w * 0.5
    v0 = img_h * 0.5
    dx_cam = (u - u0) * gsd
    dy_cam = (v0 - v) * gsd

    yaw_rad = math.radians(pose_enu.yaw_deg)
    cos_y = math.cos(yaw_rad)
    sin_y = math.sin(yaw_rad)
    world_east = pose_enu.east_m + dx_cam * cos_y + dy_cam * sin_y
    world_north = pose_enu.north_m - dx_cam * sin_y + dy_cam * cos_y
    center_dist = math.hypot(u - u0, v - v0)
    return (world_east, world_north, center_dist, gsd)


def project_enu_to_nadir_pixel(
    world_pt: Point2D,
    image_size_wh: Tuple[int, int],
    pose_enu: PoseEnu,
    camera: CameraModel,
) -> Tuple[float, float]:
    """Inverse nadir projection from ENU meters to camera pixel (u, v).

    Used for synthetic nadir frame rendering and drawing yard map overlays so
    simulated imagery shares exact geometry with perception.
    """
    img_w, img_h = image_size_wh
    gsd = effective_nadir_gsd(pose_enu.alt_m, camera)
    de = world_pt.east_m - pose_enu.east_m
    dn = world_pt.north_m - pose_enu.north_m

    yaw_rad = math.radians(pose_enu.yaw_deg)
    cos_y = math.cos(yaw_rad)
    sin_y = math.sin(yaw_rad)
    dx_cam = de * cos_y - dn * sin_y
    dy_cam = de * sin_y + dn * cos_y

    u = img_w * 0.5 + dx_cam / gsd
    v = img_h * 0.5 - dy_cam / gsd
    return (u, v)


def distance_point_to_segment(pt: Point2D, seg_a: Point2D, seg_b: Point2D) -> float:
    """Return shortest Euclidean distance from a point to a closed line segment."""
    ab_x = seg_b.east_m - seg_a.east_m
    ab_y = seg_b.north_m - seg_a.north_m
    ab_len_sq = ab_x * ab_x + ab_y * ab_y
    if ab_len_sq <= _EPSILON:
        return distance_2d(pt, seg_a)

    ap_x = pt.east_m - seg_a.east_m
    ap_y = pt.north_m - seg_a.north_m
    t = max(0.0, min(1.0, (ap_x * ab_x + ap_y * ab_y) / ab_len_sq))
    proj_x = seg_a.east_m + t * ab_x
    proj_y = seg_a.north_m + t * ab_y
    return math.hypot(pt.east_m - proj_x, pt.north_m - proj_y)


def _point_on_segment(pt: Point2D, seg_a: Point2D, seg_b: Point2D) -> bool:
    return distance_point_to_segment(pt, seg_a, seg_b) <= 1e-6


def point_in_polygon(pt: Point2D, polygon: Sequence[Point2D]) -> bool:
    """Return True if pt lies inside or on the boundary of a simple 2D polygon."""
    count = len(polygon)
    if count < 3:
        return False

    inside = False
    for idx in range(count):
        a = polygon[idx]
        b = polygon[(idx + 1) % count]
        if _point_on_segment(pt, a, b):
            return True

        intersects_ray = (a.north_m > pt.north_m) != (b.north_m > pt.north_m)
        if intersects_ray:
            cross_x = a.east_m + (pt.north_m - a.north_m) * (b.east_m - a.east_m) / (
                b.north_m - a.north_m
            )
            if pt.east_m < cross_x:
                inside = not inside
    return inside


def _cross_2d(origin: Point2D, a: Point2D, b: Point2D) -> float:
    return (a.east_m - origin.east_m) * (b.north_m - origin.north_m) - (
        a.north_m - origin.north_m
    ) * (b.east_m - origin.east_m)


def segments_intersect(a1: Point2D, a2: Point2D, b1: Point2D, b2: Point2D) -> bool:
    """Return True if closed segments [a1, a2] and [b1, b2] touch or cross."""
    d1 = _cross_2d(a1, a2, b1)
    d2 = _cross_2d(a1, a2, b2)
    d3 = _cross_2d(b1, b2, a1)
    d4 = _cross_2d(b1, b2, a2)

    if ((d1 > _EPSILON and d2 < -_EPSILON) or (d1 < -_EPSILON and d2 > _EPSILON)) and (
        (d3 > _EPSILON and d4 < -_EPSILON) or (d3 < -_EPSILON and d4 > _EPSILON)
    ):
        return True

    return (
        _point_on_segment(b1, a1, a2)
        or _point_on_segment(b2, a1, a2)
        or _point_on_segment(a1, b1, b2)
        or _point_on_segment(a2, b1, b2)
    )


def min_distance_point_to_polygon(pt: Point2D, polygon: Sequence[Point2D]) -> float:
    """Return 0.0 if pt is inside polygon, else shortest distance to its edges."""
    if point_in_polygon(pt, polygon):
        return 0.0
    count = len(polygon)
    return min(
        distance_point_to_segment(pt, polygon[i], polygon[(i + 1) % count])
        for i in range(count)
    )


def _distance_segment_to_segment(
    a1: Point2D, a2: Point2D, b1: Point2D, b2: Point2D
) -> float:
    if segments_intersect(a1, a2, b1, b2):
        return 0.0
    return min(
        distance_point_to_segment(a1, b1, b2),
        distance_point_to_segment(a2, b1, b2),
        distance_point_to_segment(b1, a1, a2),
        distance_point_to_segment(b2, a1, a2),
    )


def min_distance_segment_to_polygon(
    seg_a: Point2D, seg_b: Point2D, polygon: Sequence[Point2D]
) -> float:
    """Return 0.0 if segment touches/enters polygon, else shortest clearance in meters.

    Used by pre-flight route validation to catch straight legs that slice through
    a no-fly zone or safety buffer even when both endpoints sit outside.
    """
    if point_in_polygon(seg_a, polygon) or point_in_polygon(seg_b, polygon):
        return 0.0
    count = len(polygon)
    return min(
        _distance_segment_to_segment(seg_a, seg_b, polygon[i], polygon[(i + 1) % count])
        for i in range(count)
    )
