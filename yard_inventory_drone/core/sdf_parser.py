"""Gazebo Harmonic SDF (.sdf) parser converting 3D world models into a v0 YardMap.

Extracts spherical origin, home pad, parking slots (rotated footprints),
obstacles (boxes and cylinders with heights), and restricted zones directly from
standard SDF XML using the Python standard library.
"""

from __future__ import annotations

import math
from pathlib import Path
import re
from typing import List, Optional, Tuple, Union
import xml.etree.ElementTree as ET

from .models import (
    GeoOrigin,
    NoFlyZone,
    ObstacleZone,
    ParkingSlot,
    Point2D,
    PoseEnu,
    YardMap,
)

PathLike = Union[str, Path]

_VEHICLE_PREFIXES = ('car_', 'motorbike_', 'moto_', 'vehicle_', 'slot_')
_GROUND_KEYWORDS = ('asphalt', 'ground', 'terrain', 'floor')
_HOME_KEYWORDS = ('home_pad', 'helipad', 'launch_pad', 'takeoff_pad')
_NFZ_KEYWORDS = ('no_fly', 'nfz', 'restricted')
_BUILDING_KEYWORDS = ('warehouse', 'building', 'factory', 'office', 'shed')
_TAG_ID_PATTERN = re.compile(r'tag36h11_(\d+)', re.IGNORECASE)


def _parse_pose(elem: Optional[ET.Element]) -> Tuple[float, float, float, float, float, float]:
    """Parse an SDF '<pose>x y z r p y</pose>' element into 6 floats (zeros if absent)."""
    if elem is None or not elem.text:
        return (0.0, 0.0, 0.0, 0.0, 0.0, 0.0)
    parts = [float(token) for token in elem.text.strip().split()]
    while len(parts) < 6:
        parts.append(0.0)
    return (parts[0], parts[1], parts[2], parts[3], parts[4], parts[5])


def _rotated_rect_polygon(
    center_e: float, center_n: float, size_x: float, size_y: float, yaw_rad: float
) -> List[Point2D]:
    """Construct a 4-vertex ENU polygon for a box rotated around Z by yaw_rad (CCW in ENU)."""
    hx = size_x * 0.5
    hy = size_y * 0.5
    cos_y = math.cos(yaw_rad)
    sin_y = math.sin(yaw_rad)
    local_corners = [(-hx, -hy), (hx, -hy), (hx, hy), (-hx, hy)]
    return [
        Point2D(
            east_m=round(center_e + lx * cos_y - ly * sin_y, 4),
            north_m=round(center_n + lx * sin_y + ly * cos_y, 4),
        )
        for lx, ly in local_corners
    ]


def _octagon_polygon(center_e: float, center_n: float, radius: float) -> List[Point2D]:
    """Approximate a circular cylinder footprint as an 8-vertex ENU polygon."""
    r = max(radius, 0.05)
    return [
        Point2D(
            east_m=round(center_e + r * math.cos(i * math.pi / 4.0), 4),
            north_m=round(center_n + r * math.sin(i * math.pi / 4.0), 4),
        )
        for i in range(8)
    ]


def _extract_primary_geometry(
    model_elem: ET.Element,
) -> Tuple[Optional[str], Tuple[float, ...], Tuple[float, float, float]]:
    """Find the first collision/visual box, cylinder, or plane geometry and its local offset."""
    candidates: List[ET.Element] = []
    for link in model_elem.findall('link'):
        candidates.extend(link.findall('collision'))
        candidates.extend(link.findall('visual'))

    for node in candidates:
        geom = node.find('geometry')
        if geom is None:
            continue
        lx, ly, lz, _, _, _ = _parse_pose(node.find('pose'))
        box = geom.find('box')
        if box is not None:
            size_elem = box.find('size')
            if size_elem is not None and size_elem.text:
                sx, sy, sz = (float(v) for v in size_elem.text.strip().split()[:3])
                return ('box', (sx, sy, sz), (lx, ly, lz))
        cyl = geom.find('cylinder')
        if cyl is not None:
            r_elem = cyl.find('radius')
            l_elem = cyl.find('length')
            if r_elem is not None and l_elem is not None and r_elem.text and l_elem.text:
                return ('cylinder', (float(r_elem.text), float(l_elem.text)), (lx, ly, lz))
        plane = geom.find('plane')
        if plane is not None:
            return ('plane', (), (lx, ly, lz))
    return (None, (), (0.0, 0.0, 0.0))


def _parse_origin(world_elem: ET.Element) -> Optional[GeoOrigin]:
    sc = world_elem.find('spherical_coordinates')
    if sc is None:
        return None
    lat = sc.findtext('latitude_deg')
    lon = sc.findtext('longitude_deg')
    elev = sc.findtext('elevation')
    if lat is None or lon is None:
        return None
    return GeoOrigin(lat=float(lat), lon=float(lon), alt_m=float(elev) if elev else 0.0)


def _compute_boundary(
    home: PoseEnu,
    slots: List[ParkingSlot],
    obstacles: List[ObstacleZone],
    nfzs: List[NoFlyZone],
    padding_m: float = 5.0,
) -> List[Point2D]:
    """Build a bounding-box yard boundary enclosing home, all slots, and surrounding zones."""
    easts = [home.east_m]
    norths = [home.north_m]
    for slot in slots:
        easts.extend(pt.east_m for pt in slot.polygon)
        norths.extend(pt.north_m for pt in slot.polygon)
    for zone in list(obstacles) + list(nfzs):
        easts.extend(pt.east_m for pt in zone.polygon)
        norths.extend(pt.north_m for pt in zone.polygon)

    min_e = round(min(easts) - padding_m, 3)
    max_e = round(max(easts) + padding_m, 3)
    min_n = round(min(norths) - padding_m, 3)
    max_n = round(max(norths) + padding_m, 3)
    return [
        Point2D(east_m=min_e, north_m=min_n),
        Point2D(east_m=max_e, north_m=min_n),
        Point2D(east_m=max_e, north_m=max_n),
        Point2D(east_m=min_e, north_m=max_n),
    ]


def _classify_vehicle_slot(
    name: str,
    pose: Tuple[float, float, float, float, float, float],
    geom_type: Optional[str],
    dims: Tuple[float, ...],
) -> ParkingSlot:
    mx, my, _, _, _, yaw_rad = pose
    lower = name.lower()
    is_moto = lower.startswith(('motorbike_', 'moto_'))
    if geom_type == 'box':
        # Pad chassis slightly into a parking bay without overlapping 2.5m-spaced adjacent rows
        bay_x = min(dims[0] + 0.40, 4.90) if not is_moto else min(dims[0] + 0.20, 2.00)
        bay_y = min(dims[1] + 0.50, 2.40) if not is_moto else min(dims[1] + 0.20, 1.00)
    else:
        bay_x, bay_y = (2.0, 1.0) if is_moto else (4.9, 2.4)

    polygon = _rotated_rect_polygon(mx, my, bay_x, bay_y, yaw_rad)
    return ParkingSlot(
        slot_id=name,
        vehicle_type='motorbike' if is_moto else 'car',
        polygon=polygon,
        center=Point2D(east_m=round(mx, 4), north_m=round(my, 4)),
    )


def load_yard_map_from_sdf(sdf_path: PathLike, boundary_padding_m: float = 5.0) -> YardMap:
    """Parse a Gazebo Harmonic SDF world file into a validated YardMap in Local ENU."""
    path = Path(sdf_path)
    if not path.is_file():
        raise FileNotFoundError(f'SDF world file not found: {path}')

    root = ET.parse(path).getroot()
    world = root.find('world')
    if world is None:
        raise ValueError(f'No <world> element found in SDF file: {path}')

    yard_id = world.attrib.get('name') or path.stem
    origin = _parse_origin(world)
    home = PoseEnu(east_m=0.0, north_m=0.0, alt_m=0.0, yaw_deg=0.0)
    slots: List[ParkingSlot] = []
    obstacles: List[ObstacleZone] = []
    no_fly_zones: List[NoFlyZone] = []

    for model in world.findall('model'):
        name = model.attrib.get('name', '').strip()
        if not name:
            continue
        lower = name.lower()
        pose = _parse_pose(model.find('pose'))
        mx, my, mz, _, _, yaw_rad = pose
        geom_type, dims, (_, _, lz) = _extract_primary_geometry(model)

        if any(kw in lower for kw in _HOME_KEYWORDS):
            home = PoseEnu(
                east_m=round(mx, 4),
                north_m=round(my, 4),
                alt_m=0.0,
                yaw_deg=round(math.degrees(yaw_rad), 2),
            )
            continue

        if geom_type == 'plane' or any(kw in lower for kw in _GROUND_KEYWORDS):
            continue

        if lower.startswith(_VEHICLE_PREFIXES):
            slots.append(_classify_vehicle_slot(name, pose, geom_type, dims))
            continue

        if geom_type == 'box':
            poly = _rotated_rect_polygon(mx, my, dims[0], dims[1], yaw_rad)
            top_height = max(0.5, mz + lz + dims[2] * 0.5)
        elif geom_type == 'cylinder':
            poly = _octagon_polygon(mx, my, dims[0])
            top_height = max(0.5, mz + lz + dims[1] * 0.5)
        else:
            continue

        if any(kw in lower for kw in _NFZ_KEYWORDS):
            no_fly_zones.append(
                NoFlyZone(zone_id=name, name=name, polygon=poly, safety_margin_m=3.0)
            )
        else:
            margin = 3.0 if any(kw in lower for kw in _BUILDING_KEYWORDS) else 2.0
            obstacles.append(
                ObstacleZone(
                    zone_id=name,
                    name=name,
                    polygon=poly,
                    height_m=round(top_height, 3),
                    safety_margin_m=margin,
                )
            )

    if not slots:
        raise ValueError(f'No parking slot / vehicle models found in SDF file: {path}')

    boundary = _compute_boundary(home, slots, obstacles, no_fly_zones, padding_m=boundary_padding_m)
    return YardMap(
        yard_id=yard_id,
        crs='LOCAL_ENU',
        origin=origin,
        home_position=home,
        boundary=boundary,
        slots=slots,
        obstacles=obstacles,
        no_fly_zones=no_fly_zones,
    )


def extract_sdf_tag_placements(sdf_path: PathLike) -> List[Tuple[str, float, float, Optional[int]]]:
    """Extract (model_name, tag_east_m, tag_north_m, apriltag_id) from SDF vehicle models.

    Used exclusively by the local synthetic camera renderer to place visual tags
    at the exact physical locations defined in Gazebo without leaking ground truth
    into perception or slot assignment.
    """
    path = Path(sdf_path)
    root = ET.parse(path).getroot()
    world = root.find('world')
    if world is None:
        return []

    placements: List[Tuple[str, float, float, Optional[int]]] = []
    for model in world.findall('model'):
        name = model.attrib.get('name', '').strip()
        if not name.lower().startswith(_VEHICLE_PREFIXES):
            continue
        mx, my, _, _, _, yaw_rad = _parse_pose(model.find('pose'))
        cos_y = math.cos(yaw_rad)
        sin_y = math.sin(yaw_rad)

        tag_found = False
        for visual in model.findall('.//visual'):
            albedo = visual.findtext('.//albedo_map') or ''
            match = _TAG_ID_PATTERN.search(albedo)
            if not match:
                continue
            tag_id = int(match.group(1))
            vx, vy, _, _, _, _ = _parse_pose(visual.find('pose'))
            world_e = mx + vx * cos_y - vy * sin_y
            world_n = my + vx * sin_y + vy * cos_y
            placements.append((name, round(world_e, 4), round(world_n, 4), tag_id))
            tag_found = True
            break

        if not tag_found:
            placements.append((name, round(mx, 4), round(my, 4), None))
    return placements
