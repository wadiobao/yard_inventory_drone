"""Domain models for preloaded yard maps, pre-drawn flight routes, and reconciliation.

All spatial fields use Local ENU meters (east_m, north_m, alt_m) and compass yaw
(clockwise degrees from North) so map files, PX4 NED conversion, and camera
projection share a single unambiguous contract.
"""

from __future__ import annotations

from enum import Enum
from typing import Dict, List, Literal, Optional, Tuple

from pydantic import BaseModel, Field, field_validator, model_validator


class Point2D(BaseModel):
    """2D metric coordinate in Local ENU (East = +X, North = +Y)."""

    east_m: float
    north_m: float


class GeoOrigin(BaseModel):
    """WGS84 reference anchor retained for future RTK/NTRIP georeferencing."""

    lat: float = Field(..., ge=-90.0, le=90.0)
    lon: float = Field(..., ge=-180.0, le=180.0)
    alt_m: float = 0.0


class PoseEnu(BaseModel):
    """Drone pose in Local ENU with compass heading (0 deg = North, 90 deg = East)."""

    east_m: float
    north_m: float
    alt_m: float
    yaw_deg: float = 0.0


class CameraModel(BaseModel):
    """Nadir pinhole intrinsics needed to project image pixels to vehicle roof plane."""

    focal_length_px: float = Field(1100.0, gt=0.0)
    ground_elevation_m: float = 0.0
    vehicle_height_m: float = Field(1.3, ge=0.0)


class ParkingSlot(BaseModel):
    """Single surveyed parking bay on the yard map."""

    slot_id: str = Field(..., min_length=1)
    vehicle_type: Literal['car', 'motorbike']
    polygon: List[Point2D] = Field(..., min_length=3)
    center: Optional[Point2D] = None

    @model_validator(mode='after')
    def _populate_default_center(self) -> 'ParkingSlot':
        if self.center is None:
            count = len(self.polygon)
            self.center = Point2D(
                east_m=sum(pt.east_m for pt in self.polygon) / count,
                north_m=sum(pt.north_m for pt in self.polygon) / count,
            )
        return self


class ObstacleZone(BaseModel):
    """Physical obstacle (canopy, pole, shed) that constrains flight below its top."""

    zone_id: str = Field(..., min_length=1)
    name: str = ''
    polygon: List[Point2D] = Field(..., min_length=3)
    height_m: float = Field(..., gt=0.0)
    safety_margin_m: float = Field(2.0, ge=0.0)


class NoFlyZone(BaseModel):
    """Restricted airspace requiring horizontal clearance up to max_altitude_m (or infinity)."""

    zone_id: str = Field(..., min_length=1)
    name: str = ''
    polygon: List[Point2D] = Field(..., min_length=3)
    safety_margin_m: float = Field(3.0, ge=0.0)
    max_altitude_m: Optional[float] = Field(None, gt=0.0)


class YardMap(BaseModel):
    """Preloaded static yard layout (boundary, slots, obstacles, no-fly zones)."""

    yard_id: str = Field(..., min_length=1)
    crs: Literal['LOCAL_ENU'] = 'LOCAL_ENU'
    origin: Optional[GeoOrigin] = None
    home_position: PoseEnu
    boundary: List[Point2D] = Field(..., min_length=3)
    slots: List[ParkingSlot] = Field(..., min_length=1)
    obstacles: List[ObstacleZone] = Field(default_factory=list)
    no_fly_zones: List[NoFlyZone] = Field(default_factory=list)

    @field_validator('slots')
    @classmethod
    def _validate_unique_slot_ids(cls, slots: List[ParkingSlot]) -> List[ParkingSlot]:
        seen = set()
        for slot in slots:
            if slot.slot_id in seen:
                raise ValueError(f'Duplicate slot_id in yard map: {slot.slot_id}')
            seen.add(slot.slot_id)
        return slots


class Waypoint(BaseModel):
    """Single pre-drawn navigation point along a flight route."""

    wp_id: str = Field(..., min_length=1)
    east_m: float
    north_m: float
    alt_m: Optional[float] = Field(None, gt=0.0)
    yaw_deg: float = 0.0
    gimbal_pitch_deg: float = Field(-90.0, ge=-90.0, le=0.0)
    speed_mps: Optional[float] = Field(None, gt=0.0)
    action: Literal['fly_through', 'hover_capture'] = 'fly_through'
    hover_sec: float = Field(0.0, ge=0.0)
    target_slots: List[str] = Field(default_factory=list)


class FlightRoute(BaseModel):
    """Pre-drawn flight path targeting a specific preloaded YardMap."""

    route_id: str = Field(..., min_length=1)
    yard_id: str = Field(..., min_length=1)
    default_speed_mps: float = Field(3.0, gt=0.0)
    default_altitude_m: float = Field(12.0, gt=0.0)
    waypoints: List[Waypoint] = Field(..., min_length=1)

    @field_validator('waypoints')
    @classmethod
    def _validate_unique_wp_ids(cls, waypoints: List[Waypoint]) -> List[Waypoint]:
        seen = set()
        for wp in waypoints:
            if wp.wp_id in seen:
                raise ValueError(f'Duplicate wp_id in flight route: {wp.wp_id}')
            seen.add(wp.wp_id)
        return waypoints

    def resolved_altitude(self, wp: Waypoint) -> float:
        """Return waypoint altitude falling back to route default so callers avoid None checks."""
        return wp.alt_m if wp.alt_m is not None else self.default_altitude_m

    def resolved_speed(self, wp: Waypoint) -> float:
        """Return waypoint cruise speed falling back to route default."""
        return wp.speed_mps if wp.speed_mps is not None else self.default_speed_mps


class ExpectedVehicle(BaseModel):
    """Vehicle expected in the current yard when the GP inventory batch is locked."""

    vin: str = Field(..., min_length=1)
    expected_slot_id: str = Field(..., min_length=1)
    vehicle_type: Literal['car', 'motorbike'] = 'car'
    plate: Optional[str] = None
    qr_code: Optional[str] = None
    apriltag_id: Optional[int] = None


class CatalogVehicle(BaseModel):
    """Vehicle registered in the global GSM fleet used to distinguish wrong-yard vs external."""

    vin: str = Field(..., min_length=1)
    home_yard_id: str = Field(..., min_length=1)
    vehicle_type: Literal['car', 'motorbike'] = 'car'
    plate: Optional[str] = None
    qr_code: Optional[str] = None
    apriltag_id: Optional[int] = None


class ExpectedSnapshot(BaseModel):
    """Frozen GP inventory snapshot captured at batch start (prevents mid-flight drift, Case 19)."""

    batch_id: str = Field(..., min_length=1)
    yard_id: str = Field(..., min_length=1)
    locked_at: str = Field(..., min_length=1)
    expected_vehicles: List[ExpectedVehicle] = Field(default_factory=list)
    system_catalog: List[CatalogVehicle] = Field(default_factory=list)


class VehicleDetection(BaseModel):
    """Raw visual marker detection in image pixel coordinates prior to georeferencing."""

    source_type: Literal['apriltag', 'qr', 'ocr']
    raw_code: str = Field(..., min_length=1)
    center_u: float
    center_v: float
    center_dist_px: float = Field(..., ge=0.0)
    corners: List[Tuple[float, float]] = Field(default_factory=list)
    confidence: float = Field(1.0, ge=0.0, le=1.0)


class GeoreferencedSighting(BaseModel):
    """Single projected sighting of a vehicle marker in Local ENU."""

    source_type: Literal['apriltag', 'qr', 'ocr']
    raw_code: str = Field(..., min_length=1)
    world_east_m: float
    world_north_m: float
    center_dist_px: float = Field(..., ge=0.0)
    drone_alt_m: float
    gsd_m_per_px: float
    rtk_ok: bool = True
    position_std_m: float = Field(0.05, ge=0.0)
    timestamp_utc: str = ''
    waypoint_id: Optional[str] = None


class SlotAssignmentRecord(BaseModel):
    """Consolidated best sighting for one observed marker/location after slot matching."""

    source_type: Literal['apriltag', 'qr', 'ocr']
    raw_code: str
    world_east_m: float
    world_north_m: float
    center_dist_px: float
    drone_alt_m: float
    gsd_m_per_px: float
    sightings: int = 1
    assigned_slot_id: Optional[str] = None
    assignment_reason: str = 'OK'
    rtk_ok: bool = True
    duplicate_location_conflict: bool = False


class ReconciliationStatus(str, Enum):
    """Unified 6-state inventory reconciliation taxonomy shared between drone and operator app."""

    KHOP = 'KHOP'
    SAI_O = 'SAI_O'
    THIEU = 'THIEU'
    LAC_BAI = 'LAC_BAI'
    NGOAI_GSM = 'NGOAI_GSM'
    CHUA_XAC_DINH = 'CHUA_XAC_DINH'


class ReconciliationItem(BaseModel):
    """One reconciled inventory finding linked to a VIN (when known) and slot evidence."""

    status: ReconciliationStatus
    vin: Optional[str] = None
    raw_codes: List[str] = Field(default_factory=list)
    expected_slot_id: Optional[str] = None
    observed_slot_ids: List[str] = Field(default_factory=list)
    home_yard_id: Optional[str] = None
    needs_manual_verification: bool = False
    alert_gp: bool = False
    reason: str = ''


class ReconciliationReport(BaseModel):
    """Batch-level reconciliation output summarizing all 6 states and operational KPIs."""

    batch_id: str
    yard_id: str
    generated_at_utc: str
    total_slots: int
    covered_slots: int
    slot_coverage_pct: float
    summary_counts: Dict[str, int]
    manual_verification_count: int
    gp_alert_count: int
    items: List[ReconciliationItem]


class RouteValidationViolation(BaseModel):
    """Single safety or schema violation blocking pre-flight execution."""

    code: str
    severity: Literal['error', 'warning'] = 'error'
    waypoint_id: Optional[str] = None
    segment: Optional[str] = None
    zone_id: Optional[str] = None
    message: str


class RouteValidationResult(BaseModel):
    """Aggregate pre-flight route safety check result and mission distance/duration estimate."""

    is_valid: bool
    total_distance_m: float
    estimated_duration_sec: float
    estimated_battery_pct: float
    violations: List[RouteValidationViolation] = Field(default_factory=list)
