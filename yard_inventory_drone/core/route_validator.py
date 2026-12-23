"""Pre-flight safety validation for pre-drawn routes against a preloaded YardMap.

Collects every violation (yard mismatch, altitude limits, boundary exit,
no-fly-zone buffer intrusion, and low-clearance obstacle collision) across both
waypoints and connecting flight legs, including launch and RTL segments.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Tuple

from .geometry import distance_2d, min_distance_segment_to_polygon, point_in_polygon
from .models import (
    FlightRoute,
    Point2D,
    RouteValidationResult,
    RouteValidationViolation,
    YardMap,
)


@dataclass(frozen=True)
class SafetyLimits:
    """Operational safety envelope enforced before arming or executing a pre-drawn route."""

    min_altitude_m: float = 5.0
    max_altitude_m: float = 60.0
    obstacle_vertical_clearance_m: float = 2.0
    battery_burn_pct_per_min: float = 4.0
    max_usable_battery_pct: float = 75.0


def _build_flight_legs(
    yard_map: YardMap, route: FlightRoute
) -> List[Tuple[str, Point2D, Point2D, float, float]]:
    """Build ordered (label, start_pt, end_pt, min_alt_m, speed_mps) legs including launch & RTL."""
    home_pt = Point2D(
        east_m=yard_map.home_position.east_m,
        north_m=yard_map.home_position.north_m,
    )
    legs: List[Tuple[str, Point2D, Point2D, float, float]] = []

    first_wp = route.waypoints[0]
    first_pt = Point2D(east_m=first_wp.east_m, north_m=first_wp.north_m)
    first_alt = route.resolved_altitude(first_wp)
    legs.append(('HOME->' + first_wp.wp_id, home_pt, first_pt, first_alt, route.resolved_speed(first_wp)))

    for idx in range(len(route.waypoints) - 1):
        wp_a = route.waypoints[idx]
        wp_b = route.waypoints[idx + 1]
        pt_a = Point2D(east_m=wp_a.east_m, north_m=wp_a.north_m)
        pt_b = Point2D(east_m=wp_b.east_m, north_m=wp_b.north_m)
        leg_alt = min(route.resolved_altitude(wp_a), route.resolved_altitude(wp_b))
        legs.append((f'{wp_a.wp_id}->{wp_b.wp_id}', pt_a, pt_b, leg_alt, route.resolved_speed(wp_b)))

    last_wp = route.waypoints[-1]
    last_pt = Point2D(east_m=last_wp.east_m, north_m=last_wp.north_m)
    last_alt = route.resolved_altitude(last_wp)
    legs.append((f'{last_wp.wp_id}->HOME', last_pt, home_pt, last_alt, route.default_speed_mps))
    return legs


def _check_waypoints(
    yard_map: YardMap, route: FlightRoute, limits: SafetyLimits
) -> List[RouteValidationViolation]:
    """Validate each waypoint's altitude bounds and yard boundary containment."""
    violations: List[RouteValidationViolation] = []
    for wp in route.waypoints:
        alt = route.resolved_altitude(wp)
        if alt < limits.min_altitude_m or alt > limits.max_altitude_m:
            violations.append(
                RouteValidationViolation(
                    code='ALTITUDE_OUT_OF_RANGE',
                    waypoint_id=wp.wp_id,
                    message=(
                        f'Waypoint {wp.wp_id} altitude {alt:.1f}m outside '
                        f'[{limits.min_altitude_m:.1f}, {limits.max_altitude_m:.1f}]m.'
                    ),
                )
            )
        pt = Point2D(east_m=wp.east_m, north_m=wp.north_m)
        if not point_in_polygon(pt, yard_map.boundary):
            violations.append(
                RouteValidationViolation(
                    code='WAYPOINT_OUTSIDE_BOUNDARY',
                    waypoint_id=wp.wp_id,
                    message=f'Waypoint {wp.wp_id} ({wp.east_m:.2f}, {wp.north_m:.2f}) is outside yard boundary.',
                )
            )
    return violations


def _check_legs_against_zones(
    yard_map: YardMap,
    legs: List[Tuple[str, Point2D, Point2D, float, float]],
    limits: SafetyLimits,
) -> List[RouteValidationViolation]:
    """Check every leg against no-fly-zone buffers and low-clearance obstacles."""
    violations: List[RouteValidationViolation] = []
    for label, pt_a, pt_b, leg_alt, _ in legs:
        for nfz in yard_map.no_fly_zones:
            alt_restricted = nfz.max_altitude_m is None or leg_alt <= nfz.max_altitude_m
            if not alt_restricted:
                continue
            clearance = min_distance_segment_to_polygon(pt_a, pt_b, nfz.polygon)
            if clearance < nfz.safety_margin_m:
                violations.append(
                    RouteValidationViolation(
                        code='NO_FLY_ZONE_INTRUSION',
                        segment=label,
                        zone_id=nfz.zone_id,
                        message=(
                            f'Leg {label} clearance {clearance:.2f}m to no-fly zone '
                            f'{nfz.zone_id} is below required {nfz.safety_margin_m:.2f}m.'
                        ),
                    )
                )

        for obs in yard_map.obstacles:
            safe_ceiling = obs.height_m + limits.obstacle_vertical_clearance_m
            if leg_alt >= safe_ceiling:
                continue
            clearance = min_distance_segment_to_polygon(pt_a, pt_b, obs.polygon)
            if clearance < obs.safety_margin_m:
                violations.append(
                    RouteValidationViolation(
                        code='OBSTACLE_CLEARANCE_VIOLATION',
                        segment=label,
                        zone_id=obs.zone_id,
                        message=(
                            f'Leg {label} at {leg_alt:.1f}m violates obstacle {obs.zone_id} '
                            f'(height {obs.height_m:.1f}m, horizontal clearance {clearance:.2f}m < {obs.safety_margin_m:.2f}m).'
                        ),
                    )
                )
    return violations


def validate_route(
    yard_map: YardMap,
    route: FlightRoute,
    limits: SafetyLimits = SafetyLimits(),
) -> RouteValidationResult:
    """Validate a pre-drawn FlightRoute against YardMap boundaries, zones, and battery budget."""
    violations: List[RouteValidationViolation] = []
    if route.yard_id != yard_map.yard_id:
        violations.append(
            RouteValidationViolation(
                code='YARD_ID_MISMATCH',
                message=f'Route targets yard "{route.yard_id}" but loaded map is "{yard_map.yard_id}".',
            )
        )

    violations.extend(_check_waypoints(yard_map, route, limits))
    legs = _build_flight_legs(yard_map, route)
    violations.extend(_check_legs_against_zones(yard_map, legs, limits))

    total_distance_m = sum(distance_2d(pt_a, pt_b) for _, pt_a, pt_b, _, _ in legs)
    travel_sec = sum(distance_2d(pt_a, pt_b) / speed for _, pt_a, pt_b, _, speed in legs)
    hover_sec = sum(wp.hover_sec for wp in route.waypoints if wp.action == 'hover_capture')
    estimated_duration_sec = travel_sec + hover_sec
    estimated_battery_pct = (estimated_duration_sec / 60.0) * limits.battery_burn_pct_per_min

    if estimated_battery_pct > limits.max_usable_battery_pct:
        violations.append(
            RouteValidationViolation(
                code='BATTERY_BUDGET_WARNING',
                severity='warning',
                message=(
                    f'Estimated battery usage {estimated_battery_pct:.1f}% exceeds single-sortie '
                    f'budget {limits.max_usable_battery_pct:.1f}%.'
                ),
            )
        )

    has_error = any(v.severity == 'error' for v in violations)
    return RouteValidationResult(
        is_valid=not has_error,
        total_distance_m=round(total_distance_m, 3),
        estimated_duration_sec=round(estimated_duration_sec, 2),
        estimated_battery_pct=round(estimated_battery_pct, 2),
        violations=violations,
    )
