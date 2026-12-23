"""Georeferenced sighting consolidation and parking slot assignment.

Enforces two domain invariants from the specification:
1. Prefer the sighting closest to the optical center to minimize parallax error.
2. Never force-assign a slot when RTK is unavailable (Case 8) or when the same
   identifier appears in two spatially separated locations (Case 12).
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Dict, List, Optional, Tuple

from .geometry import min_distance_point_to_polygon, point_in_polygon
from .models import GeoreferencedSighting, Point2D, SlotAssignmentRecord, YardMap


@dataclass(frozen=True)
class SlotAssignerConfig:
    """Position tolerance and RTK gating rules for mapping vehicles to parking slots."""

    car_tolerance_m: float = 0.60
    motorbike_tolerance_m: float = 0.15
    require_rtk_fix: bool = True
    duplicate_split_distance_m: float = 1.5
    ambiguity_margin_m: float = 0.05


class SlotAssigner:
    """Consolidates multi-frame sightings and assigns each vehicle to a surveyed ParkingSlot."""

    def __init__(
        self, yard_map: YardMap, config: SlotAssignerConfig = SlotAssignerConfig()
    ) -> None:
        self._yard_map = yard_map
        self._config = config
        self._clusters: Dict[Tuple[str, str], List[SlotAssignmentRecord]] = {}

    def _tolerance_for(self, vehicle_type: str) -> float:
        if vehicle_type == 'motorbike':
            return self._config.motorbike_tolerance_m
        return self._config.car_tolerance_m

    def match_point_to_slot(
        self, east_m: float, north_m: float, rtk_ok: bool
    ) -> Tuple[Optional[str], str]:
        """Resolve an ENU coordinate to a slot_id without guessing on low-confidence fixes."""
        if self._config.require_rtk_fix and not rtk_ok:
            return (None, 'RTK_UNAVAILABLE')

        pt = Point2D(east_m=east_m, north_m=north_m)
        for slot in self._yard_map.slots:
            if point_in_polygon(pt, slot.polygon):
                return (slot.slot_id, 'INSIDE_POLYGON')

        candidates: List[Tuple[float, str]] = []
        for slot in self._yard_map.slots:
            dist = min_distance_point_to_polygon(pt, slot.polygon)
            if dist <= self._tolerance_for(slot.vehicle_type):
                candidates.append((dist, slot.slot_id))

        if not candidates:
            return (None, 'OUT_OF_SLOT_TOLERANCE')

        candidates.sort(key=lambda pair: pair[0])
        if (
            len(candidates) > 1
            and abs(candidates[1][0] - candidates[0][0]) <= self._config.ambiguity_margin_m
        ):
            return (None, 'AMBIGUOUS_SLOT_BOUNDARY')
        return (candidates[0][1], 'WITHIN_TOLERANCE')

    def _new_record(self, sighting: GeoreferencedSighting) -> SlotAssignmentRecord:
        slot_id, reason = self.match_point_to_slot(
            sighting.world_east_m, sighting.world_north_m, sighting.rtk_ok
        )
        return SlotAssignmentRecord(
            source_type=sighting.source_type,
            raw_code=sighting.raw_code,
            world_east_m=sighting.world_east_m,
            world_north_m=sighting.world_north_m,
            center_dist_px=sighting.center_dist_px,
            drone_alt_m=sighting.drone_alt_m,
            gsd_m_per_px=sighting.gsd_m_per_px,
            sightings=1,
            assigned_slot_id=slot_id,
            assignment_reason=reason,
            rtk_ok=sighting.rtk_ok,
        )

    def _should_replace(
        self, existing: SlotAssignmentRecord, candidate: GeoreferencedSighting
    ) -> bool:
        if candidate.rtk_ok and not existing.rtk_ok:
            return True
        if existing.rtk_ok and not candidate.rtk_ok:
            return False
        return candidate.center_dist_px < existing.center_dist_px

    def ingest(self, sighting: GeoreferencedSighting) -> SlotAssignmentRecord:
        """Merge a new sighting into its spatial cluster or split into a duplicate cluster."""
        key = (sighting.source_type, sighting.raw_code)
        clusters = self._clusters.setdefault(key, [])

        for idx, existing in enumerate(clusters):
            separation = math.hypot(
                existing.world_east_m - sighting.world_east_m,
                existing.world_north_m - sighting.world_north_m,
            )
            if separation <= self._config.duplicate_split_distance_m:
                if self._should_replace(existing, sighting):
                    updated = self._new_record(sighting)
                    updated.sightings = existing.sightings + 1
                    updated.duplicate_location_conflict = existing.duplicate_location_conflict
                    clusters[idx] = updated
                else:
                    existing.sightings += 1
                return clusters[idx]

        created = self._new_record(sighting)
        clusters.append(created)
        if len(clusters) > 1:
            for item in clusters:
                item.duplicate_location_conflict = True
        return created

    def get_records(self) -> List[SlotAssignmentRecord]:
        """Return deterministically sorted consolidated assignment records."""
        flat: List[SlotAssignmentRecord] = []
        for clusters in self._clusters.values():
            flat.extend(clusters)
        return sorted(flat, key=lambda rec: (rec.raw_code, rec.assigned_slot_id or ''))
