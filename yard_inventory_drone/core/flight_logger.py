"""Structured JSON flight log recorder for mission replay and incident auditing.

Persists route validation results, reached waypoints, sampled telemetry, battery
levels, and operational incidents using crash-safe atomic writes.
"""

from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Optional, Union

from .io_loader import atomic_write_json
from .models import PoseEnu, RouteValidationResult


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


class FlightLogRecorder:
    """Collects mission timeline events for post-flight replay (PRD Flow 9)."""

    def __init__(self, route_id: str, yard_id: str, execution_mode: str) -> None:
        self._payload: Dict[str, Any] = {
            'route_id': route_id,
            'yard_id': yard_id,
            'execution_mode': execution_mode,
            'started_at_utc': _utc_now_iso(),
            'finished_at_utc': None,
            'status': 'IN_PROGRESS',
            'validation': None,
            'waypoints_visited': [],
            'telemetry_trace': [],
            'incidents': [],
        }

    def record_validation(self, validation: RouteValidationResult) -> None:
        """Attach pre-flight safety validation results to the flight log."""
        self._payload['validation'] = validation.model_dump()

    def record_waypoint(
        self, wp_id: str, pose: PoseEnu, battery_pct: float, action: str
    ) -> None:
        """Log arrival and action execution at a pre-drawn waypoint."""
        self._payload['waypoints_visited'].append(
            {
                'timestamp_utc': _utc_now_iso(),
                'wp_id': wp_id,
                'east_m': round(pose.east_m, 3),
                'north_m': round(pose.north_m, 3),
                'alt_m': round(pose.alt_m, 3),
                'yaw_deg': round(pose.yaw_deg, 2),
                'battery_pct': round(battery_pct, 2),
                'action': action,
            }
        )

    def record_telemetry(self, pose: PoseEnu, battery_pct: float) -> None:
        """Append a sampled ENU trajectory point for replay visualization."""
        self._payload['telemetry_trace'].append(
            {
                'timestamp_utc': _utc_now_iso(),
                'east_m': round(pose.east_m, 3),
                'north_m': round(pose.north_m, 3),
                'alt_m': round(pose.alt_m, 3),
                'yaw_deg': round(pose.yaw_deg, 2),
                'battery_pct': round(battery_pct, 2),
            }
        )

    def record_incident(
        self, code: str, message: str, battery_pct: Optional[float] = None
    ) -> None:
        """Record an abnormal mission event such as low-battery RTL or route rejection."""
        self._payload['incidents'].append(
            {
                'timestamp_utc': _utc_now_iso(),
                'code': code,
                'message': message,
                'battery_pct': round(battery_pct, 2) if battery_pct is not None else None,
            }
        )

    def finalize(self, status: str) -> None:
        """Mark mission terminal status and completion timestamp."""
        self._payload['status'] = status
        self._payload['finished_at_utc'] = _utc_now_iso()

    def to_dict(self) -> Dict[str, Any]:
        """Return the serializable flight log structure."""
        return dict(self._payload)

    def save(self, path: Union[str, Path]) -> Path:
        """Persist the flight log atomically to disk."""
        return atomic_write_json(path, self._payload)
