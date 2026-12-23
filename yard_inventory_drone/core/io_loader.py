"""Safe YAML/JSON loaders and crash-resilient atomic file writers.

Every external map, route, or snapshot file passes through strict Pydantic
validation before entering flight control or reconciliation pipelines.
"""

from __future__ import annotations

import csv
import io
import json
import os
import tempfile
from pathlib import Path
from typing import Any, Mapping, Optional, Sequence, Union

import yaml

from .models import ExpectedSnapshot, FlightRoute, SlotAssignmentRecord, YardMap
from .sdf_parser import load_yard_map_from_sdf

PathLike = Union[str, Path]


def _load_structured_file(path: PathLike) -> Mapping[str, Any]:
    """Parse a YAML or JSON mapping file and fail explicitly on non-dict roots."""
    file_path = Path(path)
    if not file_path.is_file():
        raise FileNotFoundError(f'Configuration file not found: {file_path}')

    raw_text = file_path.read_text(encoding='utf-8')
    if file_path.suffix.lower() == '.json':
        parsed = json.loads(raw_text)
    else:
        parsed = yaml.safe_load(raw_text)

    if not isinstance(parsed, dict):
        raise ValueError(f'Expected mapping root in {file_path}, got {type(parsed).__name__}')
    return parsed


def load_yard_map(path: PathLike) -> YardMap:
    """Load and validate a preloaded YardMap definition from YAML, JSON, or Gazebo SDF."""
    file_path = Path(path)
    if file_path.suffix.lower() == '.sdf':
        return load_yard_map_from_sdf(file_path)
    return YardMap.model_validate(_load_structured_file(file_path))


def load_flight_route(path: PathLike) -> FlightRoute:
    """Load and validate a pre-drawn FlightRoute definition from YAML or JSON."""
    return FlightRoute.model_validate(_load_structured_file(path))


def load_expected_snapshot(path: PathLike) -> ExpectedSnapshot:
    """Load and validate a frozen GP ExpectedSnapshot from YAML or JSON."""
    return ExpectedSnapshot.model_validate(_load_structured_file(path))


def atomic_write_text(path: PathLike, content: str) -> Path:
    """Write UTF-8 text via a sibling temp file and os.replace so crashes never truncate outputs."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=f'.{target.name}.', suffix='.tmp', dir=str(target.parent))
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, 'w', encoding='utf-8', newline='') as handle:
            handle.write(content)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp_path, target)
    except BaseException:
        if tmp_path.exists():
            tmp_path.unlink()
        raise
    return target


def atomic_write_json(path: PathLike, payload: Any) -> Path:
    """Serialize payload as indented UTF-8 JSON and persist it atomically."""
    serialized = json.dumps(payload, indent=2, ensure_ascii=False)
    return atomic_write_text(path, serialized + '\n')


def export_assignments_csv(
    records: Sequence[SlotAssignmentRecord],
    output_path: PathLike,
    snapshot: Optional[ExpectedSnapshot] = None,
) -> Path:
    """Export consolidated vehicle sightings and slot assignments atomically to CSV.

    Shared by both perception_node and local_simulator so CSV schema stays identical.
    """
    code_to_vin: dict[tuple[str, str], str] = {}
    if snapshot is not None:
        for vehicle in list(snapshot.system_catalog) + list(snapshot.expected_vehicles):
            if vehicle.apriltag_id is not None:
                code_to_vin[('apriltag', f'TAG:{vehicle.apriltag_id}')] = vehicle.vin
            if vehicle.qr_code:
                cleaned = vehicle.qr_code.strip()
                code_to_vin[('qr', cleaned)] = vehicle.vin
                code_to_vin[('qr', f'QR:{cleaned}')] = vehicle.vin

    buf = io.StringIO()
    writer = csv.writer(buf)
    writer.writerow(
        [
            'source_type',
            'raw_code',
            'vin',
            'slot_id',
            'assignment_reason',
            'east_m',
            'north_m',
            'center_dist_px',
            'drone_alt_m',
            'gsd_cm_px',
            'rtk_ok',
            'sightings',
        ]
    )
    for rec in records:
        vin = code_to_vin.get((rec.source_type, rec.raw_code), '')
        writer.writerow(
            [
                rec.source_type,
                rec.raw_code,
                vin,
                rec.assigned_slot_id or '',
                rec.assignment_reason,
                f'{rec.world_east_m:.3f}',
                f'{rec.world_north_m:.3f}',
                f'{rec.center_dist_px:.1f}',
                f'{rec.drone_alt_m:.2f}',
                f'{rec.gsd_m_per_px * 100.0:.2f}',
                str(rec.rtk_ok).lower(),
                rec.sightings,
            ]
        )
    return atomic_write_text(output_path, buf.getvalue())
