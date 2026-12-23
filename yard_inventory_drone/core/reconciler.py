"""Unified 6-state inventory reconciliation engine keyed by Vehicle Identification Number (VIN).

Implements the exact business rules shared between drone and operator app:
KHOP, SAI_O, THIEU, LAC_BAI, NGOAI_GSM, and CHUA_XAC_DINH.
"""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Dict, Iterable, List, Optional, Sequence, Set, Tuple

from .models import (
    CatalogVehicle,
    ExpectedSnapshot,
    ExpectedVehicle,
    ReconciliationItem,
    ReconciliationReport,
    ReconciliationStatus,
    SlotAssignmentRecord,
)


def _index_identifiers(
    snapshot: ExpectedSnapshot,
) -> Tuple[Dict[Tuple[str, str], str], Dict[str, ExpectedVehicle], Dict[str, CatalogVehicle]]:
    """Build lookup maps from visual codes (AprilTag, QR, plate) to root VIN."""
    code_to_vin: Dict[Tuple[str, str], str] = {}
    expected_by_vin: Dict[str, ExpectedVehicle] = {}
    catalog_by_vin: Dict[str, CatalogVehicle] = {}

    def register(vin: str, apriltag_id: Optional[int], qr_code: Optional[str], plate: Optional[str]) -> None:
        if apriltag_id is not None:
            code_to_vin[('apriltag', f'TAG:{apriltag_id}')] = vin
        if qr_code:
            cleaned = qr_code.strip()
            code_to_vin[('qr', cleaned)] = vin
            code_to_vin[('qr', f'QR:{cleaned}')] = vin
        if plate:
            code_to_vin[('ocr', plate.strip().upper())] = vin

    for vehicle in snapshot.system_catalog:
        catalog_by_vin[vehicle.vin] = vehicle
        register(vehicle.vin, vehicle.apriltag_id, vehicle.qr_code, vehicle.plate)

    for vehicle in snapshot.expected_vehicles:
        expected_by_vin[vehicle.vin] = vehicle
        register(vehicle.vin, vehicle.apriltag_id, vehicle.qr_code, vehicle.plate)

    return (code_to_vin, expected_by_vin, catalog_by_vin)


def _resolve_vin(
    record: SlotAssignmentRecord, code_to_vin: Dict[Tuple[str, str], str]
) -> Optional[str]:
    direct = code_to_vin.get((record.source_type, record.raw_code))
    if direct is not None:
        return direct
    if record.source_type == 'qr' and record.raw_code.startswith('VIN:'):
        return record.raw_code.split('VIN:', 1)[1].strip() or None
    return None


def _reconcile_expected_vin(
    expected: ExpectedVehicle, records: List[SlotAssignmentRecord]
) -> ReconciliationItem:
    raw_codes = sorted({r.raw_code for r in records})
    observed_slots = sorted({r.assigned_slot_id for r in records if r.assigned_slot_id})
    has_conflict = any(r.duplicate_location_conflict for r in records) or len(observed_slots) > 1

    if has_conflict:
        return ReconciliationItem(
            status=ReconciliationStatus.CHUA_XAC_DINH,
            vin=expected.vin,
            raw_codes=raw_codes,
            expected_slot_id=expected.expected_slot_id,
            observed_slot_ids=observed_slots,
            needs_manual_verification=True,
            reason='DUPLICATE_CODE_MULTIPLE_SLOTS',
        )

    if not observed_slots:
        reasons = sorted({r.assignment_reason for r in records})
        return ReconciliationItem(
            status=ReconciliationStatus.CHUA_XAC_DINH,
            vin=expected.vin,
            raw_codes=raw_codes,
            expected_slot_id=expected.expected_slot_id,
            observed_slot_ids=[],
            needs_manual_verification=True,
            reason=','.join(reasons) or 'UNASSIGNED_SLOT',
        )

    observed_slot = observed_slots[0]
    if observed_slot == expected.expected_slot_id:
        return ReconciliationItem(
            status=ReconciliationStatus.KHOP,
            vin=expected.vin,
            raw_codes=raw_codes,
            expected_slot_id=expected.expected_slot_id,
            observed_slot_ids=observed_slots,
            reason='MATCHED_EXPECTED_SLOT',
        )

    return ReconciliationItem(
        status=ReconciliationStatus.SAI_O,
        vin=expected.vin,
        raw_codes=raw_codes,
        expected_slot_id=expected.expected_slot_id,
        observed_slot_ids=observed_slots,
        reason=f'EXPECTED_{expected.expected_slot_id}_FOUND_{observed_slot}',
    )


def _reconcile_unexpected_records(
    vin: Optional[str],
    records: List[SlotAssignmentRecord],
    catalog_by_vin: Dict[str, CatalogVehicle],
) -> ReconciliationItem:
    raw_codes = sorted({r.raw_code for r in records})
    observed_slots = sorted({r.assigned_slot_id for r in records if r.assigned_slot_id})

    if not observed_slots:
        reasons = sorted({r.assignment_reason for r in records})
        return ReconciliationItem(
            status=ReconciliationStatus.CHUA_XAC_DINH,
            vin=vin,
            raw_codes=raw_codes,
            observed_slot_ids=[],
            needs_manual_verification=True,
            reason=','.join(reasons) or 'UNASSIGNED_SLOT',
        )

    if vin is not None and vin in catalog_by_vin:
        catalog_entry = catalog_by_vin[vin]
        return ReconciliationItem(
            status=ReconciliationStatus.LAC_BAI,
            vin=vin,
            raw_codes=raw_codes,
            observed_slot_ids=observed_slots,
            home_yard_id=catalog_entry.home_yard_id,
            alert_gp=True,
            reason=f'BELONGS_TO_{catalog_entry.home_yard_id}',
        )

    return ReconciliationItem(
        status=ReconciliationStatus.NGOAI_GSM,
        vin=vin,
        raw_codes=raw_codes,
        observed_slot_ids=observed_slots,
        alert_gp=True,
        reason='UNREGISTERED_VEHICLE',
    )


def reconcile_inventory(
    snapshot: ExpectedSnapshot,
    assignments: Sequence[SlotAssignmentRecord],
    total_slots: int,
    scanned_slot_ids: Iterable[str] = (),
) -> ReconciliationReport:
    """Reconcile observed slot assignments against a frozen GP snapshot into 6 states."""
    code_to_vin, expected_by_vin, catalog_by_vin = _index_identifiers(snapshot)

    by_vin: Dict[str, List[SlotAssignmentRecord]] = {}
    unresolved_by_code: Dict[str, List[SlotAssignmentRecord]] = {}

    for rec in assignments:
        vin = _resolve_vin(rec, code_to_vin)
        if vin is not None:
            by_vin.setdefault(vin, []).append(rec)
        else:
            unresolved_by_code.setdefault(rec.raw_code, []).append(rec)

    items: List[ReconciliationItem] = []

    for vin, expected in expected_by_vin.items():
        matched_records = by_vin.pop(vin, [])
        if not matched_records:
            items.append(
                ReconciliationItem(
                    status=ReconciliationStatus.THIEU,
                    vin=vin,
                    expected_slot_id=expected.expected_slot_id,
                    needs_manual_verification=True,
                    reason='NOT_DETECTED_IN_SORTIE',
                )
            )
        else:
            items.append(_reconcile_expected_vin(expected, matched_records))

    for vin, records in sorted(by_vin.items()):
        items.append(_reconcile_unexpected_records(vin, records, catalog_by_vin))

    for _, records in sorted(unresolved_by_code.items()):
        items.append(_reconcile_unexpected_records(None, records, catalog_by_vin))

    counts = {status.value: 0 for status in ReconciliationStatus}
    for item in items:
        counts[item.status.value] += 1

    covered_set: Set[str] = set(scanned_slot_ids)
    for rec in assignments:
        if rec.assigned_slot_id:
            covered_set.add(rec.assigned_slot_id)
    covered_count = min(total_slots, len(covered_set))
    coverage_pct = round((covered_count / total_slots) * 100.0, 2) if total_slots > 0 else 0.0

    return ReconciliationReport(
        batch_id=snapshot.batch_id,
        yard_id=snapshot.yard_id,
        generated_at_utc=datetime.now(timezone.utc).isoformat(),
        total_slots=total_slots,
        covered_slots=covered_count,
        slot_coverage_pct=coverage_pct,
        summary_counts=counts,
        manual_verification_count=sum(1 for i in items if i.needs_manual_verification),
        gp_alert_count=sum(1 for i in items if i.alert_gp),
        items=items,
    )
