"""Unit tests for SlotAssigner and 6-state Reconciler covering Cases 8, 9, 12, 13-17."""

from pathlib import Path
import unittest

from yard_inventory_drone.core.io_loader import load_expected_snapshot, load_yard_map
from yard_inventory_drone.core.models import GeoreferencedSighting, ReconciliationStatus
from yard_inventory_drone.core.reconciler import reconcile_inventory
from yard_inventory_drone.core.slot_assigner import SlotAssigner

DEMO_DIR = Path(__file__).resolve().parents[1] / 'config' / 'v0_demo'


def _sighting(
    source_type: str,
    raw_code: str,
    east_m: float,
    north_m: float,
    center_dist_px: float = 20.0,
    rtk_ok: bool = True,
) -> GeoreferencedSighting:
    return GeoreferencedSighting(
        source_type=source_type,  # type: ignore[arg-type]
        raw_code=raw_code,
        world_east_m=east_m,
        world_north_m=north_m,
        center_dist_px=center_dist_px,
        drone_alt_m=12.0,
        gsd_m_per_px=0.01,
        rtk_ok=rtk_ok,
    )


class TestSlotAssignerAndReconciler(unittest.TestCase):
    """Verify slot assignment tolerances, RTK gating, duplicate detection, and 6 states."""

    def setUp(self) -> None:
        self.yard_map = load_yard_map(DEMO_DIR / 'yard_map_demo.yaml')
        self.snapshot = load_expected_snapshot(DEMO_DIR / 'expected_snapshot_demo.yaml')

    def test_prefers_sighting_closest_to_optical_center(self) -> None:
        assigner = SlotAssigner(self.yard_map)
        # First sighting is far from optical center (near edge of A-01)
        assigner.ingest(_sighting('apriltag', 'TAG:101', 6.4, 9.5, center_dist_px=310.0))
        # Second sighting is close to optical center (dead center of A-01)
        assigner.ingest(_sighting('apriltag', 'TAG:101', 5.25, 9.5, center_dist_px=15.0))
        records = assigner.get_records()
        self.assertEqual(len(records), 1)
        self.assertEqual(records[0].sightings, 2)
        self.assertAlmostEqual(records[0].world_east_m, 5.25, places=3)
        self.assertEqual(records[0].assigned_slot_id, 'A-01')

    def test_rtk_unavailable_blocks_slot_assignment_case_8(self) -> None:
        assigner = SlotAssigner(self.yard_map)
        rec = assigner.ingest(_sighting('apriltag', 'TAG:101', 5.25, 9.5, rtk_ok=False))
        self.assertIsNone(rec.assigned_slot_id)
        self.assertEqual(rec.assignment_reason, 'RTK_UNAVAILABLE')

        report = reconcile_inventory(self.snapshot, assigner.get_records(), len(self.yard_map.slots))
        item = next(i for i in report.items if i.vin == 'VIN-VF8-0001')
        self.assertEqual(item.status, ReconciliationStatus.CHUA_XAC_DINH)
        self.assertTrue(item.needs_manual_verification)

    def test_duplicate_code_in_two_slots_flagged_unresolved_case_12(self) -> None:
        assigner = SlotAssigner(self.yard_map)
        assigner.ingest(_sighting('apriltag', 'TAG:101', 5.25, 9.5))  # A-01
        assigner.ingest(_sighting('apriltag', 'TAG:101', 8.25, 9.5))  # A-02 (>1.5m apart)
        records = assigner.get_records()
        self.assertEqual(len(records), 2)
        self.assertTrue(all(r.duplicate_location_conflict for r in records))

        report = reconcile_inventory(self.snapshot, records, len(self.yard_map.slots))
        item = next(i for i in report.items if i.vin == 'VIN-VF8-0001')
        self.assertEqual(item.status, ReconciliationStatus.CHUA_XAC_DINH)
        self.assertEqual(item.reason, 'DUPLICATE_CODE_MULTIPLE_SLOTS')
        self.assertEqual(item.observed_slot_ids, ['A-01', 'A-02'])

    def test_reconciler_covers_all_six_statuses_including_qr_without_plate(self) -> None:
        assigner = SlotAssigner(self.yard_map)
        # KHOP: VIN-VF8-0001 in A-01
        assigner.ingest(_sighting('apriltag', 'TAG:101', 5.25, 9.5))
        # SAI_O swap: VIN-VF8-0002 (expected A-02) in A-03; VIN-VF9-0003 (QR only, expected A-03) in A-02
        assigner.ingest(_sighting('apriltag', 'TAG:102', 11.25, 9.5))
        assigner.ingest(_sighting('qr', 'QR-VF9-0003', 8.25, 9.5))
        # THIEU: VIN-VFE-0004 (expected A-04) omitted
        # CHUA_XAC_DINH: VIN-VF5-0005 sighted with lost RTK
        assigner.ingest(_sighting('apriltag', 'TAG:105', 5.25, 19.5, rtk_ok=False))
        # KHOP motorbikes: M-01 and M-02 (QR only)
        assigner.ingest(_sighting('apriltag', 'TAG:301', 20.5, 8.0))
        assigner.ingest(_sighting('qr', 'QR-EVO-0102', 22.0, 8.0))
        # LAC_BAI: catalog vehicle from YARD_DEMO_B in B-02
        assigner.ingest(_sighting('apriltag', 'TAG:201', 8.25, 19.5))
        # NGOAI_GSM: unknown QR in B-03
        assigner.ingest(_sighting('qr', 'QR-EXT-999', 11.25, 19.5))

        report = reconcile_inventory(
            self.snapshot,
            assigner.get_records(),
            total_slots=len(self.yard_map.slots),
            scanned_slot_ids=[s.slot_id for s in self.yard_map.slots],
        )

        self.assertEqual(report.summary_counts['KHOP'], 3)
        self.assertEqual(report.summary_counts['SAI_O'], 2)
        self.assertEqual(report.summary_counts['THIEU'], 1)
        self.assertEqual(report.summary_counts['LAC_BAI'], 1)
        self.assertEqual(report.summary_counts['NGOAI_GSM'], 1)
        self.assertEqual(report.summary_counts['CHUA_XAC_DINH'], 1)
        self.assertEqual(report.gp_alert_count, 2)
        self.assertEqual(report.manual_verification_count, 2)
        self.assertEqual(report.slot_coverage_pct, 100.0)


if __name__ == '__main__':
    unittest.main()
