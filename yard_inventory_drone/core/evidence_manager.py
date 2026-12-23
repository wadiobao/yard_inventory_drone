"""Continuous scan frame capture and unique-code evidence frame selection.

Persists raw frames with ENU pose metadata continuously from scan start to scan
end, then selects one optimal (preferentially distinct) evidence image per
unique QR / AprilTag code across the N captured frames.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from datetime import datetime, timezone
import json
import logging
from pathlib import Path
import re
import time
from typing import Dict, List, Optional, Sequence, Set, Tuple, Union

import cv2
import numpy as np

from .detectors import CompositeVehicleDetector, build_default_detector
from .io_loader import atomic_write_json
from .models import PoseEnu, VehicleDetection

logger = logging.getLogger(__name__)

PathLike = Union[str, Path]
_IMAGE_EXTENSIONS = {'.jpg', '.jpeg', '.png'}
_SAFE_FILENAME_RE = re.compile(r'[^A-Za-z0-9._-]+')


def _sanitize_code_filename(raw_code: str) -> str:
    cleaned = _SAFE_FILENAME_RE.sub('_', raw_code.strip())
    return cleaned.strip('_') or 'UNKNOWN'


@dataclass(frozen=True)
class CapturedFrameMeta:
    """Metadata stored for each raw frame captured during an active scan."""

    frame_id: str
    filename: str
    timestamp_utc: str
    pose_enu: Optional[Dict[str, float]] = None
    waypoint_id: Optional[str] = None


@dataclass(frozen=True)
class CodeEvidenceEntry:
    """Selected evidence frame proving the presence of one unique vehicle code."""

    raw_code: str
    source_type: str
    source_frame: str
    evidence_image: str
    center_u: float
    center_v: float
    center_dist_px: float
    distinct_source_frame: bool
    candidate_frame_count: int
    pose_enu: Optional[Dict[str, float]] = None
    waypoint_id: Optional[str] = None


@dataclass(frozen=True)
class EvidenceSelectionSummary:
    """Aggregate summary of unique-code evidence extraction across N raw frames."""

    total_frames_scanned: int
    total_unique_codes: int
    distinct_source_frames_used: int
    manifest_path: Path
    selected_dir: Path
    entries: List[CodeEvidenceEntry]


class ContinuousFrameRecorder:
    """Continuously saves raw camera frames during a scan at a bounded rate."""

    def __init__(
        self,
        evidence_dir: PathLike,
        capture_interval_sec: float = 0.5,
        jpeg_quality: int = 90,
    ) -> None:
        self.evidence_dir = Path(evidence_dir)
        self.raw_dir = self.evidence_dir / 'raw_frames'
        self.manifest_path = self.evidence_dir / 'frames_manifest.json'
        self.capture_interval_sec = max(0.0, float(capture_interval_sec))
        self.jpeg_quality = int(max(50, min(100, jpeg_quality)))

        self._active = False
        self._frame_counter = 0
        self._last_capture_mono = -1e9
        self._frames: List[CapturedFrameMeta] = []

    @property
    def is_active(self) -> bool:
        """Return True while scan capture is currently active."""
        return self._active

    @property
    def frame_count(self) -> int:
        """Return number of frames saved in the current scan session."""
        return self._frame_counter

    def start(self) -> None:
        """Open evidence storage and begin accepting frames."""
        self.raw_dir.mkdir(parents=True, exist_ok=True)
        self._active = True
        self._last_capture_mono = -1e9

    def stop(self) -> Path:
        """Stop capturing and atomically flush the frame metadata manifest."""
        self._active = False
        return self.flush_manifest()

    def capture(
        self,
        bgr_or_gray_frame: np.ndarray,
        pose_enu: Optional[PoseEnu] = None,
        waypoint_id: Optional[str] = None,
        force: bool = False,
        now_mono: Optional[float] = None,
    ) -> Optional[CapturedFrameMeta]:
        """Persist one frame if capture is active and the rate interval has elapsed."""
        if not self._active:
            return None

        ts_mono = time.monotonic() if now_mono is None else now_mono
        if not force and (ts_mono - self._last_capture_mono) < self.capture_interval_sec:
            return None

        self._last_capture_mono = ts_mono
        self._frame_counter += 1
        frame_id = f'frame_{self._frame_counter:04d}'
        filename = f'{frame_id}.jpg'
        out_path = self.raw_dir / filename

        cv2.imwrite(
            str(out_path),
            bgr_or_gray_frame,
            [int(cv2.IMWRITE_JPEG_QUALITY), self.jpeg_quality],
        )

        pose_dict = pose_enu.model_dump() if pose_enu is not None else None
        meta = CapturedFrameMeta(
            frame_id=frame_id,
            filename=filename,
            timestamp_utc=datetime.now(timezone.utc).isoformat(),
            pose_enu=pose_dict,
            waypoint_id=waypoint_id,
        )
        self._frames.append(meta)
        return meta

    def flush_manifest(self) -> Path:
        """Atomically persist all captured frame metadata for post-flight inspection."""
        payload = {
            'generated_at_utc': datetime.now(timezone.utc).isoformat(),
            'total_frames': len(self._frames),
            'raw_dir': str(self.raw_dir),
            'frames': [
                {
                    'frame_id': f.frame_id,
                    'filename': f.filename,
                    'timestamp_utc': f.timestamp_utc,
                    'pose_enu': f.pose_enu,
                    'waypoint_id': f.waypoint_id,
                }
                for f in self._frames
            ],
        }
        return atomic_write_json(self.manifest_path, payload)


@dataclass(frozen=True)
class _CandidateObservation:
    frame_path: Path
    detection: VehicleDetection


def _assign_distinct_frames(
    candidates_by_code: Dict[str, List[_CandidateObservation]],
) -> Dict[str, Tuple[_CandidateObservation, bool]]:
    """Assign each unique code its sharpest frame while maximizing distinct source frames.

    Uses augmenting-path bipartite matching ordered by minimum center_dist_px so
    that when K unique codes appear across N >= K frames, each code receives its
    own dedicated source frame whenever feasible.
    """
    sorted_candidates: Dict[str, List[_CandidateObservation]] = {
        code: sorted(obs_list, key=lambda o: (o.detection.center_dist_px, o.frame_path.name))
        for code, obs_list in candidates_by_code.items()
    }
    # Process codes with fewest candidate frames first (most-constrained-variable heuristic)
    ordered_codes = sorted(
        sorted_candidates.keys(),
        key=lambda c: (len(sorted_candidates[c]), sorted_candidates[c][0].detection.center_dist_px, c),
    )

    frame_owner: Dict[str, str] = {}
    code_choice: Dict[str, _CandidateObservation] = {}

    def try_augment(code: str, visited_frames: Set[str]) -> bool:
        for cand in sorted_candidates[code]:
            fname = cand.frame_path.name
            if fname in visited_frames:
                continue
            visited_frames.add(fname)
            current_owner = frame_owner.get(fname)
            if current_owner is None or try_augment(current_owner, visited_frames):
                frame_owner[fname] = code
                code_choice[code] = cand
                return True
        return False

    result: Dict[str, Tuple[_CandidateObservation, bool]] = {}
    for code in ordered_codes:
        if try_augment(code, set()):
            continue
        # Fallback when fewer distinct frames exist than codes (e.g. N < K): share sharpest frame
        code_choice[code] = sorted_candidates[code][0]

    usage_counts: Dict[str, int] = {}
    for cand in code_choice.values():
        usage_counts[cand.frame_path.name] = usage_counts.get(cand.frame_path.name, 0) + 1

    for code, cand in code_choice.items():
        is_distinct = usage_counts[cand.frame_path.name] == 1
        result[code] = (cand, is_distinct)
    return result


def _annotate_selected_evidence(
    frame_bgr: np.ndarray, detection: VehicleDetection, source_filename: str
) -> np.ndarray:
    """Highlight the specific target code on its selected evidence image for human audit."""
    annotated = frame_bgr.copy()
    if detection.corners:
        poly = np.array(
            [[int(round(x)), int(round(y))] for x, y in detection.corners], dtype=np.int32
        )
        cv2.polylines(annotated, [poly], isClosed=True, color=(0, 255, 0), thickness=3)
    cx, cy = int(round(detection.center_u)), int(round(detection.center_v))
    cv2.circle(annotated, (cx, cy), 6, (0, 255, 0), -1)
    label = f'{detection.raw_code} ({detection.source_type}) | {source_filename}'
    cv2.rectangle(annotated, (12, 10), (min(annotated.shape[1] - 12, 16 + len(label) * 10), 44), (15, 23, 42), -1)
    cv2.putText(
        annotated,
        label,
        (20, 34),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.6,
        (0, 255, 128),
        2,
    )
    return annotated


def _load_frame_manifest_index(manifest_path: Optional[Path]) -> Dict[str, Dict]:
    if manifest_path is None or not manifest_path.is_file():
        return {}
    raw = json.loads(manifest_path.read_text(encoding='utf-8'))
    return {item['filename']: item for item in raw.get('frames', []) if 'filename' in item}


def select_unique_code_evidence(
    frames_dir: PathLike,
    output_dir: PathLike,
    detector: Optional[CompositeVehicleDetector] = None,
    prefer_distinct_frames: bool = True,
    manifest_path: Optional[PathLike] = None,
) -> EvidenceSelectionSummary:
    """Scan N raw images and select 1 dedicated evidence image for each unique QR/AprilTag code.

    Example: given N=120 continuous frames covering 24 vehicles, this function
    identifies all 24 unique codes, picks 24 distinct best-centered source frames
    (when available), writes 24 annotated evidence images into
    `<output_dir>/selected_by_code/`, and exports `unique_code_evidence.json`.
    """
    src_dir = Path(frames_dir)
    if not src_dir.is_dir():
        raise FileNotFoundError(f'Frames directory not found: {src_dir}')

    out_root = Path(output_dir)
    selected_dir = out_root / 'selected_by_code'
    selected_dir.mkdir(parents=True, exist_ok=True)

    active_detector = detector or build_default_detector(enable_apriltag=True, enable_qr=True)
    image_paths = sorted(
        p for p in src_dir.iterdir() if p.is_file() and p.suffix.lower() in _IMAGE_EXTENSIONS
    )

    manifest_file = Path(manifest_path) if manifest_path is not None else src_dir.parent / 'frames_manifest.json'
    manifest_by_name = _load_frame_manifest_index(manifest_file)

    candidates_by_code: Dict[str, List[_CandidateObservation]] = {}
    for img_path in image_paths:
        gray = cv2.imread(str(img_path), cv2.IMREAD_GRAYSCALE)
        if gray is None:
            continue
        for det in active_detector.detect(gray):
            candidates_by_code.setdefault(det.raw_code, []).append(
                _CandidateObservation(frame_path=img_path, detection=det)
            )

    if prefer_distinct_frames:
        chosen_map = _assign_distinct_frames(candidates_by_code)
    else:
        chosen_map = {}
        for code, obs_list in candidates_by_code.items():
            best = min(obs_list, key=lambda o: (o.detection.center_dist_px, o.frame_path.name))
            chosen_map[code] = (best, False)

    entries: List[CodeEvidenceEntry] = []
    used_source_frames: Set[str] = set()

    for code in sorted(chosen_map.keys()):
        chosen, is_distinct = chosen_map[code]
        det = chosen.detection
        src_name = chosen.frame_path.name
        used_source_frames.add(src_name)

        bgr = cv2.imread(str(chosen.frame_path), cv2.IMREAD_COLOR)
        if bgr is None:
            continue
        annotated = _annotate_selected_evidence(bgr, det, src_name)
        evidence_filename = f'{_sanitize_code_filename(code)}.jpg'
        evidence_path = selected_dir / evidence_filename
        cv2.imwrite(str(evidence_path), annotated, [int(cv2.IMWRITE_JPEG_QUALITY), 92])

        meta = manifest_by_name.get(src_name, {})
        entries.append(
            CodeEvidenceEntry(
                raw_code=code,
                source_type=det.source_type,
                source_frame=src_name,
                evidence_image=f'selected_by_code/{evidence_filename}',
                center_u=round(det.center_u, 2),
                center_v=round(det.center_v, 2),
                center_dist_px=round(det.center_dist_px, 2),
                distinct_source_frame=is_distinct,
                candidate_frame_count=len(candidates_by_code[code]),
                pose_enu=meta.get('pose_enu'),
                waypoint_id=meta.get('waypoint_id'),
            )
        )

    out_manifest = out_root / 'unique_code_evidence.json'
    atomic_write_json(
        out_manifest,
        {
            'generated_at_utc': datetime.now(timezone.utc).isoformat(),
            'total_frames_scanned': len(image_paths),
            'total_unique_codes': len(entries),
            'distinct_source_frames_used': len(used_source_frames),
            'entries': [
                {
                    'raw_code': e.raw_code,
                    'source_type': e.source_type,
                    'source_frame': e.source_frame,
                    'evidence_image': e.evidence_image,
                    'center_u': e.center_u,
                    'center_v': e.center_v,
                    'center_dist_px': e.center_dist_px,
                    'distinct_source_frame': e.distinct_source_frame,
                    'candidate_frame_count': e.candidate_frame_count,
                    'pose_enu': e.pose_enu,
                    'waypoint_id': e.waypoint_id,
                }
                for e in entries
            ],
        },
    )

    return EvidenceSelectionSummary(
        total_frames_scanned=len(image_paths),
        total_unique_codes=len(entries),
        distinct_source_frames_used=len(used_source_frames),
        manifest_path=out_manifest,
        selected_dir=selected_dir,
        entries=entries,
    )


def _parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description='Scan N captured frames and pick 1 evidence image per unique QR/AprilTag code.'
    )
    parser.add_argument('--frames-dir', required=True, help='Folder containing captured raw frames')
    parser.add_argument('--output-dir', required=True, help='Folder to write selected_by_code/ and JSON index')
    parser.add_argument('--disable-apriltag', action='store_true', help='Skip AprilTag detection')
    parser.add_argument('--disable-qr', action='store_true', help='Skip QR code detection')
    return parser.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> int:
    """CLI entry point for post-flight evidence frame selection across N captured images."""
    logging.basicConfig(level=logging.INFO, format='[%(levelname)s] %(message)s')
    args = _parse_args(argv)
    detector = build_default_detector(
        enable_apriltag=not args.disable_apriltag,
        enable_qr=not args.disable_qr,
    )
    summary = select_unique_code_evidence(
        frames_dir=args.frames_dir,
        output_dir=args.output_dir,
        detector=detector,
    )
    logger.info(
        'Scanned %d frames -> found %d unique codes (%d distinct source frames). Saved to %s',
        summary.total_frames_scanned,
        summary.total_unique_codes,
        summary.distinct_source_frames_used,
        summary.manifest_path,
    )
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
