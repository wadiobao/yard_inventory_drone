"""Pluggable visual vehicle identifier detectors (AprilTag + QR) using OpenCV.

Follows a Strategy protocol so future license-plate OCR detectors can plug into
CompositeVehicleDetector without modifying perception or reconciliation logic.
"""

from __future__ import annotations

import math
from typing import List, Protocol, Sequence

import cv2
import numpy as np

from .models import VehicleDetection


class VehicleDetector(Protocol):
    """Contract implemented by every visual marker/text detector."""

    def detect(self, gray_image: np.ndarray) -> List[VehicleDetection]:
        """Detect vehicle identifiers in a single-channel grayscale frame."""


def _compute_center_metrics(
    corners: np.ndarray, img_w: int, img_h: int
) -> tuple[float, float, float, List[tuple[float, float]]]:
    pts = corners.reshape((4, 2))
    u = float(np.mean(pts[:, 0]))
    v = float(np.mean(pts[:, 1]))
    center_dist = math.hypot(u - img_w * 0.5, v - img_h * 0.5)
    corner_list = [(float(p[0]), float(p[1])) for p in pts]
    return (u, v, center_dist, corner_list)


class AprilTagDetector:
    """Detects AprilTag markers via OpenCV ArUco module."""

    def __init__(self, dict_name: str = 'DICT_APRILTAG_36h11') -> None:
        self.dict_name = dict_name
        dict_id = getattr(cv2.aruco, dict_name, cv2.aruco.DICT_APRILTAG_36h11)
        self._aruco_dict = cv2.aruco.getPredefinedDictionary(dict_id)
        self._aruco_params = cv2.aruco.DetectorParameters()
        self._detector = (
            cv2.aruco.ArucoDetector(self._aruco_dict, self._aruco_params)
            if hasattr(cv2.aruco, 'ArucoDetector')
            else None
        )

    def detect(self, gray_image: np.ndarray) -> List[VehicleDetection]:
        """Return every AprilTag decoded in the grayscale frame."""
        img_h, img_w = gray_image.shape[:2]
        if self._detector is not None:
            corners_list, ids, _ = self._detector.detectMarkers(gray_image)
        else:
            corners_list, ids, _ = cv2.aruco.detectMarkers(
                gray_image, self._aruco_dict, parameters=self._aruco_params
            )

        if ids is None or len(ids) == 0:
            return []

        detections: List[VehicleDetection] = []
        for marker_corners, raw_id in zip(corners_list, ids.flatten()):
            u, v, c_dist, corner_pts = _compute_center_metrics(marker_corners, img_w, img_h)
            detections.append(
                VehicleDetection(
                    source_type='apriltag',
                    raw_code=f'TAG:{int(raw_id)}',
                    center_u=u,
                    center_v=v,
                    center_dist_px=c_dist,
                    corners=corner_pts,
                    confidence=1.0,
                )
            )
        return detections


class QrCodeDetector:
    """Detects and decodes one or more QR codes via OpenCV QRCodeDetector."""

    def __init__(self) -> None:
        self._detector = cv2.QRCodeDetector()

    def detect(self, gray_image: np.ndarray) -> List[VehicleDetection]:
        """Return every non-empty QR payload decoded in the grayscale frame.

        Falls back to iterative masked single-code decoding because OpenCV's
        detectAndDecodeMulti can miss valid QR codes on certain scales/backgrounds.
        """
        img_h, img_w = gray_image.shape[:2]
        detections: List[VehicleDetection] = []
        working = gray_image.copy()

        ok, decoded_texts, points, _ = self._detector.detectAndDecodeMulti(working)
        if ok and points is not None:
            for text, quad in zip(decoded_texts, points):
                payload = text.strip()
                if not payload:
                    continue
                u, v, c_dist, corner_pts = _compute_center_metrics(quad, img_w, img_h)
                detections.append(
                    VehicleDetection(
                        source_type='qr',
                        raw_code=payload,
                        center_u=u,
                        center_v=v,
                        center_dist_px=c_dist,
                        corners=corner_pts,
                        confidence=1.0,
                    )
                )
                cv2.fillConvexPoly(working, quad.astype(np.int32), 128)

        # Iterative single-QR pass catches codes skipped by detectAndDecodeMulti
        for _ in range(12):
            text, quad, _ = self._detector.detectAndDecode(working)
            payload = text.strip() if text else ''
            if not payload or quad is None:
                break
            u, v, c_dist, corner_pts = _compute_center_metrics(quad, img_w, img_h)
            detections.append(
                VehicleDetection(
                    source_type='qr',
                    raw_code=payload,
                    center_u=u,
                    center_v=v,
                    center_dist_px=c_dist,
                    corners=corner_pts,
                    confidence=1.0,
                )
            )
            pts_i32 = quad.reshape((-1, 2)).astype(np.int32)
            x, y, w, h = cv2.boundingRect(pts_i32)
            pad = 6
            x0, y0 = max(0, x - pad), max(0, y - pad)
            x1, y1 = min(img_w, x + w + pad), min(img_h, y + h + pad)
            working[y0:y1, x0:x1] = 128

        return detections


class CompositeVehicleDetector:
    """Runs multiple VehicleDetector strategies and merges detections per frame."""

    def __init__(self, detectors: Sequence[VehicleDetector]) -> None:
        self._detectors = list(detectors)

    def detect(self, gray_image: np.ndarray) -> List[VehicleDetection]:
        """Aggregate detections across all registered detectors."""
        all_detections: List[VehicleDetection] = []
        for detector in self._detectors:
            all_detections.extend(detector.detect(gray_image))
        return all_detections


def build_default_detector(
    enable_apriltag: bool = True,
    enable_qr: bool = True,
    apriltag_dict: str = 'DICT_APRILTAG_36h11',
) -> CompositeVehicleDetector:
    """Build the standard v0 detector pipeline according to enabled modalities."""
    detectors: List[VehicleDetector] = []
    if enable_apriltag:
        detectors.append(AprilTagDetector(dict_name=apriltag_dict))
    if enable_qr:
        detectors.append(QrCodeDetector())
    return CompositeVehicleDetector(detectors)


def render_apriltag_patch(
    tag_id: int, size_px: int = 80, dict_name: str = 'DICT_APRILTAG_36h11'
) -> np.ndarray:
    """Render a crisp AprilTag with a white quiet zone for synthetic camera simulation."""
    dict_id = getattr(cv2.aruco, dict_name, cv2.aruco.DICT_APRILTAG_36h11)
    aruco_dict = cv2.aruco.getPredefinedDictionary(dict_id)
    border = max(6, size_px // 8)
    inner_size = max(16, size_px - 2 * border)
    marker = cv2.aruco.generateImageMarker(aruco_dict, tag_id, inner_size)
    return cv2.copyMakeBorder(
        marker, border, border, border, border, cv2.BORDER_CONSTANT, value=255
    )


def render_qr_patch(payload: str, size_px: int = 120) -> np.ndarray:
    """Render a crisp QR code using integer module scaling and a 4-module quiet zone."""
    encoder = cv2.QRCodeEncoder.create()
    raw_qr = encoder.encode(payload)
    modules = max(1, raw_qr.shape[0])
    # Exact integer pixel-per-module scaling avoids uneven module edges in OpenCV QRCodeDetector
    scale = max(3, size_px // (modules + 8))
    qr_px = modules * scale
    quiet = 4 * scale
    resized = cv2.resize(raw_qr, (qr_px, qr_px), interpolation=cv2.INTER_NEAREST)
    return cv2.copyMakeBorder(
        resized, quiet, quiet, quiet, quiet, cv2.BORDER_CONSTANT, value=255
    )
