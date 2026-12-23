#!/usr/bin/env python3
"""Sculpted 3D Wavefront OBJ mesh generator for the Xanh SM (VinFast VF e34) SUV.

Generates 7 separate, watertight, outward-normal-verified OBJ meshes tailored for
Gazebo Harmonic (Ogre2 rendering with backface culling):
  - xanhsm_body.obj
  - xanhsm_glass.obj
  - xanhsm_trim_tires.obj
  - xanhsm_rims.obj
  - xanhsm_lights_front.obj
  - xanhsm_lights_rear.obj
  - xanhsm_taxi_sign.obj

Coordinate frame: Gazebo Z-up (+X front, +Y left, +Z up, Z=0 ground plane).
Dependencies: Python standard library + NumPy only.
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import numpy as np

# ---------------------------------------------------------------------------
# Vehicle constants (VinFast VF e34 / Xanh SM envelope)
# ---------------------------------------------------------------------------
WHEELBASE = 2.61
FRONT_AXLE_X = WHEELBASE * 0.5   # +1.305 m
REAR_AXLE_X = -WHEELBASE * 0.5   # -1.305 m
WHEEL_TRACK_HALF = 0.78          # Y = +-0.78 m
TIRE_RADIUS = 0.34               # Touches Z = 0.00 m
TIRE_WIDTH = 0.24                # Y spans [0.66, 0.90]
RIM_RADIUS = 0.215               # 18-inch alloy visual radius
ROOF_Z = 1.500                   # Clean roof plateau for AprilTag at Z=1.51


# ---------------------------------------------------------------------------
# MeshBuilder with automatic outward-winding verification, normals, and UVs
# ---------------------------------------------------------------------------
class MeshBuilder:
    """Accumulates closed 3D sub-meshes and writes clean Wavefront OBJ files."""

    def __init__(self, name: str) -> None:
        self.name = name
        self._verts: List[np.ndarray] = []
        self._uvs: List[Tuple[float, float]] = []
        self._norms: List[np.ndarray] = []
        # Each face is ((v0, vt0, vn0), (v1, vt1, vn1), (v2, vt2, vn2)) 1-based
        self._faces: List[Tuple[Tuple[int, int, int], ...]] = []

    @property
    def triangle_count(self) -> int:
        return len(self._faces)

    @staticmethod
    def _signed_volume(verts: np.ndarray, tris: np.ndarray) -> float:
        """Signed volume of a closed triangle mesh (positive => outward CCW)."""
        v0 = verts[tris[:, 0]]
        v1 = verts[tris[:, 1]]
        v2 = verts[tris[:, 2]]
        return float(np.sum(np.einsum("ij,ij->i", v0, np.cross(v1, v2))) / 6.0)

    @staticmethod
    def _compute_triplanar_uvs(verts: np.ndarray, norms: np.ndarray) -> np.ndarray:
        """Box-projected UV coordinates for clean, stretch-free shading."""
        abs_n = np.abs(norms)
        uvs = np.zeros((len(verts), 2), dtype=np.float64)
        mx = (abs_n[:, 0] >= abs_n[:, 1]) & (abs_n[:, 0] >= abs_n[:, 2])
        my = (~mx) & (abs_n[:, 1] >= abs_n[:, 2])
        mz = ~(mx | my)
        uvs[mx, 0] = (verts[mx, 1] + 1.0) * 0.5
        uvs[mx, 1] = verts[mx, 2] * 0.5
        uvs[my, 0] = (verts[my, 0] + 2.2) * 0.25
        uvs[my, 1] = verts[my, 2] * 0.5
        uvs[mz, 0] = (verts[mz, 0] + 2.2) * 0.25
        uvs[mz, 1] = (verts[mz, 1] + 1.0) * 0.5
        return uvs

    def add_closed_part(
        self,
        verts: Sequence[Sequence[float]] | np.ndarray,
        tris: Sequence[Sequence[int]] | np.ndarray,
        smooth: bool = True,
        crease_angle_deg: float = 55.0,
        uvs: np.ndarray | None = None,
    ) -> None:
        """Append a closed solid sub-mesh, enforcing outward CCW winding.

        When `smooth=True`, vertex normals are area-weighted across adjacent
        faces within `crease_angle_deg`, preserving crisp automotive feature
        lines and guaranteeing every vertex normal aligns with its face normal.
        """
        v_arr = np.asarray(verts, dtype=np.float64)
        t_arr = np.asarray(tris, dtype=np.int64)
        if len(v_arr) == 0 or len(t_arr) == 0:
            return

        # Filter degenerate triangles
        e1 = v_arr[t_arr[:, 1]] - v_arr[t_arr[:, 0]]
        e2 = v_arr[t_arr[:, 2]] - v_arr[t_arr[:, 0]]
        cross = np.cross(e1, e2)
        areas = np.linalg.norm(cross, axis=1)
        valid = areas > 1e-10
        t_arr = t_arr[valid]
        cross = cross[valid]
        areas = areas[valid]
        if len(t_arr) == 0:
            return

        # Guarantee outward-facing CCW winding via signed volume test
        if self._signed_volume(v_arr, t_arr) < 0.0:
            t_arr = t_arr[:, [0, 2, 1]]
            cross = -cross

        face_normals = cross / areas[:, None]

        # Average vertex normals for triplanar UV projection
        v_avg_norms = np.zeros_like(v_arr)
        for k in range(3):
            np.add.at(v_avg_norms, t_arr[:, k], cross)
        n_len = np.linalg.norm(v_avg_norms, axis=1, keepdims=True)
        v_avg_norms = np.where(
            n_len > 1e-12, v_avg_norms / np.maximum(n_len, 1e-12), [0.0, 0.0, 1.0]
        )
        uv_arr = uvs if uvs is not None else self._compute_triplanar_uvs(v_arr, v_avg_norms)

        v_base = len(self._verts) + 1
        vt_base = len(self._uvs) + 1
        self._verts.extend(v_arr)
        self._uvs.extend((float(u), float(v)) for u, v in uv_arr)

        if not smooth:
            vn_base = len(self._norms) + 1
            self._norms.extend(face_normals)
            for f_idx, tri in enumerate(t_arr):
                i0, i1, i2 = int(tri[0]), int(tri[1]), int(tri[2])
                fn = vn_base + f_idx
                self._faces.append((
                    (v_base + i0, vt_base + i0, fn),
                    (v_base + i1, vt_base + i1, fn),
                    (v_base + i2, vt_base + i2, fn),
                ))
            return

        # Crease-angle-aware smooth vertex normals
        cos_thresh = math.cos(math.radians(crease_angle_deg))
        vert_to_faces: List[List[int]] = [[] for _ in range(len(v_arr))]
        for f_idx, tri in enumerate(t_arr):
            vert_to_faces[int(tri[0])].append(f_idx)
            vert_to_faces[int(tri[1])].append(f_idx)
            vert_to_faces[int(tri[2])].append(f_idx)

        for f_idx, tri in enumerate(t_arr):
            fn = face_normals[f_idx]
            corner_entries = []
            for k in range(3):
                vi = int(tri[k])
                acc = np.zeros(3, dtype=np.float64)
                for adj_f in vert_to_faces[vi]:
                    if float(np.dot(fn, face_normals[adj_f])) >= cos_thresh:
                        acc += cross[adj_f]
                acc_len = float(np.linalg.norm(acc))
                n_vec = acc / acc_len if acc_len > 1e-12 else fn
                if float(np.dot(n_vec, fn)) <= 0.0:
                    n_vec = fn
                self._norms.append(n_vec)
                vn_idx = len(self._norms)
                corner_entries.append((v_base + vi, vt_base + vi, vn_idx))
            self._faces.append(tuple(corner_entries))

    def add_loft(
        self,
        rings: Sequence[np.ndarray],
        cap_start: bool = True,
        cap_end: bool = True,
        smooth: bool = True,
    ) -> None:
        """Loft a sequence of closed rings (each shape (M, 3)) into a watertight solid."""
        n_rings = len(rings)
        m = len(rings[0])
        verts: List[np.ndarray] = []
        for r in rings:
            for p in r:
                verts.append(np.asarray(p, dtype=np.float64))

        tris: List[Tuple[int, int, int]] = []
        for ri in range(n_rings - 1):
            base0 = ri * m
            base1 = (ri + 1) * m
            for j in range(m):
                jn = (j + 1) % m
                a = base0 + j
                b = base0 + jn
                c = base1 + jn
                d = base1 + j
                tris.append((a, b, c))
                tris.append((a, c, d))

        if cap_start:
            c_idx = len(verts)
            verts.append(np.mean(rings[0], axis=0))
            for j in range(m):
                jn = (j + 1) % m
                tris.append((c_idx, jn, j))

        if cap_end:
            c_idx = len(verts)
            verts.append(np.mean(rings[-1], axis=0))
            base = (n_rings - 1) * m
            for j in range(m):
                jn = (j + 1) % m
                tris.append((c_idx, base + j, base + jn))

        self.add_closed_part(np.array(verts), np.array(tris), smooth=smooth)

    def add_box(
        self,
        center: Sequence[float],
        size: Sequence[float],
        rot_euler: Sequence[float] = (0.0, 0.0, 0.0),
        smooth: bool = False,
    ) -> None:
        """Add an oriented box centered at `center` with dimensions `(dx, dy, dz)`."""
        hx, hy, hz = size[0] * 0.5, size[1] * 0.5, size[2] * 0.5
        local = np.array([
            [-hx, -hy, -hz],
            [+hx, -hy, -hz],
            [+hx, +hy, -hz],
            [-hx, +hy, -hz],
            [-hx, -hy, +hz],
            [+hx, -hy, +hz],
            [+hx, +hy, +hz],
            [-hx, +hy, +hz],
        ], dtype=np.float64)
        rot = _euler_xyz_matrix(*rot_euler)
        verts = (local @ rot.T) + np.asarray(center, dtype=np.float64)
        tris = np.array([
            [0, 2, 1], [0, 3, 2],  # -Z
            [4, 5, 6], [4, 6, 7],  # +Z
            [0, 1, 5], [0, 5, 4],  # -Y
            [2, 3, 7], [2, 7, 6],  # +Y
            [1, 2, 6], [1, 6, 5],  # +X
            [3, 0, 4], [3, 4, 7],  # -X
        ], dtype=np.int64)
        self.add_closed_part(verts, tris, smooth=smooth)

    def add_swept_prism(
        self,
        path: Sequence[Sequence[float]],
        half_w: float,
        half_h: float,
        up_hint: Sequence[float] = (0.0, 0.0, 1.0),
        taper: Sequence[float] | None = None,
        smooth: bool = False,
    ) -> None:
        """Sweep a rectangular cross-section along a 3D polyline with end caps."""
        pts = np.asarray(path, dtype=np.float64)
        up_ref = np.asarray(up_hint, dtype=np.float64)
        up_ref = up_ref / np.linalg.norm(up_ref)
        rings: List[np.ndarray] = []

        for i, p in enumerate(pts):
            if i == 0:
                t = pts[1] - pts[0]
            elif i == len(pts) - 1:
                t = pts[-1] - pts[-2]
            else:
                t = pts[i + 1] - pts[i - 1]
            t = t / max(float(np.linalg.norm(t)), 1e-9)

            side = np.cross(up_ref, t)
            if np.linalg.norm(side) < 1e-6:
                side = np.cross(np.array([1.0, 0.0, 0.0]), t)
            side = side / np.linalg.norm(side)
            up = np.cross(t, side)
            up = up / np.linalg.norm(up)

            s = taper[i] if taper is not None else 1.0
            hw = half_w * s
            hh = half_h * s
            ring = np.array([
                p - side * hw - up * hh,
                p + side * hw - up * hh,
                p + side * hw + up * hh,
                p - side * hw + up * hh,
            ], dtype=np.float64)
            rings.append(ring)

        self.add_loft(rings, cap_start=True, cap_end=True, smooth=smooth)

    def add_cylinder_y(
        self,
        center: Sequence[float],
        radius: float,
        width: float,
        segments: int = 16,
        smooth: bool = True,
    ) -> None:
        """Add a closed cylinder aligned along the Y-axis (for hubs/axles)."""
        cx, cy, cz = center
        hw = width * 0.5
        angles = np.linspace(0.0, 2.0 * math.pi, segments, endpoint=False)
        ring0 = np.column_stack([
            cx + radius * np.cos(angles),
            np.full(segments, cy - hw),
            cz + radius * np.sin(angles),
        ])
        ring1 = np.column_stack([
            cx + radius * np.cos(angles),
            np.full(segments, cy + hw),
            cz + radius * np.sin(angles),
        ])
        self.add_loft([ring0, ring1], cap_start=True, cap_end=True, smooth=smooth)

    def add_thick_curved_sheet(
        self,
        grid: np.ndarray,
        thickness: float,
        offset_dir: Sequence[float] | None = None,
        smooth: bool = True,
    ) -> None:
        """Convert a 2D surface grid (nu, nv, 3) into a watertight thin shell."""
        nu, nv, _ = grid.shape
        normals = np.zeros_like(grid)
        for i in range(nu):
            i0 = max(0, i - 1)
            i1 = min(nu - 1, i + 1)
            du = grid[i1] - grid[i0]
            for j in range(nv):
                j0 = max(0, j - 1)
                j1 = min(nv - 1, j + 1)
                dv = grid[i, j1] - grid[i, j0]
                n = np.cross(du[j], dv)
                nl = float(np.linalg.norm(n))
                normals[i, j] = n / nl if nl > 1e-10 else np.array([0.0, 0.0, 1.0])

        if offset_dir is not None:
            ref = np.asarray(offset_dir, dtype=np.float64)
            if float(np.sum(normals * ref)) < 0.0:
                normals = -normals

        outer = grid
        inner = grid - normals * thickness

        n_pts = nu * nv
        verts = np.vstack([outer.reshape(-1, 3), inner.reshape(-1, 3)])
        tris: List[Tuple[int, int, int]] = []

        def oid(i: int, j: int) -> int:
            return i * nv + j

        def iid(i: int, j: int) -> int:
            return n_pts + i * nv + j

        for i in range(nu - 1):
            for j in range(nv - 1):
                a, b, c, d = oid(i, j), oid(i + 1, j), oid(i + 1, j + 1), oid(i, j + 1)
                tris.append((a, b, c))
                tris.append((a, c, d))
                ai, bi, ci, di = iid(i, j), iid(i + 1, j), iid(i + 1, j + 1), iid(i, j + 1)
                tris.append((ai, ci, bi))
                tris.append((ai, di, ci))

        for i in range(nu - 1):
            tris.append((oid(i, 0), iid(i, 0), iid(i + 1, 0)))
            tris.append((oid(i, 0), iid(i + 1, 0), oid(i + 1, 0)))
            tris.append((oid(i, nv - 1), oid(i + 1, nv - 1), iid(i + 1, nv - 1)))
            tris.append((oid(i, nv - 1), iid(i + 1, nv - 1), iid(i, nv - 1)))

        for j in range(nv - 1):
            tris.append((oid(0, j), oid(0, j + 1), iid(0, j + 1)))
            tris.append((oid(0, j), iid(0, j + 1), iid(0, j)))
            tris.append((oid(nu - 1, j), iid(nu - 1, j), iid(nu - 1, j + 1)))
            tris.append((oid(nu - 1, j), iid(nu - 1, j + 1), oid(nu - 1, j + 1)))

        self.add_closed_part(verts, np.array(tris, dtype=np.int64), smooth=smooth)

    def write_obj(self, path: Path) -> int:
        """Write mesh to Wavefront OBJ file and return triangle count."""
        path.parent.mkdir(parents=True, exist_ok=True)
        lines: List[str] = [
            f"# Xanh SM (VinFast VF e34) - {self.name}",
            f"# Vertices: {len(self._verts)}, Triangles: {len(self._faces)}",
            f"o {self.name}",
        ]
        for v in self._verts:
            lines.append(f"v {v[0]:.6f} {v[1]:.6f} {v[2]:.6f}")
        for u, v in self._uvs:
            lines.append(f"vt {u:.5f} {v:.5f}")
        for n in self._norms:
            lines.append(f"vn {n[0]:.6f} {n[1]:.6f} {n[2]:.6f}")
        for f in self._faces:
            a, b, c = f
            lines.append(
                f"f {a[0]}/{a[1]}/{a[2]} {b[0]}/{b[1]}/{b[2]} {c[0]}/{c[1]}/{c[2]}"
            )
        path.write_text("\n".join(lines) + "\n", encoding="utf-8")
        return len(self._faces)


def _euler_xyz_matrix(rx: float, ry: float, rz: float) -> np.ndarray:
    """Intrinsic XYZ Euler rotation matrix (radians)."""
    cx, sx = math.cos(rx), math.sin(rx)
    cy, sy = math.cos(ry), math.sin(ry)
    cz, sz = math.cos(rz), math.sin(rz)
    Rx = np.array([[1, 0, 0], [0, cx, -sx], [0, sx, cx]], dtype=np.float64)
    Ry = np.array([[cy, 0, sy], [0, 1, 0], [-sy, 0, cy]], dtype=np.float64)
    Rz = np.array([[cz, -sz, 0], [sz, cz, 0], [0, 0, 1]], dtype=np.float64)
    return Rz @ Ry @ Rx


# ---------------------------------------------------------------------------
# 1. Sculpted Body Shell (xanhsm_body.obj)
# ---------------------------------------------------------------------------
def _make_body_ring(
    x: float,
    z_bot: float,
    z_sill: float,
    w_sill: float,
    z_mid: float,
    w_mid: float,
    z_belt: float,
    w_belt: float,
    z_upper: float,
    w_upper: float,
    z_roof: float,
    w_roof: float,
    z_top: float,
    nose_pull: float = 0.0,
) -> np.ndarray:
    """Create a 12-point symmetric curved automotive cross-section at station x.

    `nose_pull` subtly curves the outer corners back (positive at front, negative
    at rear) to create authentic rounded front/rear bumper plan-view curvature.
    """
    half_pts = [
        (0.0, z_bot, 0.0),
        (-w_sill, z_sill, 0.70),
        (-w_mid, z_mid, 1.00),
        (-w_belt, z_belt, 0.85),
        (-w_upper, z_upper, 0.65),
        (-w_roof, z_roof, 0.35),
        (0.0, z_top, 0.0),
    ]
    pts: List[List[float]] = []
    for y, z, pull_w in half_pts:
        px = x - nose_pull * (pull_w ** 2)
        pts.append([px, y, z])
    for y, z, pull_w in reversed(half_pts[1:-1]):
        px = x - nose_pull * (pull_w ** 2)
        pts.append([px, -y, z])
    return np.array(pts, dtype=np.float64)


def build_body() -> MeshBuilder:
    """Build the sculpted VinFast VF e34 painted body shell."""
    mb = MeshBuilder("xanhsm_body")

    # Longitudinal stations from rear bumper (-2.13) to front nose (+2.135).
    # Roof plateau X=[+0.34..+0.90], Y=[-0.30..+0.30] sits cleanly at Z=1.498..1.500
    # so the AprilTag card at (x=+0.62, y=0.0, z=1.51) rests flush with zero clipping.
    # Tuple format:
    # (x, z_bot, z_sill, w_sill, z_mid, w_mid, z_belt, w_belt,
    #  z_upper, w_upper, z_roof, w_roof, z_top, nose_pull)
    stations = [
        # Rear bumper nose (rounded tail)
        (-2.130, 0.36, 0.40, 0.62, 0.56, 0.72, 0.72, 0.68, 0.80, 0.60, 0.84, 0.45, 0.85, -0.08),
        (-2.050, 0.28, 0.34, 0.76, 0.58, 0.84, 0.82, 0.80, 0.90, 0.72, 0.94, 0.54, 0.95, -0.05),
        (-1.870, 0.24, 0.30, 0.83, 0.58, 0.88, 0.96, 0.83, 1.04, 0.74, 1.07, 0.56, 1.08, -0.02),
        # Rear axle & D-pillar sweep
        (-1.600, 0.23, 0.30, 0.84, 0.60, 0.89, 1.01, 0.83, 1.18, 0.71, 1.32, 0.55, 1.34, -0.01),
        (-1.320, 0.23, 0.30, 0.85, 0.60, 0.89, 1.00, 0.83, 1.24, 0.70, 1.44, 0.54, 1.46, 0.00),
        # Cabin rear roof (supports taxi sign at X=-0.56..-0.26, Z=1.50)
        (-0.850, 0.22, 0.29, 0.85, 0.59, 0.89, 0.99, 0.83, 1.25, 0.70, 1.494, 0.54, 1.500, 0.00),
        (-0.400, 0.22, 0.29, 0.85, 0.58, 0.89, 0.98, 0.83, 1.25, 0.70, 1.496, 0.54, 1.500, 0.00),
        # Cabin mid-front roof plateau (AprilTag zone X=[+0.34..+0.90], Y=[-0.30..+0.30])
        (+0.100, 0.22, 0.29, 0.85, 0.58, 0.89, 0.97, 0.83, 1.25, 0.70, 1.498, 0.54, 1.500, 0.00),
        (+0.340, 0.22, 0.29, 0.85, 0.58, 0.89, 0.97, 0.83, 1.25, 0.70, 1.498, 0.54, 1.500, 0.00),
        (+0.620, 0.22, 0.29, 0.85, 0.58, 0.89, 0.96, 0.83, 1.25, 0.70, 1.498, 0.54, 1.500, 0.00),
        (+0.900, 0.22, 0.29, 0.85, 0.58, 0.89, 0.96, 0.83, 1.25, 0.70, 1.498, 0.54, 1.500, 0.00),
        # Windshield & A-pillar slope down to cowl
        (+1.180, 0.23, 0.30, 0.85, 0.59, 0.89, 0.95, 0.83, 1.15, 0.72, 1.28, 0.55, 1.29, 0.01),
        (+1.420, 0.23, 0.30, 0.85, 0.59, 0.89, 0.94, 0.82, 0.99, 0.73, 1.02, 0.50, 1.045, 0.02),
        # Sculpted hood power-dome bulge
        (+1.720, 0.24, 0.31, 0.83, 0.58, 0.88, 0.86, 0.80, 0.91, 0.69, 0.94, 0.42, 0.965, 0.04),
        (+1.970, 0.25, 0.32, 0.77, 0.56, 0.84, 0.76, 0.76, 0.81, 0.64, 0.83, 0.38, 0.850, 0.07),
        # Rounded front bumper nose
        (+2.095, 0.27, 0.34, 0.68, 0.52, 0.76, 0.66, 0.69, 0.71, 0.56, 0.73, 0.34, 0.740, 0.09),
        (+2.135, 0.32, 0.38, 0.54, 0.48, 0.62, 0.58, 0.56, 0.62, 0.44, 0.64, 0.26, 0.645, 0.10),
    ]

    rings = [_make_body_ring(*s) for s in stations]
    mb.add_loft(rings, cap_start=True, cap_end=True, smooth=True)

    # Integrated rear roof spoiler lip (X=-1.52..-1.26, Z=1.42..1.47)
    spoiler_rings = []
    for y_val, x_back, z_top_sp in [
        (-0.56, -1.46, 1.455),
        (-0.36, -1.52, 1.468),
        (0.00, -1.54, 1.474),
        (+0.36, -1.52, 1.468),
        (+0.56, -1.46, 1.455),
    ]:
        spoiler_rings.append(np.array([
            [-1.26, y_val, 1.415],
            [x_back, y_val, z_top_sp - 0.030],
            [x_back + 0.02, y_val, z_top_sp],
            [-1.26, y_val, 1.462],
        ], dtype=np.float64))
    mb.add_loft(spoiler_rings, cap_start=True, cap_end=True, smooth=True)

    # Aerodynamic body-colored side mirror housings (left & right)
    for side in (-1.0, 1.0):
        m_rings = [
            np.array([
                [0.98, side * 0.87, 0.995],
                [1.13, side * 0.87, 0.995],
                [1.12, side * 0.87, 1.080],
                [0.99, side * 0.87, 1.075],
            ]),
            np.array([
                [0.97, side * 0.95, 0.985],
                [1.15, side * 0.95, 0.995],
                [1.13, side * 0.95, 1.090],
                [0.98, side * 0.95, 1.080],
            ]),
            np.array([
                [0.99, side * 1.015, 1.005],
                [1.11, side * 1.015, 1.010],
                [1.10, side * 1.015, 1.072],
                [1.00, side * 1.015, 1.068],
            ]),
        ]
        mb.add_loft(m_rings, cap_start=True, cap_end=True, smooth=True)

    # 4 sculpted door handle accents
    for side in (-1.0, 1.0):
        for hx in (0.32, -0.56):
            mb.add_box(
                center=(hx, side * 0.878, 0.865),
                size=(0.17, 0.026, 0.032),
                rot_euler=(0.0, 0.0, side * 0.02),
                smooth=False,
            )

    # Low-profile shark-fin antenna well behind the taxi sign (X=-1.10)
    fin_rings = [
        np.array([
            [-1.18, -0.026, 1.465],
            [-1.00, -0.022, 1.472],
            [-1.00, +0.022, 1.472],
            [-1.18, +0.026, 1.465],
        ]),
        np.array([
            [-1.19, -0.010, 1.535],
            [-1.10, -0.008, 1.525],
            [-1.10, +0.008, 1.525],
            [-1.19, +0.010, 1.535],
        ]),
    ]
    mb.add_loft(fin_rings, cap_start=True, cap_end=True, smooth=False)

    return mb


# ---------------------------------------------------------------------------
# 2. Curved Automotive Glass (xanhsm_glass.obj)
# ---------------------------------------------------------------------------
def build_glass() -> MeshBuilder:
    """Build smooth curved windshield, rear window, and side greenhouse glass."""
    mb = MeshBuilder("xanhsm_glass")

    # Curved Windshield (proud of cyan cabin shell to prevent Ogre2 z-fighting, below Z=1.495)
    u_vals = np.linspace(0.0, 1.0, 5)
    v_vals = np.linspace(-1.0, 1.0, 6)
    ws_grid = np.zeros((len(u_vals), len(v_vals), 3), dtype=np.float64)
    for i, u in enumerate(u_vals):
        x_center = 1.43 - 0.47 * u + 0.035 * math.sin(math.pi * u)
        z_center = 1.055 + 0.425 * u + 0.015 * math.sin(math.pi * u)
        half_w = 0.69 - 0.16 * u
        for j, v in enumerate(v_vals):
            ws_grid[i, j, 0] = x_center - 0.055 * (v ** 2)
            ws_grid[i, j, 1] = half_w * v
            ws_grid[i, j, 2] = z_center - 0.018 * (v ** 2)
    mb.add_thick_curved_sheet(ws_grid, thickness=0.014, offset_dir=(1.0, 0.0, 1.0), smooth=True)

    # Curved Rear Tailgate Glass (proud of cyan hatch shell to prevent Ogre2 z-fighting)
    rw_grid = np.zeros((4, 6, 3), dtype=np.float64)
    for i, u in enumerate(np.linspace(0.0, 1.0, 4)):
        x_center = -1.84 + 0.44 * u - 0.025 * math.sin(math.pi * u)
        z_center = 1.105 + 0.335 * u
        half_w = 0.66 - 0.14 * u
        for j, v in enumerate(np.linspace(-1.0, 1.0, 6)):
            rw_grid[i, j, 0] = x_center + 0.050 * (v ** 2)
            rw_grid[i, j, 1] = half_w * v
            rw_grid[i, j, 2] = z_center - 0.016 * (v ** 2)
    mb.add_thick_curved_sheet(rw_grid, thickness=0.014, offset_dir=(-1.0, 0.0, 1.0), smooth=True)

    # Left & Right Side Window Bands (offset +0.030m proud of cyan greenhouse)
    side_profile = [
        (-1.32, 1.06, 0.835, 1.37, 0.645),
        (-0.85, 1.03, 0.848, 1.43, 0.620),
        (-0.20, 1.01, 0.852, 1.44, 0.615),
        (+0.45, 1.00, 0.852, 1.44, 0.615),
        (+0.86, 0.99, 0.850, 1.42, 0.630),
        (+1.15, 0.98, 0.842, 1.19, 0.750),
    ]
    for side in (-1.0, 1.0):
        sg = np.zeros((len(side_profile), 3, 3), dtype=np.float64)
        for i, (px, zb, yb, zt, yt) in enumerate(side_profile):
            for j, t in enumerate((0.0, 0.5, 1.0)):
                bow = 0.018 * math.sin(math.pi * t)
                sg[i, j, 0] = px
                sg[i, j, 1] = side * (yb + (yt - yb) * t + bow)
                sg[i, j, 2] = zb + (zt - zb) * t
        mb.add_thick_curved_sheet(sg, thickness=0.012, offset_dir=(0.0, side, 0.25), smooth=True)

    return mb


# ---------------------------------------------------------------------------
# 3. Tires, Wheel Arches, Grille, Cladding & Trim (xanhsm_trim_tires.obj)
# ---------------------------------------------------------------------------
def _add_sculpted_tire(
    mb: MeshBuilder,
    cx: float,
    cy: float,
    cz: float,
    r_out: float = TIRE_RADIUS,
    r_in: float = RIM_RADIUS,
    width: float = TIRE_WIDTH,
    segments: int = 16,
) -> None:
    """Add a watertight sculpted tire with beveled sidewalls + inner brake drum."""
    hw = width * 0.5
    profile = [
        (r_in, -hw * 0.84),            # inner bead
        (r_out - 0.028, -hw),          # outer sidewall bulge
        (r_out, -hw * 0.80),           # tread shoulder
        (r_out, +hw * 0.80),           # tread shoulder
        (r_out - 0.028, +hw),          # outer sidewall bulge
        (r_in, +hw * 0.84),            # inner bead
    ]
    n_p = len(profile)
    angles = np.linspace(0.0, 2.0 * math.pi, segments, endpoint=False)

    verts: List[List[float]] = []
    for a in angles:
        ca, sa = math.cos(a), math.sin(a)
        for rad, y_off in profile:
            verts.append([cx + rad * ca, cy + y_off, cz + rad * sa])

    tris: List[Tuple[int, int, int]] = []
    for i in range(segments):
        inext = (i + 1) % segments
        for j in range(n_p):
            jnext = (j + 1) % n_p
            a = i * n_p + j
            b = inext * n_p + j
            c = inext * n_p + jnext
            d = i * n_p + jnext
            tris.append((a, b, c))
            tris.append((a, c, d))

    mb.add_closed_part(np.array(verts), np.array(tris), smooth=True)

    # Dark inner wheel-well / brake-rotor backing disc behind the spokes
    side_sign = 1.0 if cy > 0 else -1.0
    mb.add_cylinder_y(
        center=(cx, cy - side_sign * 0.035, cz),
        radius=r_in * 0.96,
        width=0.05,
        segments=12,
        smooth=False,
    )


def _add_wheel_arch_flare(
    mb: MeshBuilder,
    axle_x: float,
    side: float,
    segments: int = 8,
) -> None:
    """Add a flared curved matte-black SUV wheel arch cladding around one wheel."""
    r_inner = TIRE_RADIUS + 0.042
    r_outer = r_inner + 0.052
    y_in = side * 0.835
    y_out = side * 0.902

    angles = np.linspace(math.radians(-12.0), math.radians(192.0), segments + 1)
    rings: List[np.ndarray] = []
    for a in angles:
        ca, sa = math.cos(a), math.sin(a)
        cz = TIRE_RADIUS
        rings.append(np.array([
            [axle_x + r_inner * ca, y_in, max(0.22, cz + r_inner * sa)],
            [axle_x + r_inner * ca, y_out, max(0.22, cz + r_inner * sa)],
            [axle_x + r_outer * ca, y_out - side * 0.010, max(0.24, cz + r_outer * sa)],
            [axle_x + r_outer * ca, y_in, max(0.24, cz + r_outer * sa)],
        ], dtype=np.float64))
    mb.add_loft(rings, cap_start=True, cap_end=True, smooth=True)


def build_trim_tires() -> MeshBuilder:
    """Build tires, flared wheel arches, lower grille, cladding, stalks, and plates."""
    mb = MeshBuilder("xanhsm_trim_tires")

    # 4 sculpted tires + 4 flared wheel arches
    for ax in (FRONT_AXLE_X, REAR_AXLE_X):
        for side in (-1.0, 1.0):
            _add_sculpted_tire(mb, ax, side * WHEEL_TRACK_HALF, TIRE_RADIUS)
            _add_wheel_arch_flare(mb, ax, side)

    # Lower side rocker cladding between front and rear wheel arches
    for side in (-1.0, 1.0):
        mb.add_box(
            center=(0.0, side * 0.865, 0.270),
            size=(1.82, 0.055, 0.095),
            smooth=False,
        )

    # Front lower bumper air-intake grille + horizontal slat accents
    mb.add_box(center=(2.095, 0.0, 0.405), size=(0.08, 1.04, 0.185), smooth=False)
    for gz in (0.365, 0.405, 0.445):
        mb.add_box(center=(2.132, 0.0, gz), size=(0.024, 0.96, 0.016), smooth=False)

    # Rear lower bumper diffuser / skid valence
    mb.add_box(center=(-2.095, 0.0, 0.365), size=(0.10, 1.16, 0.155), smooth=False)

    # Side mirror stalks (connecting doors to mirror housings)
    for side in (-1.0, 1.0):
        mb.add_box(
            center=(1.04, side * 0.835, 0.985),
            size=(0.09, 0.095, 0.042),
            rot_euler=(side * 0.25, 0.0, 0.0),
            smooth=False,
        )

    # B-pillar and C-pillar vertical blackout trim strips
    for side in (-1.0, 1.0):
        mb.add_box(
            center=(0.05, side * 0.720, 1.225),
            size=(0.095, 0.024, 0.43),
            rot_euler=(side * 0.46, 0.0, 0.0),
            smooth=False,
        )
        mb.add_box(
            center=(-0.82, side * 0.715, 1.230),
            size=(0.085, 0.024, 0.41),
            rot_euler=(side * 0.46, 0.0, 0.0),
            smooth=False,
        )

    # Front and rear license plate frames (Vietnam standard ~0.47m x 0.11m)
    mb.add_box(center=(2.138, 0.0, 0.515), size=(0.020, 0.47, 0.115), smooth=False)
    mb.add_box(center=(-2.138, 0.0, 0.620), size=(0.020, 0.47, 0.115), smooth=False)

    # Flush low-profile roof rails (strictly outside Y=[-0.30..+0.30] AprilTag zone)
    for side in (-1.0, 1.0):
        rail_path = [
            [-1.12, side * 0.555, 1.465],
            [-0.65, side * 0.555, 1.498],
            [+0.15, side * 0.555, 1.500],
            [+0.82, side * 0.555, 1.496],
        ]
        mb.add_swept_prism(rail_path, half_w=0.018, half_h=0.014, smooth=False)

    return mb


# ---------------------------------------------------------------------------
# 4. Detailed 5-Twin-Spoke Alloy Rims (xanhsm_rims.obj)
# ---------------------------------------------------------------------------
def _add_twin_spoke_rim(mb: MeshBuilder, cx: float, cy: float, cz: float) -> None:
    """Build one 5-twin-spoke sculpted alloy rim facing outward."""
    side = 1.0 if cy > 0.0 else -1.0
    face_y = cy + side * (TIRE_WIDTH * 0.5 - 0.018)

    # Outer alloy rim lip ring (12-segment closed torus)
    segs = 12
    r_mid = RIM_RADIUS - 0.008
    r_t = 0.012
    angles = np.linspace(0.0, 2.0 * math.pi, segs, endpoint=False)
    ring_prof = [
        (r_mid - r_t, -0.012),
        (r_mid + r_t, -0.012),
        (r_mid + r_t, +0.012),
        (r_mid - r_t, +0.012),
    ]
    verts: List[List[float]] = []
    for a in angles:
        ca, sa = math.cos(a), math.sin(a)
        for rad, dy in ring_prof:
            verts.append([cx + rad * ca, face_y + dy, cz + rad * sa])
    tris: List[Tuple[int, int, int]] = []
    for i in range(segs):
        inext = (i + 1) % segs
        for j in range(4):
            jnext = (j + 1) % 4
            a = i * 4 + j
            b = inext * 4 + j
            c = inext * 4 + jnext
            d = i * 4 + jnext
            tris.append((a, b, c))
            tris.append((a, c, d))
    mb.add_closed_part(np.array(verts), np.array(tris), smooth=True)

    # Center hub cap (slightly recessed for alloy depth)
    hub_y = face_y - side * 0.016
    mb.add_cylinder_y(center=(cx, hub_y, cz), radius=0.054, width=0.028, segments=10, smooth=True)

    # 5 twin-spokes (10 sculpted radial bars arranged in 5 V-pairs)
    r_start = 0.042
    r_end = RIM_RADIUS - 0.010
    spoke_len = r_end - r_start
    r_center = 0.5 * (r_start + r_end)
    for i in range(5):
        base_ang = i * (2.0 * math.pi / 5.0)
        for pair_offset in (-0.17, +0.17):
            ang = base_ang + pair_offset
            sx = cx + r_center * math.cos(ang)
            sz = cz + r_center * math.sin(ang)
            sy = face_y - side * 0.008
            mb.add_box(
                center=(sx, sy, sz),
                size=(spoke_len, 0.018, 0.017),
                rot_euler=(0.0, -ang, 0.0),
                smooth=False,
            )


def build_rims() -> MeshBuilder:
    """Build all 4 detailed 5-twin-spoke alloy rims."""
    mb = MeshBuilder("xanhsm_rims")
    for ax in (FRONT_AXLE_X, REAR_AXLE_X):
        for side in (-1.0, 1.0):
            _add_twin_spoke_rim(mb, ax, side * WHEEL_TRACK_HALF, TIRE_RADIUS)
    return mb


# ---------------------------------------------------------------------------
# 5. Front V-Wing DRL & Headlights (xanhsm_lights_front.obj)
# ---------------------------------------------------------------------------
def build_lights_front() -> MeshBuilder:
    """Build iconic VinFast V-wing front LED DRL bar and lower headlamp clusters."""
    mb = MeshBuilder("xanhsm_lights_front")

    # Iconic VinFast V-wing LED DRL sweeping outward & upward from center nose
    for side in (-1.0, 1.0):
        wing_path = [
            [2.138, side * 0.010, 0.605],
            [2.126, side * 0.140, 0.650],
            [2.100, side * 0.340, 0.688],
            [2.055, side * 0.540, 0.718],
            [1.995, side * 0.695, 0.742],
        ]
        mb.add_swept_prism(
            wing_path,
            half_w=0.015,
            half_h=0.015,
            taper=[0.75, 1.0, 1.05, 1.0, 0.65],
            smooth=False,
        )

    # Lower LED projector headlamp pods (left & right)
    for side in (-1.0, 1.0):
        mb.add_box(
            center=(2.060, side * 0.625, 0.585),
            size=(0.085, 0.195, 0.082),
            rot_euler=(0.0, 0.12, -side * 0.28),
            smooth=False,
        )

    # Center V-emblem illuminated accent
    for side in (-1.0, 1.0):
        v_arm = [
            [2.142, 0.0, 0.585],
            [2.138, side * 0.048, 0.648],
        ]
        mb.add_swept_prism(v_arm, half_w=0.009, half_h=0.009, smooth=False)

    return mb


# ---------------------------------------------------------------------------
# 6. Rear V-Wing Taillight Bar (xanhsm_lights_rear.obj)
# ---------------------------------------------------------------------------
def build_lights_rear() -> MeshBuilder:
    """Build iconic VinFast V-wing rear LED taillight bar and spoiler brake light."""
    mb = MeshBuilder("xanhsm_lights_rear")

    # Full-width sweeping rear V-wing LED taillight bar
    for side in (-1.0, 1.0):
        rear_wing = [
            [-2.132, side * 0.010, 0.795],
            [-2.122, side * 0.160, 0.840],
            [-2.095, side * 0.400, 0.865],
            [-2.045, side * 0.620, 0.885],
            [-1.965, side * 0.765, 0.902],
        ]
        mb.add_swept_prism(
            rear_wing,
            half_w=0.017,
            half_h=0.020,
            taper=[0.70, 1.0, 1.05, 1.15, 0.75],
            smooth=False,
        )

    # Lower rear bumper corner reflectors / fog lamps
    for side in (-1.0, 1.0):
        mb.add_box(
            center=(-2.110, side * 0.62, 0.455),
            size=(0.032, 0.17, 0.034),
            rot_euler=(0.0, 0.0, side * 0.20),
            smooth=False,
        )

    # High-mounted center stop lamp (CHMSL) under rear spoiler lip
    mb.add_box(center=(-1.535, 0.0, 1.452), size=(0.028, 0.30, 0.022), smooth=False)

    return mb


# ---------------------------------------------------------------------------
# 7. Aerodynamic Beveled Xanh SM Taxi Roof Sign (xanhsm_taxi_sign.obj)
# ---------------------------------------------------------------------------
def build_taxi_sign() -> MeshBuilder:
    """Build aerodynamic beveled Xanh SM taxi sign in X=[-0.56..-0.26], Y=[-0.26..+0.26], Z=[1.50..1.66]."""
    mb = MeshBuilder("xanhsm_taxi_sign")

    # Low-profile mounting gasket sitting flush on the roof at Z=1.500..1.520
    mb.add_box(center=(-0.41, 0.0, 1.510), size=(0.24, 0.44, 0.020), smooth=False)

    # Main aerodynamic beveled wedge housing lofted along Y from -0.26 to +0.26
    def sign_ring(y_val: float, shrink_x: float, shrink_z: float) -> np.ndarray:
        x_rear = -0.56 + shrink_x
        x_front = -0.26 - shrink_x
        z_bot = 1.515 + shrink_z * 0.4
        z_top = 1.660 - shrink_z
        return np.array([
            [x_rear + 0.015, y_val, z_bot],
            [x_front - 0.010, y_val, z_bot],
            [x_front, y_val, z_bot + 0.032],
            [x_front - 0.055, y_val, z_top - 0.022],
            [x_front - 0.095, y_val, z_top],
            [x_rear + 0.080, y_val, z_top],
            [x_rear + 0.035, y_val, z_top - 0.025],
            [x_rear, y_val, z_bot + 0.032],
        ], dtype=np.float64)

    sign_rings = [
        sign_ring(-0.260, 0.028, 0.026),
        sign_ring(-0.225, 0.008, 0.008),
        sign_ring(-0.180, 0.000, 0.000),
        sign_ring(+0.180, 0.000, 0.000),
        sign_ring(+0.225, 0.008, 0.008),
        sign_ring(+0.260, 0.028, 0.026),
    ]
    mb.add_loft(sign_rings, cap_start=True, cap_end=True, smooth=True)

    # Raised front & rear display bezel strips for crisp visual definition
    mb.add_box(
        center=(-0.300, 0.0, 1.592),
        size=(0.016, 0.38, 0.072),
        rot_euler=(0.0, -0.44, 0.0),
        smooth=False,
    )
    mb.add_box(
        center=(-0.525, 0.0, 1.590),
        size=(0.016, 0.38, 0.072),
        rot_euler=(0.0, +0.34, 0.0),
        smooth=False,
    )

    return mb


# ---------------------------------------------------------------------------
# Public API & CLI Entrypoint
# ---------------------------------------------------------------------------
def generate_all(output_dir: Path) -> Dict[str, int]:
    """Generate all 7 sculpted Xanh SM (VinFast VF e34) OBJ meshes in `output_dir`."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    builders: List[Tuple[str, MeshBuilder]] = [
        ("xanhsm_body.obj", build_body()),
        ("xanhsm_glass.obj", build_glass()),
        ("xanhsm_trim_tires.obj", build_trim_tires()),
        ("xanhsm_rims.obj", build_rims()),
        ("xanhsm_lights_front.obj", build_lights_front()),
        ("xanhsm_lights_rear.obj", build_lights_rear()),
        ("xanhsm_taxi_sign.obj", build_taxi_sign()),
    ]

    counts: Dict[str, int] = {}
    for filename, builder in builders:
        counts[filename] = builder.write_obj(output_dir / filename)
    return counts


def main() -> None:
    out_dir = Path(__file__).resolve().parent / "models" / "xanhsm_vfe34" / "meshes"
    counts = generate_all(out_dir)
    total = sum(counts.values())
    print(f"Generated 7 Xanh SM VF e34 OBJ meshes in {out_dir}:")
    for fname, n_tris in counts.items():
        print(f"  {fname:<26s} {n_tris:5d} tris")
    print(f"  {'TOTAL':<26s} {total:5d} tris")


if __name__ == "__main__":
    main()
