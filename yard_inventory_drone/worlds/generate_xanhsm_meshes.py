"""Procedural 3D Wavefront OBJ mesh generator for a Xanh SM (VinFast VF e34) electric SUV.

Outputs 7 separate outward-normal `.obj` meshes in Gazebo Harmonic Z-up frame
(+X front, +Y left, +Z up, Z=0 ground plane) so Ogre2 renders native SDF PBR
materials cleanly without MTL compatibility issues:
  - xanhsm_body.obj          (sculpted SUV body, hood, cabin, side mirrors)
  - xanhsm_glass.obj         (windshield, rear hatch glass, side windows)
  - xanhsm_trim_tires.obj    (4 tires, bumpers, side rockers, wheel arches, roof rails)
  - xanhsm_rims.obj          (4 metallic 5-spoke alloy rims)
  - xanhsm_lights_front.obj  (VinFast V-wing front LED DRL + headlights)
  - xanhsm_lights_rear.obj   (VinFast V-wing rear LED taillight strip)
  - xanhsm_taxi_sign.obj     (Xanh SM illuminated roof beacon behind AprilTag)
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import numpy as np

Vec3 = Tuple[float, float, float]


class MeshBuilder:
    """Accumulates triangles with guaranteed outward-facing normals for Wavefront OBJ export."""

    def __init__(self, name: str) -> None:
        self.name = name
        self.triangles: List[Tuple[Vec3, Vec3, Vec3]] = []

    def add_tri(self, a: Vec3, b: Vec3, c: Vec3) -> None:
        """Append one triangle (a, b, c) with counter-clockwise outward winding."""
        self.triangles.append((a, b, c))

    def add_quad(self, a: Vec3, b: Vec3, c: Vec3, d: Vec3) -> None:
        """Split a CCW planar/nearly-planar quad into two outward triangles."""
        self.add_tri(a, b, c)
        self.add_tri(a, c, d)

    def add_box(
        self, center: Vec3, size: Vec3, yaw_rad: float = 0.0, pitch_rad: float = 0.0
    ) -> None:
        """Add a closed 6-face box centered at `center` with optional pitch and yaw."""
        hx, hy, hz = size[0] * 0.5, size[1] * 0.5, size[2] * 0.5
        corners = [
            (-hx, -hy, -hz),
            (hx, -hy, -hz),
            (hx, hy, -hz),
            (-hx, hy, -hz),
            (-hx, -hy, hz),
            (hx, -hy, hz),
            (hx, hy, hz),
            (-hx, hy, hz),
        ]
        cp, sp = math.cos(pitch_rad), math.sin(pitch_rad)
        cy, sy = math.cos(yaw_rad), math.sin(yaw_rad)
        transformed: List[Vec3] = []
        for lx, ly, lz in corners:
            # Pitch around Y then Yaw around Z
            px = lx * cp + lz * sp
            py = ly
            pz = -lx * sp + lz * cp
            wx = px * cy - py * sy + center[0]
            wy = px * sy + py * cy + center[1]
            wz = pz + center[2]
            transformed.append((wx, wy, wz))

        v = transformed
        # Outward CCW faces
        self.add_quad(v[0], v[3], v[2], v[1])  # bottom (-Z)
        self.add_quad(v[4], v[5], v[6], v[7])  # top (+Z)
        self.add_quad(v[1], v[2], v[6], v[5])  # front (+X)
        self.add_quad(v[3], v[0], v[4], v[7])  # rear (-X)
        self.add_quad(v[2], v[3], v[7], v[6])  # left (+Y)
        self.add_quad(v[0], v[1], v[5], v[4])  # right (-Y)

    def add_lofted_x(self, stations: Sequence[Tuple[float, float, float, float, float]]) -> None:
        """Loft a closed sculpted fuselage along X.

        Each station is (x, half_width_bottom, z_bottom, half_width_top, z_top).
        Stations must be ordered strictly increasing in X (rear -> front).
        """
        rings: List[List[Vec3]] = []
        for x, wb, zb, wt, zt in stations:
            # 4-corner ring ordered CCW when viewed from +X looking toward -X:
            # right-bottom, right-top, left-top, left-bottom
            rings.append(
                [
                    (x, -wb, zb),
                    (x, -wt, zt),
                    (x, wt, zt),
                    (x, wb, zb),
                ]
            )

        # Rear cap (normal -X)
        r0 = rings[0]
        self.add_quad(r0[0], r0[1], r0[2], r0[3])

        # Side, top, bottom strips between consecutive rings
        for idx in range(len(rings) - 1):
            a = rings[idx]
            b = rings[idx + 1]
            for j in range(4):
                jn = (j + 1) % 4
                self.add_quad(a[j], b[j], b[jn], a[jn])

        # Front cap (normal +X)
        rn = rings[-1]
        self.add_quad(rn[3], rn[2], rn[1], rn[0])

    def add_y_cylinder(
        self, center: Vec3, radius: float, width_y: float, segments: int = 20
    ) -> None:
        """Add a closed wheel/rim cylinder aligned along the Y axle."""
        cx, cy, cz = center
        hy = width_y * 0.5
        right_ring: List[Vec3] = []
        left_ring: List[Vec3] = []
        for i in range(segments):
            ang = 2.0 * math.pi * i / segments
            x = cx + radius * math.cos(ang)
            z = cz + radius * math.sin(ang)
            right_ring.append((x, cy - hy, z))
            left_ring.append((x, cy + hy, z))

        right_center = (cx, cy - hy, cz)
        left_center = (cx, cy + hy, cz)

        for i in range(segments):
            inext = (i + 1) % segments
            # Tread strip (outward radial normal)
            self.add_quad(right_ring[i], right_ring[inext], left_ring[inext], left_ring[i])
            # Right cap (-Y normal)
            self.add_tri(right_center, right_ring[inext], right_ring[i])
            # Left cap (+Y normal)
            self.add_tri(left_center, left_ring[i], left_ring[inext])

    def write_obj(self, path: Path) -> int:
        """Export accumulated triangles to a Wavefront OBJ with per-face flat normals & UVs."""
        path.parent.mkdir(parents=True, exist_ok=True)
        lines = [f'# Xanh SM VinFast VF e34 mesh: {self.name}', f'o {self.name}']
        v_idx = 1
        n_idx = 1
        for a, b, c in self.triangles:
            va = np.array(a, dtype=np.float64)
            vb = np.array(b, dtype=np.float64)
            vc = np.array(c, dtype=np.float64)
            normal = np.cross(vb - va, vc - va)
            norm_len = float(np.linalg.norm(normal))
            if norm_len < 1e-10:
                continue
            normal /= norm_len
            for pt in (a, b, c):
                lines.append(f'v {pt[0]:.5f} {pt[1]:.5f} {pt[2]:.5f}')
                lines.append(f'vt {(pt[0] + 2.5) / 5.0:.4f} {(pt[1] + 1.2) / 2.4:.4f}')
            lines.append(f'vn {normal[0]:.5f} {normal[1]:.5f} {normal[2]:.5f}')
            lines.append(
                f'f {v_idx}/{v_idx}/{n_idx} {v_idx + 1}/{v_idx + 1}/{n_idx} {v_idx + 2}/{v_idx + 2}/{n_idx}'
            )
            v_idx += 3
            n_idx += 1

        path.write_text('\n'.join(lines) + '\n', encoding='utf-8')
        return n_idx - 1


def _build_body() -> MeshBuilder:
    """Sculpted VinFast VF e34 cyan SUV lower body, hood, tapered cabin, and mirrors."""
    m = MeshBuilder('xanhsm_body')
    # Sculpted lower SUV body raised cleanly above wheel axles (Z_bottom >= 0.34m)
    # so all 4 tires and 5-spoke rims sit proudly inside visible wheel arches.
    m.add_lofted_x(
        [
            (-2.12, 0.72, 0.40, 0.76, 0.96),   # rear liftgate base
            (-1.82, 0.82, 0.36, 0.86, 1.00),   # rear bumper / quarter
            (-1.00, 0.84, 0.34, 0.87, 1.00),   # rear door beltline
            (0.95, 0.84, 0.34, 0.87, 0.96),    # front door / cowl
            (1.62, 0.82, 0.35, 0.83, 0.90),    # sloped hood
            (2.02, 0.75, 0.36, 0.73, 0.78),    # front nose taper
            (2.14, 0.66, 0.38, 0.63, 0.68),    # front fascia nose
        ]
    )
    # Lower mid-body sill strictly between front and rear wheel arches (X: -0.92..+0.92)
    m.add_box(center=(0.0, 0.0, 0.28), size=(1.82, 1.66, 0.16))
    # Upper greenhouse cabin core with flat roof at Z=1.50 spanning X=[-1.15, +0.90]
    # so the 0.48x0.48m AprilTag centered at (x=+0.62, y=0.0) rests flush at Z=1.51m.
    m.add_lofted_x(
        [
            (-1.90, 0.76, 0.98, 0.60, 1.44),   # sleek sloped hatchback D-pillar
            (-1.18, 0.80, 0.99, 0.63, 1.50),   # rear roof edge
            (0.90, 0.80, 0.95, 0.63, 1.50),    # front roof edge (flat plateau)
            (1.42, 0.79, 0.92, 0.70, 1.04),    # raked windshield base into hood
        ]
    )
    # Left and right painted side mirrors
    m.add_box(center=(0.82, 0.94, 1.04), size=(0.17, 0.16, 0.10), yaw_rad=-0.18)
    m.add_box(center=(0.82, -0.94, 1.04), size=(0.17, 0.16, 0.10), yaw_rad=0.18)
    # Rear roof spoiler lip
    m.add_box(center=(-1.62, 0.0, 1.47), size=(0.30, 1.22, 0.045), pitch_rad=0.10)
    return m


def _build_glass() -> MeshBuilder:
    """Dark tinted front windshield, rear hatchback window, and side windows."""
    m = MeshBuilder('xanhsm_glass')
    # Front windshield matching A-pillar slope cleanly
    m.add_box(center=(1.18, 0.0, 1.26), size=(0.68, 1.28, 0.03), pitch_rad=0.74)
    # Rear hatchback glass flush with D-pillar slope
    m.add_box(center=(-1.56, 0.0, 1.23), size=(0.74, 1.22, 0.03), pitch_rad=-0.60)
    # Left and right side greenhouse glass strips
    m.add_box(center=(-0.15, 0.735, 1.23), size=(2.02, 0.05, 0.38))
    m.add_box(center=(-0.15, -0.735, 1.23), size=(2.02, 0.05, 0.38))
    return m


def _build_trim_and_tires() -> MeshBuilder:
    """4 cylindrical tires, lower matte-black SUV cladding, bumpers, and roof rails."""
    m = MeshBuilder('xanhsm_trim_tires')
    wheel_positions = [
        (1.305, 0.79, 0.34),
        (1.305, -0.79, 0.34),
        (-1.305, 0.79, 0.34),
        (-1.305, -0.79, 0.34),
    ]
    for pos in wheel_positions:
        m.add_y_cylinder(center=pos, radius=0.34, width_y=0.24, segments=22)

    # Matte-black SUV wheel-arch cladding caps above each wheel
    for wx, side in ((1.305, 1.0), (1.305, -1.0), (-1.305, 1.0), (-1.305, -1.0)):
        m.add_box(center=(wx, side * 0.855, 0.70), size=(0.76, 0.06, 0.07))

    # Front & rear matte-black lower bumper valances
    m.add_box(center=(2.10, 0.0, 0.28), size=(0.16, 1.50, 0.16))
    m.add_box(center=(-2.09, 0.0, 0.30), size=(0.16, 1.48, 0.16))
    # Front grille dark insert
    m.add_box(center=(2.145, 0.0, 0.56), size=(0.04, 1.10, 0.24))
    # Side matte-black rocker sills between wheel arches
    m.add_box(center=(0.0, 0.855, 0.22), size=(1.80, 0.06, 0.10))
    m.add_box(center=(0.0, -0.855, 0.22), size=(1.80, 0.06, 0.10))
    # Twin roof rails kept outside Y=±0.57m so they never touch the 0.48m roof AprilTag
    m.add_box(center=(-0.20, 0.57, 1.525), size=(1.90, 0.045, 0.045))
    m.add_box(center=(-0.20, -0.57, 1.525), size=(1.90, 0.045, 0.045))
    return m


def _build_rims() -> MeshBuilder:
    """4 metallic alloy wheel hubs with 5-spoke accents on outer wheel faces."""
    m = MeshBuilder('xanhsm_rims')
    wheel_positions = [
        (1.305, 0.79, 0.34, 1.0),
        (1.305, -0.79, 0.34, -1.0),
        (-1.305, 0.79, 0.34, 1.0),
        (-1.305, -0.79, 0.34, -1.0),
    ]
    for wx, wy, wz, side in wheel_positions:
        m.add_y_cylinder(center=(wx, wy, wz), radius=0.21, width_y=0.252, segments=16)
        # 5 radial spokes slightly proud of outer rim face
        outer_y = wy + side * 0.126
        for k in range(5):
            ang = k * (2.0 * math.pi / 5.0)
            sx = wx + 0.10 * math.cos(ang)
            sz = wz + 0.10 * math.sin(ang)
            m.add_box(center=(sx, outer_y, sz), size=(0.18, 0.015, 0.038), pitch_rad=-ang)
    return m


def _build_lights_front() -> MeshBuilder:
    """Iconic VinFast V-shaped front LED DRL wing bar and headlight pods."""
    m = MeshBuilder('xanhsm_lights_front')
    # Left & right V-wing DRL bars angling up from center badge
    m.add_box(center=(2.145, 0.33, 0.70), size=(0.04, 0.64, 0.045), yaw_rad=-0.10)
    m.add_box(center=(2.145, -0.33, 0.70), size=(0.04, 0.64, 0.045), yaw_rad=0.10)
    # Central V chevron point
    m.add_box(center=(2.155, 0.0, 0.65), size=(0.04, 0.14, 0.10))
    # Lower corner LED headlight housings
    m.add_box(center=(2.07, 0.64, 0.62), size=(0.12, 0.24, 0.13), yaw_rad=-0.22)
    m.add_box(center=(2.07, -0.64, 0.62), size=(0.12, 0.24, 0.13), yaw_rad=0.22)
    return m


def _build_lights_rear() -> MeshBuilder:
    """Iconic VinFast full-width V-shaped rear LED taillight bar."""
    m = MeshBuilder('xanhsm_lights_rear')
    m.add_box(center=(-2.125, 0.34, 0.86), size=(0.04, 0.68, 0.055), yaw_rad=0.06)
    m.add_box(center=(-2.125, -0.34, 0.86), size=(0.04, 0.68, 0.055), yaw_rad=-0.06)
    m.add_box(center=(-2.135, 0.0, 0.83), size=(0.04, 0.14, 0.09))
    return m


def _build_taxi_sign() -> MeshBuilder:
    """Compact illuminated Xanh SM taxi roof sign placed well behind the roof AprilTag."""
    m = MeshBuilder('xanhsm_taxi_sign')
    # Base plinth & tapered illuminated beacon at X=-0.42 (AprilTag is at X=+0.62 -> >0.65m gap)
    m.add_lofted_x(
        [
            (-0.56, 0.26, 1.50, 0.22, 1.66),
            (-0.28, 0.26, 1.50, 0.22, 1.66),
        ]
    )
    return m


def generate_all(output_dir: Path) -> Dict[str, int]:
    """Generate all 7 Xanh SM VF e34 OBJ meshes into `output_dir` and return triangle counts."""
    builders = [
        ('xanhsm_body.obj', _build_body()),
        ('xanhsm_glass.obj', _build_glass()),
        ('xanhsm_trim_tires.obj', _build_trim_and_tires()),
        ('xanhsm_rims.obj', _build_rims()),
        ('xanhsm_lights_front.obj', _build_lights_front()),
        ('xanhsm_lights_rear.obj', _build_lights_rear()),
        ('xanhsm_taxi_sign.obj', _build_taxi_sign()),
    ]
    counts: Dict[str, int] = {}
    for filename, builder in builders:
        counts[filename] = builder.write_obj(output_dir / filename)
    return counts


def main() -> None:
    out_dir = Path(__file__).resolve().parent / 'models' / 'xanhsm_vfe34' / 'meshes'
    counts = generate_all(out_dir)
    total = sum(counts.values())
    for name, count in counts.items():
        print(f'  {name}: {count} triangles')
    print(f'Total triangles per Xanh SM car: {total} -> {out_dir}')


if __name__ == '__main__':
    main()
