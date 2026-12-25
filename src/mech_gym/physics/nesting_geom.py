"""Exact 2D Irregular Sheet-Metal Nesting Verifier & Reference Solvers.

Enforces strict geometric and manufacturing constraints via Shapely:
- Zero polygon overlap (`max_overlap_mm2 < 1e-3`)
- Laser kerf & thermal bridge web clearance (`min_clearance_mm >= kerf_mm`)
- Sheet boundary containment (`x in [0, sheet_width]`, `y >= 0`)
- Anisotropic rolling-grain angle lock (e.g. allowed_angles = [0, 180] for grain-locked parts)
"""

from __future__ import annotations

from typing import Any

from shapely import affinity
from shapely.geometry import Polygon


def build_part_kit(variant: str = "standard") -> list[dict[str, Any]]:
    """Construct realistic non-convex CNC / laser sheet-metal part kits (mm)."""
    if variant == "standard":
        templates = [
            ("L-Bracket-240", [(0, 0), (240, 0), (240, 62), (68, 62), (68, 220), (0, 220)], 4, [0, 90, 180, 270]),
            ("L-Bracket-190", [(0, 0), (190, 0), (190, 52), (55, 52), (55, 175), (0, 175)], 4, [0, 90, 180, 270]),
            ("U-Channel-260", [(0, 0), (260, 0), (260, 165), (205, 165), (205, 52), (55, 52), (55, 165), (0, 165)], 3, [0, 90, 180, 270]),
            ("T-Stiffener-210", [(0, 0), (210, 0), (210, 56), (132, 56), (132, 170), (78, 170), (78, 56), (0, 56)], 3, [0, 90, 180, 270]),
            ("Step-Flange-220", [(0, 0), (150, 0), (150, 68), (220, 68), (220, 130), (72, 130), (72, 62), (0, 62)], 3, [0, 90, 180, 270]),
            ("Gusset-Tri-145", [(0, 0), (145, 0), (0, 125)], 4, [0, 90, 180, 270]),
            ("Tab-Notch-110", [(0, 0), (110, 0), (110, 74), (80, 74), (80, 48), (30, 48), (30, 74), (0, 74)], 4, [0, 90, 180, 270]),
            ("Spacer-Hex-88", [(18, 0), (70, 0), (88, 34), (70, 68), (18, 68), (0, 34)], 4, [0, 90, 180, 270]),
        ]
    elif variant == "anisotropic_thermal":
        # Harder frontier kit: rolled alloy grain-locked brackets (0/180 only) + deep pockets + thin webs
        templates = [
            ("Grain-L-260", [(0, 0), (260, 0), (260, 58), (64, 58), (64, 235), (0, 235)], 4, [0, 180]),
            ("Grain-U-280", [(0, 0), (280, 0), (280, 175), (220, 175), (220, 50), (60, 50), (60, 175), (0, 175)], 3, [0, 180]),
            ("C-Frame-210", [(0, 0), (210, 0), (210, 150), (155, 150), (155, 108), (58, 108), (58, 150), (0, 150)], 3, [0, 90, 180, 270]),
            ("Z-Rib-230", [(0, 0), (155, 0), (155, 64), (230, 64), (230, 122), (76, 122), (76, 58), (0, 58)], 4, [0, 90, 180, 270]),
            ("Gusset-140", [(0, 0), (140, 0), (0, 118)], 6, [0, 90, 180, 270]),
            ("Shim-Notch-96", [(0, 0), (96, 0), (96, 68), (68, 68), (68, 42), (28, 42), (28, 68), (0, 68)], 6, [0, 90, 180, 270]),
        ]
    else:
        raise ValueError(f"Unknown nesting kit variant: {variant}")

    parts: list[dict[str, Any]] = []
    for name, coords, qty, allowed_angles in templates:
        poly = Polygon(coords)
        assert poly.is_valid and poly.area > 0
        for q in range(qty):
            parts.append(
                {
                    "id": f"{name}#{q + 1}",
                    "group": name,
                    "coords": coords,
                    "poly": poly,
                    "area": float(poly.area),
                    "allowed_angles": list(allowed_angles),
                }
            )
    return parts


def normalize_origin(poly: Polygon) -> Polygon:
    minx, miny, _, _ = poly.bounds
    return affinity.translate(poly, xoff=-minx, yoff=-miny)


def place_polygon(base_poly: Polygon, x: float, y: float, angle_deg: float) -> Polygon:
    rot = normalize_origin(affinity.rotate(base_poly, angle_deg, origin="centroid"))
    return affinity.translate(rot, xoff=x, yoff=y)


def verify_nesting_layout(
    parts: list[dict[str, Any]],
    placements: list[dict[str, Any]],
    sheet_width_mm: float,
    min_clearance_mm: float,
) -> dict[str, Any]:
    """Deterministically verify a proposed nesting placement list."""
    by_id = {p["id"]: p for p in parts}
    violations: list[str] = []

    if len(placements) != len(parts):
        violations.append(f"placement count {len(placements)} != part count {len(parts)}")

    seen: set[str] = set()
    polys: list[tuple[str, Polygon]] = []
    total_area = 0.0
    max_y = 0.0

    for item in placements:
        pid = str(item["id"])
        if pid not in by_id:
            violations.append(f"unknown part id {pid}")
            continue
        if pid in seen:
            violations.append(f"duplicate placement for {pid}")
            continue
        seen.add(pid)
        part = by_id[pid]
        angle = float(item["angle_deg"]) % 360.0
        allowed = [float(a) % 360.0 for a in part["allowed_angles"]]
        if not any(abs(angle - a) < 1e-3 for a in allowed):
            violations.append(f"{pid} angle {angle} not in allowed {allowed}")

        poly = place_polygon(part["poly"], float(item["x_mm"]), float(item["y_mm"]), angle)
        minx, miny, maxx, maxy = poly.bounds
        if minx < -1e-3 or miny < -1e-3 or maxx > sheet_width_mm + 1e-3:
            violations.append(f"{pid} out of sheet bounds ({minx:.1f},{miny:.1f},{maxx:.1f},{maxy:.1f})")
        max_y = max(max_y, maxy)
        total_area += float(poly.area)
        polys.append((pid, poly))

    max_overlap = 0.0
    min_dist = float("inf")
    n = len(polys)
    for i in range(n):
        id_i, pi = polys[i]
        bi = pi.bounds
        for j in range(i + 1, n):
            id_j, pj = polys[j]
            bj = pj.bounds
            # Fast AABB pre-filter with clearance margin
            if (
                bi[2] + min_clearance_mm < bj[0]
                or bj[2] + min_clearance_mm < bi[0]
                or bi[3] + min_clearance_mm < bj[1]
                or bj[3] + min_clearance_mm < bi[1]
            ):
                continue
            ov = float(pi.intersection(pj).area)
            if ov > max_overlap:
                max_overlap = ov
            d = float(pi.distance(pj))
            if d < min_dist:
                min_dist = d
            if ov >= 1e-3:
                violations.append(f"overlap {id_i} vs {id_j}: {ov:.3f} mm2")
            elif d + 1e-2 < min_clearance_mm:
                violations.append(f"clearance {id_i} vs {id_j}: {d:.2f} mm < {min_clearance_mm:.2f} mm")

    used_length_mm = max_y + min_clearance_mm if polys else 0.0
    utilization_pct = (total_area / (sheet_width_mm * used_length_mm)) * 100.0 if used_length_mm > 0 else 0.0

    return {
        "feasible": len(violations) == 0,
        "used_length_mm": round(used_length_mm, 2),
        "utilization_pct": round(utilization_pct, 2),
        "total_part_area_mm2": round(total_area, 2),
        "max_overlap_mm2": round(max_overlap, 6),
        "min_clearance_observed_mm": round(min_dist if min_dist < 1e8 else min_clearance_mm, 3),
        "violations": violations,
        "placed_polys": polys,
    }


def solve_aabb_strip_baseline(
    parts: list[dict[str, Any]],
    sheet_width_mm: float,
    min_clearance_mm: float,
) -> list[dict[str, Any]]:
    """Naive ERP/CAM axis-aligned bounding-box shelf packer."""
    ordered = sorted(parts, key=lambda p: (p["poly"].bounds[3] - p["poly"].bounds[1], p["area"]), reverse=True)
    placements: list[dict[str, Any]] = []
    x_cur = min_clearance_mm
    y_cur = min_clearance_mm
    shelf_h = 0.0
    for item in ordered:
        angle = float(item["allowed_angles"][0])
        p0 = place_polygon(item["poly"], 0.0, 0.0, angle)
        w, h = p0.bounds[2], p0.bounds[3]
        if x_cur + w + min_clearance_mm > sheet_width_mm:
            x_cur = min_clearance_mm
            y_cur += shelf_h + min_clearance_mm
            shelf_h = 0.0
        placements.append({"id": item["id"], "x_mm": round(x_cur, 2), "y_mm": round(y_cur, 2), "angle_deg": angle})
        x_cur += w + min_clearance_mm
        shelf_h = max(shelf_h, h)
    return placements


def solve_interlocking_nester(
    parts: list[dict[str, Any]],
    sheet_width_mm: float,
    min_clearance_mm: float,
    grid_step_mm: float = 24.0,
) -> list[dict[str, Any]]:
    """Multi-angle exact Shapely concave-interlocking bottom-left polygon nester."""
    half_clear = min_clearance_mm * 0.51  # slight safety buffer so observed distance >= min_clearance_mm

    variants: dict[str, list[tuple[float, Polygon, Polygon, float, float]]] = {}
    for item in parts:
        vlist = []
        for ang in item["allowed_angles"]:
            rot = place_polygon(item["poly"], 0.0, 0.0, float(ang))
            w, h = rot.bounds[2], rot.bounds[3]
            if w + 2.0 * min_clearance_mm > sheet_width_mm:
                continue
            buf = rot.buffer(half_clear, join_style=2)
            vlist.append((float(ang), rot, buf, w, h))
        variants[item["id"]] = vlist

    # Orderings: concave enclosures first, largest area first, tallest bounding box first
    orderings = [
        sorted(parts, key=lambda p: (p["poly"].convex_hull.area - p["area"], p["area"]), reverse=True),
        sorted(parts, key=lambda p: p["area"], reverse=True),
        sorted(parts, key=lambda p: (p["poly"].bounds[3] - p["poly"].bounds[1], p["area"]), reverse=True),
    ]

    best_placements: list[dict[str, Any]] = []
    best_len = float("inf")

    for ordered in orderings:
        placements: list[dict[str, Any]] = []
        placed_bufs: list[Polygon] = []
        placed_bounds: list[tuple[float, float, float, float]] = []
        cur_max_y = 0.0

        def _collides(cand_buf: Polygon, cand_b: tuple[float, float, float, float], skip_idx: int = -1) -> bool:
            for idx_p, (pb, pb_b) in enumerate(zip(placed_bufs, placed_bounds)):
                if idx_p == skip_idx:
                    continue
                if cand_b[2] <= pb_b[0] or pb_b[2] <= cand_b[0] or cand_b[3] <= pb_b[1] or pb_b[3] <= cand_b[1]:
                    continue
                if cand_buf.intersects(pb) and cand_buf.intersection(pb).area > 1e-4:
                    return True
            return False

        for item in ordered:
            x_anchors: set[float] = {min_clearance_mm}
            y_anchors: set[float] = {min_clearance_mm}
            for pb, (bx0, by0, bx1, by1) in zip(placed_bufs, placed_bounds):
                for xv in (bx0, bx1 + 0.2, (bx0 + bx1) * 0.5):
                    if min_clearance_mm <= xv < sheet_width_mm - 10.0:
                        x_anchors.add(round(xv, 1))
                for yv in (by0, by1 + 0.2, (by0 + by1) * 0.5):
                    if yv >= min_clearance_mm:
                        y_anchors.add(round(yv, 1))
                for vx, vy in pb.exterior.coords:
                    if min_clearance_mm <= vx < sheet_width_mm - 10.0:
                        x_anchors.add(round(vx, 1))
                    if vy >= min_clearance_mm:
                        y_anchors.add(round(vy, 1))

            gx = min_clearance_mm
            while gx < sheet_width_mm - 20.0:
                x_anchors.add(round(gx, 1))
                gx += grid_step_mm
            gy = min_clearance_mm
            while gy <= cur_max_y + grid_step_mm:
                y_anchors.add(round(gy, 1))
                gy += grid_step_mm

            xs = sorted(x_anchors)
            ys = sorted(y_anchors)

            best_pose: tuple[float, float, float, float, float, Polygon, float] | None = None
            for ang, rot, buf, w, h in variants[item["id"]]:
                max_x_allowed = sheet_width_mm - w - min_clearance_mm
                for yv in ys:
                    if best_pose is not None and (yv + h) > best_pose[0] + 1e-3:
                        break
                    for xv in xs:
                        if xv > max_x_allowed + 1e-6:
                            break
                        cand_top = max(cur_max_y, yv + h)
                        score_key = (cand_top, yv + 0.5 * h, xv)
                        if best_pose is not None and score_key >= (best_pose[0], best_pose[1], best_pose[2]):
                            continue

                        cand_b = (xv - half_clear, yv - half_clear, xv + w + half_clear, yv + h + half_clear)
                        cand_buf = affinity.translate(buf, xoff=xv, yoff=yv)
                        if not _collides(cand_buf, cand_b):
                            best_pose = (score_key[0], score_key[1], score_key[2], xv, yv, cand_buf, ang)
                            break

            if best_pose is None:
                ang, rot, buf, w, h = variants[item["id"]][0]
                xv, yv = min_clearance_mm, cur_max_y + min_clearance_mm
                cand_buf = affinity.translate(buf, xoff=xv, yoff=yv)
                best_pose = (yv + h, yv, xv, xv, yv, cand_buf, ang)

            _, _, _, bx, by, bbuf, bang = best_pose
            # Binary-search slide compaction (down then left) to close remaining air gaps
            for step_y in (40.0, 20.0, 10.0, 4.0, 1.5, 0.5):
                while by - step_y >= min_clearance_mm:
                    nbuf = affinity.translate(bbuf, xoff=0.0, yoff=-step_y)
                    if not _collides(nbuf, nbuf.bounds):
                        bbuf = nbuf
                        by -= step_y
                    else:
                        break
            for step_x in (40.0, 20.0, 10.0, 4.0, 1.5, 0.5):
                while bx - step_x >= min_clearance_mm:
                    nbuf = affinity.translate(bbuf, xoff=-step_x, yoff=0.0)
                    if not _collides(nbuf, nbuf.bounds):
                        bbuf = nbuf
                        bx -= step_x
                    else:
                        break

            placed_bufs.append(bbuf)
            placed_bounds.append(bbuf.bounds)
            cur_max_y = max(cur_max_y, bbuf.bounds[3] - half_clear)
            placements.append({"id": item["id"], "x_mm": round(bx, 2), "y_mm": round(by, 2), "angle_deg": bang})

        if cur_max_y < best_len:
            best_len = cur_max_y
            best_placements = placements

    return best_placements
