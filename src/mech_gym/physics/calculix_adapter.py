"""Optional 3D CalculiX (ccx) Cross-Solver Verification Adapter.

Runs real 3D/2D CalculiX FEA jobs when `ccx` (CalculiX 2.23+) is available via
`MECH_GYM_CCX`, `ELIDOT_CCX`, or PATH, enabling dual-solver cross-checks
against the built-in SciPy/NumPy FEM core.
"""

from __future__ import annotations

import os
import re
import shutil
import subprocess
import tempfile
from pathlib import Path
from typing import Any


def find_calculix_binary() -> Path | None:
    """Locate a real CalculiX `ccx` binary (verifying it is CalculiX, not another CLI)."""
    candidates: list[str] = []
    for env_key in ("MECH_GYM_CCX", "ELIDOT_CCX"):
        v = os.environ.get(env_key)
        if v:
            candidates.append(v)
    which_ccx = shutil.which("ccx")
    if which_ccx:
        candidates.append(which_ccx)

    for cand in candidates:
        p = Path(cand)
        if not p.exists():
            continue
        try:
            proc = subprocess.run([str(p), "-v"], capture_output=True, text=True, timeout=5)
            out = (proc.stdout or "") + (proc.stderr or "")
            if "CalculiX" in out or "This is Version" in out:
                return p
        except Exception:
            continue
    return None


def run_calculix_cantilever_check(
    length_mm: float = 200.0,
    width_mm: float = 20.0,
    height_mm: float = 10.0,
    E_mpa: float = 210000.0,
    nu: float = 0.30,
    tip_load_n: float = 100.0,
    ccx_path: Path | None = None,
) -> dict[str, Any]:
    """Run a real CalculiX C3D20R cantilever brick check and compare to Euler-Bernoulli."""
    bin_path = ccx_path or find_calculix_binary()
    if bin_path is None:
        return {"available": False, "reason": "CalculiX (ccx) binary not found"}

    # Build a clean multi-element C3D20R beam deck (10 elements along length)
    nx = 10
    dx = length_mm / nx
    nodes: list[tuple[int, float, float, float]] = []
    node_map: dict[tuple[int, int, int], int] = {}
    nid = 1
    for ix in range(2 * nx + 1):
        for iy in range(3):
            for iz in range(3):
                # C3D20R uses corner + edge midside nodes only (skip face/body centers)
                odd_cnt = (ix % 2) + (iy % 2) + (iz % 2)
                if odd_cnt > 1:
                    continue
                x = ix * (dx / 2.0)
                y = iy * (width_mm / 2.0)
                z = iz * (height_mm / 2.0)
                nodes.append((nid, x, y, z))
                node_map[(ix, iy, iz)] = nid
                nid += 1

    elems: list[tuple[int, list[int]]] = []
    for e in range(nx):
        x0, xm, x1 = 2 * e, 2 * e + 1, 2 * e + 2
        conn = [
            node_map[(x0, 0, 0)], node_map[(x1, 0, 0)], node_map[(x1, 2, 0)], node_map[(x0, 2, 0)],
            node_map[(x0, 0, 2)], node_map[(x1, 0, 2)], node_map[(x1, 2, 2)], node_map[(x0, 2, 2)],
            node_map[(xm, 0, 0)], node_map[(x1, 1, 0)], node_map[(xm, 2, 0)], node_map[(x0, 1, 0)],
            node_map[(xm, 0, 2)], node_map[(x1, 1, 2)], node_map[(xm, 2, 2)], node_map[(x0, 1, 2)],
            node_map[(x0, 0, 1)], node_map[(x1, 0, 1)], node_map[(x1, 2, 1)], node_map[(x0, 2, 1)],
        ]
        elems.append((e + 1, conn))

    fixed_nodes = [n for (ix, _, _), n in node_map.items() if ix == 0]
    tip_nodes = [n for (ix, _, _), n in node_map.items() if ix == 2 * nx]
    per_node_load = -tip_load_n / len(tip_nodes)

    lines = ["*HEADING", "MechGym CalculiX Cantilever Cross-Check", "*NODE"]
    for n, x, y, z in nodes:
        lines.append(f"{n}, {x:.6f}, {y:.6f}, {z:.6f}")
    lines.append("*ELEMENT, TYPE=C3D20, ELSET=EALL")
    for eid, conn in elems:
        lines.append(f"{eid}, " + ", ".join(str(c) for c in conn[:15]) + ",")
        lines.append("  " + ", ".join(str(c) for c in conn[15:]))
    lines.append("*NSET, NSET=NFIX")
    lines.append(", ".join(str(n) for n in fixed_nodes))
    lines.append("*NSET, NSET=NTIP")
    lines.append(", ".join(str(n) for n in tip_nodes))
    lines.extend(
        [
            "*MATERIAL, NAME=MAT1",
            "*ELASTIC",
            f"{E_mpa:.2f}, {nu:.4f}",
            "*SOLID SECTION, ELSET=EALL, MATERIAL=MAT1",
            "*BOUNDARY",
            "NFIX, 1, 3, 0.0",
            "*STEP",
            "*STATIC",
            "*CLOAD",
            f"NTIP, 3, {per_node_load:.6f}",
            "*NODE PRINT, NSET=NTIP",
            "U",
            "*END STEP",
        ]
    )

    with tempfile.TemporaryDirectory(prefix="mech_gym_ccx_") as tmp:
        inp = Path(tmp) / "cantilever.inp"
        inp.write_text("\n".join(lines) + "\n")
        proc = subprocess.run([str(bin_path), "-i", "cantilever"], cwd=tmp, capture_output=True, text=True, timeout=30)
        dat = Path(tmp) / "cantilever.dat"
        if proc.returncode != 0 or not dat.exists():
            return {"available": True, "ok": False, "stderr": proc.stderr[-500:]}
        txt = dat.read_text()
        uz_vals = []
        for line in txt.splitlines():
            m = re.match(r"^\s*(\d+)\s+([-+0-9.eE]+)\s+([-+0-9.eE]+)\s+([-+0-9.eE]+)\s*$", line)
            if m:
                uz_vals.append(abs(float(m.group(4))))
        if not uz_vals:
            return {"available": True, "ok": False, "reason": "No displacement rows parsed from .dat"}
        ccx_defl_mm = sum(uz_vals) / len(uz_vals)
        I_mm4 = width_mm * (height_mm**3) / 12.0
        eb_mm = tip_load_n * (length_mm**3) / (3.0 * E_mpa * I_mm4)
        rel_err_pct = abs(ccx_defl_mm - eb_mm) / max(1e-9, eb_mm) * 100.0
        return {
            "available": True,
            "ok": True,
            "ccx_binary": str(bin_path),
            "ccx_tip_deflection_mm": round(ccx_defl_mm, 5),
            "euler_bernoulli_mm": round(eb_mm, 5),
            "rel_diff_pct": round(rel_err_pct, 3),
        }
