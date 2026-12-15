"""Independent force check by virtual work (co-energy derivative).

At constant current the force along a coordinate equals +dW'/dx. Increasing
the gap moves the magnet away from the rail, so the attractive (upward) force is

    F_y = -dW'/dg

evaluated with a central difference. W' from the 2D solve is per metre of depth,
so F_y comes out per metre of depth as well.

Note: each gap value rebuilds the mesh, so a small mesh-induced noise remains.
The Maxwell-stress value from magnetostatics.solve is the primary result; this
is a cross-check.
"""
from dataclasses import replace
from pathlib import Path
import json

from parameters import P, Parameters, G_ACC
from geometry import build_mesh
from magnetostatics import solve


def virtual_work_force(work_dir: Path, p: Parameters = P,
                       delta: float | None = None) -> dict:
    """Central-difference co-energy derivative with respect to the air gap."""
    work_dir = Path(work_dir)
    work_dir.mkdir(parents=True, exist_ok=True)
    d = p.virtual_work_delta if delta is None else delta

    runs = {}
    for sign, tag in ((-1, "minus"), (0, "nominal"), (+1, "plus")):
        gap = p.air_gap + sign * d
        pk = replace(p, air_gap=gap, run_virtual_work_check=False)
        mesh_file = work_dir / f"vw_{tag}.msh"
        print(f"\n--- Virtual work: gap = {gap*1e3:.3f} mm ---")
        build_mesh(mesh_file, pk)
        res = solve(mesh_file, pk)
        runs[tag] = {"gap": gap, "coenergy": res["coenergy"],
                     "fy_N_per_m_depth": res["fy_N_per_m_depth"]}

    dW = runs["plus"]["coenergy"] - runs["minus"]["coenergy"]
    fy_depth = -dW / (2.0 * d)
    fy_N = fy_depth * p.stack_depth
    fy_per_track = fy_N / p.model_length_along_track

    mst_depth = runs["nominal"]["fy_N_per_m_depth"]
    rel = abs(fy_depth - mst_depth) / abs(mst_depth) if mst_depth != 0 else None

    out = {
        "delta_m": d,
        "coenergy_minus": runs["minus"]["coenergy"],
        "coenergy_nominal": runs["nominal"]["coenergy"],
        "coenergy_plus": runs["plus"]["coenergy"],
        "fy_N_per_m_depth": fy_depth,
        "fy_N": fy_N,
        "fy_N_per_m_track": fy_per_track,
        "lift_kg_per_m_track": fy_per_track / G_ACC,
        "maxwell_fy_N_per_m_depth": mst_depth,
        "relative_difference": rel,
    }
    print(f"\nVirtual work: Fy = {fy_N:.3f} N "
          f"({fy_per_track:.1f} N/m of track)")
    if rel is not None:
        print(f"Maxwell vs virtual work: {rel*100:.2f} % difference")
    return out


if __name__ == "__main__":
    root = Path(__file__).resolve().parent
    results = root / "results"
    results.mkdir(exist_ok=True)
    report = virtual_work_force(results / "virtual_work", P)
    path = results / "virtual_work_force.json"
    path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"Virtual-work report written: {path}")