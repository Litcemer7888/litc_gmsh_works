"""Build the mesh, solve with saturation, compute forces and save results.

All outputs are written to disk only -- no viewers are launched.
Previous results are archived into results_{N}/ before each run.
"""
from dataclasses import asdict
from pathlib import Path
import json
import re
import shutil

import numpy as np

from parameters import P, G_ACC
from geometry import build_mesh, CORE, RAIL
from magnetostatics import solve
from visualize import make_plot
from forces import virtual_work_force

ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / "results"
_RUN_DIR_PATTERN = re.compile(r"^results_(\d+)$")


def _next_run_number(root: Path) -> int:
    max_n = 0
    for entry in root.iterdir():
        if entry.is_dir():
            m = _RUN_DIR_PATTERN.fullmatch(entry.name)
            if m:
                max_n = max(max_n, int(m.group(1)))
    return max_n + 1


def _prepare_results() -> Path:
    if RESULTS.exists() and any(RESULTS.iterdir()):
        dst = ROOT / f"results_{_next_run_number(ROOT)}"
        dst.mkdir(parents=True, exist_ok=True)
        files = [f for f in RESULTS.iterdir() if f.is_file()]
        for f in files:
            shutil.copy2(f, dst / f.name)
        print(f"Archived {len(files)} file(s) -> '{dst.name}'")
        shutil.rmtree(RESULTS)
    RESULTS.mkdir(parents=True, exist_ok=True)
    return RESULTS


def main() -> None:
    results = _prepare_results()
    mesh_file = results / "ems_u_core_2d.msh"

    print("--- 1. Building geometry and mesh ---")
    build_mesh(mesh_file, P)

    print("\n--- 2. Solving magnetostatics with saturation ---")
    result = solve(mesh_file, P)

    print("\n--- 3. Saving field data ---")
    np.savez_compressed(
        results / "field_solution.npz",
        xy=result["xy"], triangles=result["triangles"],
        potential=result["potential"],
        bx_node=result["bx_node"], by_node=result["by_node"],
        bx_elem=result["bx_elem"], by_elem=result["by_elem"],
        bmag_elem=result["bmag_elem"], materials=result["materials"],
        element_area=result["element_area"], mu_r_elem=result["mu_r_elem"],
    )

    iron = np.isin(result["materials"], (RAIL, CORE))
    report = {
        "parameters": asdict(P),
        "saturation": {
            "nonlinear": result["nonlinear"],
            "newton_converged": result["newton_converged"],
            "newton_iterations": result["newton_iterations"],
            "newton_history": result["newton_history"],
            "peak_b_iron_T": float(result["bmag_elem"][iron].max()) if iron.any() else 0.0,
            "min_mu_r_iron": float(result["mu_r_elem"][iron].min()) if iron.any() else 0.0,
        },
        "energies": {
            "energy_J_per_m_depth": result["energy"],
            "coenergy_J_per_m_depth": result["coenergy"],
        },
        "forces_maxwell": {
            "fy_N_per_m_depth": result["fy_N_per_m_depth"],
            "fx_N_per_m_depth": result["fx_N_per_m_depth"],
            "fy_N": result["fy_N"],
            "fx_N": result["fx_N"],
            "fy_N_per_m_track": result["fy_N_per_m_track"],
            "fx_N_per_m_track": result["fx_N_per_m_track"],
            "lift_kg_per_m_track": result["fy_N_per_m_track"] / G_ACC,
        },
    }

    if P.run_virtual_work_check:
        print("\n--- 4. Virtual-work cross-check ---")
        report["forces_virtual_work"] = virtual_work_force(results / "virtual_work", P)

    (results / "run_report.json").write_text(
        json.dumps(report, indent=2), encoding="utf-8"
    )

    print("\n--- 5. Plot ---")
    make_plot(result, results / "magnetic_field.png", P)

    print("\nDone. Outputs:")
    for path in sorted(results.iterdir()):
        print(f"    - {path.name}")


if __name__ == "__main__":
    main()