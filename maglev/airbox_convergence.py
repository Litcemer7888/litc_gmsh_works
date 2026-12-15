"""Air-box size convergence study.

The device stays fixed while the air box is scaled by a list of factors.
Because the mesh size field is tied to the material interfaces, the near-device
resolution is identical for every factor: only the truncation boundary moves.
This isolates the effect of the A_z = 0 boundary condition.

Outputs (written to results/, never opened):
  airbox_convergence.csv, airbox_convergence.json, airbox_convergence.png
"""
from dataclasses import replace
from pathlib import Path
import csv
import json

import numpy as np
import matplotlib
matplotlib.use("Agg")  # non-interactive backend: figures are only saved
import matplotlib.pyplot as plt

from parameters import P, Parameters
from geometry import build_mesh
from magnetostatics import solve
from run_utils import prepare_results

ROOT = Path(__file__).resolve().parent


def run_study(p: Parameters = P, results: Path | None = None) -> list[dict]:
    results = prepare_results(ROOT) if results is None else results
    mesh_dir = results / "airbox_meshes"
    mesh_dir.mkdir(parents=True, exist_ok=True)

    records: list[dict] = []
    for factor in p.airbox_factors:
        pk = replace(
            p,
            air_box_x=p.air_box_x * factor,
            air_box_y_min=p.air_box_y_min * factor,
            air_box_y_max=p.air_box_y_max * factor,
        )
        print(f"\n=== Air-box factor {factor:g} "
              f"(x=+-{pk.air_box_x:.3f} m, y={pk.air_box_y_min:.3f}..{pk.air_box_y_max:.3f} m) ===")

        mesh_file = mesh_dir / f"airbox_k{factor:.2f}.msh"
        build_mesh(mesh_file, pk)
        res = solve(mesh_file, pk)

        iron = np.isin(res["materials"], (2, 3))
        records.append({
            "factor": float(factor),
            "air_box_x": float(pk.air_box_x),
            "air_box_y_min": float(pk.air_box_y_min),
            "air_box_y_max": float(pk.air_box_y_max),
            "n_cells": int(len(res["triangles"])),
            "n_nodes": int(len(res["xy"])),
            "peak_b_overall_T": float(res["bmag_elem"].max()),
            "peak_b_iron_T": float(res["bmag_elem"][iron].max()) if iron.any() else 0.0,
            "min_mu_r_iron": float(res["mu_r_elem"][iron].min()) if iron.any() else 0.0,
            "energy_proxy": res["energy"],                    # renamed in the new solver
            "fy_gap_proxy": res["fy_N_per_m_depth"],          # Maxwell stress per metre of depth
            "newton_converged": res["newton_converged"],
            "newton_iterations": res["newton_iterations"],
        })
        if not p.airbox_keep_meshes:
            mesh_file.unlink(missing_ok=True)

    # Relative change between consecutive box sizes.
    keys = ("energy_proxy", "fy_gap_proxy", "peak_b_iron_T")
    for i, rec in enumerate(records):
        for key in keys:
            if i == 0:
                rec[f"d_{key}"] = None
            else:
                prev = records[i - 1][key]
                rec[f"d_{key}"] = abs(rec[key] - prev) / abs(prev) if prev != 0 else None

    # Smallest factor whose metrics are already within tolerance.
    recommended = None
    for rec in records[1:]:
        if all(rec[f"d_{k}"] is not None and rec[f"d_{k}"] < p.airbox_tol for k in keys):
            recommended = rec["factor"]
            break

    # ---- CSV ----
    csv_file = results / "airbox_convergence.csv"
    with csv_file.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(records[0].keys()))
        writer.writeheader()
        writer.writerows(records)
    print(f"\nConvergence table written: {csv_file}")

    # ---- JSON ----
    json_file = results / "airbox_convergence.json"
    json_file.write_text(json.dumps({
        "tolerance": p.airbox_tol,
        "mesh_scale": p.mesh_scale,
        "recommended_factor": recommended,
        "records": records,
    }, indent=2), encoding="utf-8")
    print(f"Convergence report written: {json_file}")

    # ---- PNG ----
    factors = np.array([r["factor"] for r in records])
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5), constrained_layout=True)

    for key, label in (("energy_proxy", "Energy proxy"),
                       ("fy_gap_proxy", "Gap force proxy"),
                       ("peak_b_iron_T", "Peak |B| in iron")):
        vals = np.array([r[key] for r in records])
        ref = vals[-1] if vals[-1] != 0 else 1.0
        axes[0].plot(factors, vals / ref, "o-", label=label)
    axes[0].set_xlabel("Air-box scale factor")
    axes[0].set_ylabel("Value / value at largest box")
    axes[0].set_title("Metric convergence")
    axes[0].grid(True, alpha=0.3)
    axes[0].legend()

    for key, label in (("energy_proxy", "Energy proxy"),
                       ("fy_gap_proxy", "Gap force proxy"),
                       ("peak_b_iron_T", "Peak |B| in iron")):
        d = [r[f"d_{key}"] for r in records]
        xs = [f for f, v in zip(factors, d) if v is not None]
        ys = [v for v in d if v is not None]
        axes[1].semilogy(xs, ys, "o-", label=label)
    axes[1].axhline(p.airbox_tol, color="k", ls="--", lw=1.0, label="tolerance")
    axes[1].set_xlabel("Air-box scale factor")
    axes[1].set_ylabel("Relative change vs previous step")
    axes[1].set_title("Step-to-step change")
    axes[1].grid(True, alpha=0.3, which="both")
    axes[1].legend()

    png_file = results / "airbox_convergence.png"
    fig.savefig(png_file, dpi=180)
    plt.close(fig)
    print(f"Convergence plot written: {png_file}")

    if recommended is None:
        print(f"No factor reached the {p.airbox_tol:.1%} tolerance; extend airbox_factors.")
    else:
        print(f"Recommended air-box factor: {recommended:g}")

    return records


if __name__ == "__main__":
    run_study()