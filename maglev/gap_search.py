"""Sweep the air gap and find the holding current at each gap value.

For each gap multiplier k in [k_min, k_max] with step k_step, the air gap is
set to g = k * air_gap and a bisection finds the coil current that makes the
lifting force equal the required value. The result is the I(g) characteristic
needed for levitation control.

The mesh is rebuilt for every gap because the mover position changes. A warm
start reuses the previous gap's current as the lower bracket bound (force only
decreases when the gap grows), which keeps the number of solves low.

Outputs (written to results/ only; nothing is opened):
    gap_sweep_table.csv, gap_sweep.json, gap_sweep_curve.png
"""
from dataclasses import replace
from pathlib import Path
import csv
import json

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from parameters import P, Parameters
from geometry import build_mesh
from magnetostatics import solve

G_ACC = 9.80665  # m/s^2


def _cfg(p: Parameters, name: str, default):
    """Read an optional parameter with a fallback default."""
    return getattr(p, name, default)


def _force_at_current(mesh_file: Path, p: Parameters, current: float):
    """Solve at a given current; return fy_N_per_m_track."""
    pk = replace(p, current=float(current))
    res = solve(mesh_file, pk)
    if "fy_N_per_m_track" not in res:
        raise KeyError(
            "solve() did not return 'fy_N_per_m_track'; "
            "use the force-enabled magnetostatics solver."
        )
    return float(res["fy_N_per_m_track"])


def _bisect(mesh_file: Path, p: Parameters, target: float,
            i_lo: float, i_hi: float, tol: float, max_iter: int) -> dict:
    """Bisection for the current giving force == target. Mesh already built."""
    n_solves = 0

    def F(i):
        nonlocal n_solves
        n_solves += 1
        return _force_at_current(mesh_file, p, i)

    # Ensure a valid bracket: f(i_lo) < target < f(i_hi).
    f_lo = F(i_lo)
    while f_lo > target and i_lo > 1e-3:
        i_lo *= 0.5
        f_lo = F(i_lo)
    f_hi = F(i_hi)
    guard = 0
    while f_hi < target and guard < 10:
        i_hi *= 2.0
        f_hi = F(i_hi)
        guard += 1
    if f_hi < target:
        raise RuntimeError(f"Cannot bracket target even at {i_hi:.1f} A.")

    converged = False
    i_sol = 0.5 * (i_lo + i_hi)
    f_sol = None
    for _ in range(max_iter):
        i_mid = 0.5 * (i_lo + i_hi)
        f_mid = F(i_mid)
        if abs(f_mid - target) / target < tol:
            i_sol, f_sol = i_mid, f_mid
            converged = True
            break
        if f_mid < target:
            i_lo = i_mid
        else:
            i_hi = i_mid
        i_sol = 0.5 * (i_lo + i_hi)

    if f_sol is None:
        f_sol = F(i_sol)

    return {"current": i_sol, "force": f_sol,
            "converged": converged, "n_solves": n_solves}


def run_gap_sweep(p: Parameters = P, results: Path | None = None) -> list[dict]:
    results = Path(results) if results is not None else Path("results")
    results.mkdir(parents=True, exist_ok=True)
    mesh_file = results / "ems_u_core_2d.msh"

    base_gap = p.air_gap
    k_min = float(_cfg(p, "gap_sweep_k_min", 0.5))
    k_max = float(_cfg(p, "gap_sweep_k_max", 1.5))
    k_step = float(_cfg(p, "gap_sweep_k_step", 0.05))
    tol = float(_cfg(p, "gap_sweep_tol_force_frac", 0.02))
    max_iter = int(_cfg(p, "gap_sweep_max_iter", 15))
    target_lift = float(_cfg(p, "target_lift_kg_per_m", 1290.0))
    i_cold_lo = float(_cfg(p, "search_current_low", 1.0))
    i_cold_hi = float(_cfg(p, "search_current_high", 60.0))
    sweep_scale = _cfg(p, "gap_sweep_mesh_scale", 2.0)

    target = target_lift * G_ACC  # required upward force, N per metre of track
    print(f"Target lift {target_lift:.1f} kg/m -> {target:.1f} N/m of track")
    print(f"Gap sweep: k = {k_min}..{k_max}, step {k_step} "
          f"(base gap {base_gap*1e3:.1f} mm)")

    n_pts = int(round((k_max - k_min) / k_step)) + 1
    ks = [round(k_min + i * k_step, 10) for i in range(n_pts)]

    rows: list[dict] = []
    prev_current = None

    for k in ks:
        gap = k * base_gap
        pk = replace(p, air_gap=gap)
        # Optionally coarsen the mesh for the sweep to keep runtime manageable.
        pm = pk
        if sweep_scale is not None and float(sweep_scale) > 0:
            pm = replace(pk, mesh_scale=float(sweep_scale))

        print(f"\n=== k={k:.2f} -> gap {gap*1e3:.2f} mm ===")
        try:
            build_mesh(mesh_file, pm)
            if prev_current is None:
                i_lo, i_hi = i_cold_lo, i_cold_hi      # cold start
            else:
                i_lo = prev_current                     # force here < target (gap grew)
                i_hi = prev_current * 2.0
            res = _bisect(mesh_file, pk, target, i_lo, i_hi, tol, max_iter)
            prev_current = res["current"]
            rows.append({
                "gap_multiplier": k,
                "air_gap_mm": gap * 1e3,
                "holding_current_A": res["current"],
                "achieved_force_N_per_m": res["force"],
                "achieved_lift_kg_per_m": res["force"] / G_ACC,
                "converged": res["converged"],
                "n_solves": res["n_solves"],
                "error": "",
            })
            print(f"  -> I = {res['current']:.3f} A, Fy = {res['force']:.1f} N/m, "
                  f"converged={res['converged']}, solves={res['n_solves']}")
        except Exception as exc:  # keep the sweep going on a single bad gap
            rows.append({
                "gap_multiplier": k,
                "air_gap_mm": gap * 1e3,
                "holding_current_A": float("nan"),
                "achieved_force_N_per_m": float("nan"),
                "achieved_lift_kg_per_m": float("nan"),
                "converged": False,
                "n_solves": 0,
                "error": str(exc),
            })
            print(f"  !! gap k={k:.2f} failed: {exc}")

    # ---- Table (CSV) ----
    csv_file = results / "gap_sweep_table.csv"
    with csv_file.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    print(f"\nTable written: {csv_file}")

    # ---- JSON summary ----
    (results / "gap_sweep.json").write_text(json.dumps({
        "base_air_gap_m": base_gap,
        "target_lift_kg_per_m": target_lift,
        "target_force_N_per_m": target,
        "gap_sweep_mesh_scale": sweep_scale,
        "rows": rows,
    }, indent=2), encoding="utf-8")

    # ---- I(g) curve ----
    ok = [r for r in rows if r["converged"]]
    if ok:
        g = np.array([r["air_gap_mm"] for r in ok])
        i = np.array([r["holding_current_A"] for r in ok])
        fig, ax = plt.subplots(figsize=(7, 4.5), constrained_layout=True)
        ax.plot(g, i, "o-", color="tab:blue")
        ax.set_xlabel("Air gap [mm]")
        ax.set_ylabel("Holding current [A]")
        ax.set_title("Required levitation current vs air gap")
        ax.grid(True, alpha=0.3)
        fig.savefig(results / "gap_sweep_curve.png", dpi=180)
        plt.close(fig)
        print(f"Curve written: {results / 'gap_sweep_curve.png'}")

    return rows


if __name__ == "__main__":
    run_gap_sweep()