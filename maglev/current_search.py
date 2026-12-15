"""Binary search for the coil current that produces the required levitation force.

At a fixed geometry and air gap the lifting force grows monotonically with the
coil current (saturation only reduces the slope), so bisection converges
reliably. The mesh is built once -- it does not depend on the current -- and
only the field solve is repeated for each trial current.

Run:  python current_search.py
All outputs are written to results/ only; nothing is opened.
"""
from dataclasses import replace
from pathlib import Path
import csv
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from parameters import P, Parameters
from geometry import build_mesh
from magnetostatics import solve

G_ACC = 9.80665  # m/s^2


def _cfg(p: Parameters, name: str, default):
    """Read an optional search parameter with a fallback default."""
    return getattr(p, name, default)


def _force_at_current(mesh_file: Path, p: Parameters, current: float):
    """Solve the field at a given current; return (fy_N_per_m_track, result)."""
    pk = replace(p, current=float(current))
    res = solve(mesh_file, pk)
    if "fy_N_per_m_track" not in res:
        raise KeyError(
            "solve() did not return 'fy_N_per_m_track'; "
            "use the force-enabled magnetostatics solver."
        )
    return float(res["fy_N_per_m_track"]), res


def find_holding_current(p: Parameters = P, results: Path | None = None) -> dict:
    results = Path(results) if results is not None else Path("results")
    results.mkdir(parents=True, exist_ok=True)
    mesh_file = results / "ems_u_core_2d.msh"

    target_lift = float(_cfg(p, "target_lift_kg_per_m", 1290.0))
    i_lo = float(_cfg(p, "search_current_low", 1.0))
    i_hi = float(_cfg(p, "search_current_high", 60.0))
    tol = float(_cfg(p, "search_tol_force_frac", 0.005))
    max_iter = int(_cfg(p, "search_max_iter", 25))

    target = target_lift * G_ACC  # required upward force, N per metre of track
    print(f"Target lift {target_lift:.1f} kg/m -> required force {target:.1f} N/m of track")

    # Mesh is current-independent; build it once.
    build_mesh(mesh_file, p)

    history: list[dict] = []

    def record(current: float, force: float, note: str = "") -> None:
        history.append({"current_A": float(current),
                        "fy_N_per_m_track": float(force),
                        "note": note})

    # ---- Bracket the target so that f(i_lo) < target < f(i_hi) ----
    f_lo, _ = _force_at_current(mesh_file, p, i_lo)
    record(i_lo, f_lo, "lower bracket")
    f_hi, _ = _force_at_current(mesh_file, p, i_hi)
    record(i_hi, f_hi, "upper bracket")

    guard = 0
    while f_hi < target and guard < 8:
        i_hi *= 2.0
        f_hi, _ = _force_at_current(mesh_file, p, i_hi)
        record(i_hi, f_hi, "upper bracket (expanded)")
        guard += 1
    if f_hi < target:
        raise RuntimeError(
            f"Could not bracket the target: force at {i_hi:.1f} A is "
            f"{f_hi:.1f} N/m < {target:.1f} N/m. Raise search_current_high."
        )
    while f_lo > target and i_lo > 1e-3 and guard < 8:
        i_lo *= 0.5
        f_lo, _ = _force_at_current(mesh_file, p, i_lo)
        record(i_lo, f_lo, "lower bracket (shrunk)")
        guard += 1

    print(f"Bracket: I={i_lo:.3f} A -> {f_lo:.1f} N/m, "
          f"I={i_hi:.3f} A -> {f_hi:.1f} N/m")

    # ---- Bisection ----
    i_sol = 0.5 * (i_lo + i_hi)
    f_sol = None
    converged = False
    for it in range(1, max_iter + 1):
        i_mid = 0.5 * (i_lo + i_hi)
        f_mid, _ = _force_at_current(mesh_file, p, i_mid)
        rel = abs(f_mid - target) / target
        record(i_mid, f_mid, f"bisect {it}")
        print(f"[{it:2d}] I={i_mid:8.3f} A  Fy={f_mid:10.1f} N/m  "
              f"(target {target:.1f}, rel.err {rel*100:.2f}%)")
        if rel < tol:
            i_sol, f_sol = i_mid, f_mid
            converged = True
            break
        if f_mid < target:
            i_lo = i_mid
        else:
            i_hi = i_mid
        i_sol = 0.5 * (i_lo + i_hi)

    if f_sol is None:
        # Max iterations reached: evaluate the best remaining estimate.
        f_sol, _ = _force_at_current(mesh_file, p, i_sol)
        record(i_sol, f_sol, "final estimate")

    achieved_lift = f_sol / G_ACC
    print(f"\nResult: I = {i_sol:.3f} A gives Fy = {f_sol:.1f} N/m "
          f"({achieved_lift:.1f} kg/m), converged={converged}")

    # ---- Outputs ----
    report = {
        "target_lift_kg_per_m": target_lift,
        "target_force_N_per_m_track": target,
        "found_current_A": i_sol,
        "achieved_force_N_per_m_track": f_sol,
        "achieved_lift_kg_per_m": achieved_lift,
        "converged": converged,
        "history": history,
    }
    (results / "current_search.json").write_text(
        json.dumps(report, indent=2), encoding="utf-8")

    with (results / "current_search_history.csv").open("w", newline="",
                                                        encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=["current_A", "fy_N_per_m_track", "note"])
        writer.writeheader()
        writer.writerows(history)

    # Force-current curve.
    order = sorted(range(len(history)), key=lambda i: history[i]["current_A"])
    cur = [history[i]["current_A"] for i in order]
    frc = [history[i]["fy_N_per_m_track"] for i in order]
    fig, ax = plt.subplots(figsize=(7, 4.5), constrained_layout=True)
    ax.plot(cur, frc, "o-", color="tab:blue")
    ax.axhline(target, color="k", ls="--", lw=1, label="required force")
    ax.axvline(i_sol, color="tab:red", ls=":", lw=1.2,
               label=f"found I = {i_sol:.2f} A")
    ax.set_xlabel("Coil current [A]")
    ax.set_ylabel("Lifting force [N/m of track]")
    ax.set_title("Binary search for the holding current")
    ax.grid(True, alpha=0.3)
    ax.legend()
    fig.savefig(results / "current_search_curve.png", dpi=180)
    plt.close(fig)

    print(f"Reports written to {results.resolve()}/current_search.*")
    return report


if __name__ == "__main__":
    find_holding_current()