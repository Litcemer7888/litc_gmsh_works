"""Save a magnetic-field plot; the view window follows the device geometry."""
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.tri as mtri
from matplotlib.patches import Polygon, Rectangle
from parameters import P, Parameters


def device_bounds(p: Parameters) -> tuple[float, float, float, float]:
    """Bounding box (x_min, x_max, y_min, y_max) of rail + core + coils."""
    half = p.pole_spacing / 2
    left_x = -half - p.pole_width / 2
    right_x = half - p.pole_width / 2
    yoke_y = -p.air_gap - p.core_leg_length - p.core_yoke_height
    x_min = min(left_x - p.coil_width, -p.rail_width / 2)
    x_max = max(right_x + p.pole_width, p.rail_width / 2)
    return x_min, x_max, yoke_y, p.rail_height


def make_plot(result: dict, output_file: str | Path, p: Parameters = P) -> None:
    output_file = Path(output_file)
    output_file.parent.mkdir(parents=True, exist_ok=True)

    xy = result["xy"]
    triangulation = mtri.Triangulation(xy[:, 0], xy[:, 1], result["triangles"])
    bmag_node = np.hypot(result["bx_node"], result["by_node"])

    x0, x1, y0, y1 = device_bounds(p)
    mx, my = 0.10 * (x1 - x0), 0.30 * (y1 - y0)
    xmin, xmax = x0 - mx, x1 + mx
    ymin, ymax = y0 - my, y1 + my
    span_x, span_y = xmax - xmin, ymax - ymin

    fig_w = 12.0
    fig_h = float(np.clip(fig_w * span_y / span_x + 1.4, 3.5, 9.0))
    fig, ax = plt.subplots(figsize=(fig_w, fig_h), constrained_layout=True)

    inside = ((xy[:, 0] >= xmin) & (xy[:, 0] <= xmax)
              & (xy[:, 1] >= ymin) & (xy[:, 1] <= ymax))
    ref = bmag_node[inside] if inside.any() else bmag_node
    top = max(float(np.nanpercentile(ref, 99.5)), 1e-6)
    levels = np.linspace(0.0, top, 28)
    field = ax.tricontourf(triangulation, bmag_node, levels=levels,
                           cmap="viridis", extend="max")
    fig.colorbar(field, ax=ax).set_label("Magnetic flux density |B| [T]")

    nx = 400
    ny = max(120, int(nx * span_y / span_x))
    gx = np.linspace(xmin, xmax, nx)
    gy = np.linspace(ymin, ymax, ny)
    GX, GY = np.meshgrid(gx, gy)
    bx_grid = np.nan_to_num(np.asarray(
        mtri.LinearTriInterpolator(triangulation, result["bx_node"])(GX, GY).filled(np.nan)))
    by_grid = np.nan_to_num(np.asarray(
        mtri.LinearTriInterpolator(triangulation, result["by_node"])(GX, GY).filled(np.nan)))
    ax.streamplot(gx, gy, bx_grid, by_grid, color="white", density=1.6,
                  linewidth=0.6, arrowsize=0.8)

    # ---- Stator: back yoke + teeth ----
    tooth_h = p.stator_slot_height
    back_h = p.stator_back_height
    rail_style = dict(facecolor="lightgray", edgecolor="black", linewidth=1.0, alpha=0.95)
    ax.add_patch(Rectangle((-p.rail_width / 2, tooth_h), p.rail_width, back_h, **rail_style))
    for xc in p.stator_tooth_centers():
        ax.add_patch(Rectangle((xc - p.stator_tooth_width / 2, 0.0),
                               p.stator_tooth_width, tooth_h, **rail_style))

    # ---- Mover core ----
    half = p.pole_spacing / 2
    left_x = -half - p.pole_width / 2
    right_x = half - p.pole_width / 2
    yoke_y = -p.air_gap - p.core_leg_length - p.core_yoke_height
    leg_y = yoke_y + p.core_yoke_height
    core_outline = [
        (left_x, yoke_y), (right_x + p.pole_width, yoke_y),
        (right_x + p.pole_width, leg_y + p.core_leg_length),
        (right_x, leg_y + p.core_leg_length), (right_x, leg_y),
        (left_x + p.pole_width, leg_y),
        (left_x + p.pole_width, leg_y + p.core_leg_length),
        (left_x, leg_y + p.core_leg_length),
    ]
    ax.add_patch(Polygon(core_outline, closed=True, facecolor="dimgray",
                         edgecolor="black", linewidth=1.2, alpha=0.98))

    # ---- Coils ----
    coil_y = leg_y + p.coil_y_offset
    for cx, colour in ((left_x - p.coil_width, "darkorange"),
                       (left_x + p.pole_width, "deepskyblue")):
        ax.add_patch(Rectangle((cx, coil_y), p.coil_width, p.coil_height,
                               facecolor=colour, edgecolor="black",
                               linewidth=0.8, alpha=0.95))

    # ---- Stress slab outline ----
    slab_lo = -p.gap_slab_bot_frac * p.air_gap
    slab_hi = -p.gap_slab_top_frac * p.air_gap
    ax.add_patch(Rectangle((xmin, slab_lo), span_x, slab_hi - slab_lo,
                           fill=False, edgecolor="red", linewidth=1.0,
                           linestyle="--", alpha=0.8))

    ax.set_xlim(xmin, xmax)
    ax.set_ylim(ymin, ymax)
    ax.set_aspect("equal", adjustable="box")
    ax.set_xlabel("x [m]")
    ax.set_ylabel("y [m]")
    mode = "nonlinear B-H" if getattr(p, "nonlinear", False) else "linear"
    ax.set_title(f"EMS slice, toothed stator ({mode}); red dashed = stress slab")
    ax.grid(True, alpha=0.18)

    fig.savefig(output_file, dpi=180)
    plt.close(fig)
    print(f"Field plot written: {output_file}")