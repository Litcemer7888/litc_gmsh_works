"""Create and mesh the 2D EMS geometry with the Gmsh Python API.

Stator is built as a toothed structure (yoke + teeth) with realistic slots.
Physical-group IDs are kept stable so the solver can identify materials.
"""
from pathlib import Path
import gmsh
from parameters import P, Parameters

AIR = 1
RAIL = 2
CORE = 3
COIL_POS = 4
COIL_NEG = 5
GAP = 6


def build_mesh(mesh_file: str | Path, p: Parameters = P) -> None:
    """Generate a conformal triangular mesh of the EMS longitudinal slice."""
    mesh_file = Path(mesh_file)
    mesh_file.parent.mkdir(parents=True, exist_ok=True)

    # Stress slab must lie strictly between mover top and the rail bottom (y=0).
    slab_hi = -p.gap_slab_top_frac * p.air_gap
    slab_lo = -p.gap_slab_bot_frac * p.air_gap
    mover_top = max(p.core_top_y, p.coil_top_y)
    if not (slab_lo > mover_top and slab_hi < 0.0):
        raise RuntimeError("Gap stress slab overlaps the mover or the rail.")

    gmsh.initialize()
    try:
        gmsh.option.setNumber("General.Terminal", 1)
        gmsh.option.setNumber("General.AbortOnError", 2)
        gmsh.option.setNumber("Mesh.MshFileVersion", 4.1)
        gmsh.option.setNumber("Mesh.ElementOrder", 1)
        gmsh.option.setNumber("Mesh.CharacteristicLengthMin", p.mesh_size_min_eff)
        gmsh.option.setNumber("Mesh.CharacteristicLengthMax", p.mesh_size_max_eff)

        gmsh.model.add("ems_u_core_2d")
        occ = gmsh.model.occ
        half_w = p.rail_width / 2

        # ---- Air box ----
        air = occ.addRectangle(
            -p.air_box_x, p.air_box_y_min, 0,
            2 * p.air_box_x, p.air_box_y_max - p.air_box_y_min,
        )

        # ---- Stator: back yoke + teeth (slots stay as air) ----
        tooth_h = p.stator_slot_height
        back_h = p.stator_back_height
        rail_yoke = occ.addRectangle(-half_w, tooth_h, 0, p.rail_width, back_h)
        rail_parts = [(2, rail_yoke)]
        for xc in p.stator_tooth_centers():
            t = occ.addRectangle(
                xc - p.stator_tooth_width / 2, 0.0, 0,
                p.stator_tooth_width, tooth_h,
            )
            rail_parts.append((2, t))
        n_rail = len(rail_parts)

        # ---- Mover: U-shaped core ----
        half_spacing = p.pole_spacing / 2
        left_x = -half_spacing - p.pole_width / 2
        right_x = half_spacing - p.pole_width / 2
        yoke_y = -p.air_gap - p.core_leg_length - p.core_yoke_height
        leg_y = yoke_y + p.core_yoke_height
        core_yoke = occ.addRectangle(
            left_x, yoke_y, 0, p.pole_spacing + p.pole_width, p.core_yoke_height,
        )
        core_left = occ.addRectangle(left_x, leg_y, 0, p.pole_width, p.core_leg_length)
        core_right = occ.addRectangle(right_x, leg_y, 0, p.pole_width, p.core_leg_length)
        core_fused, _ = occ.fuse(
            [(2, core_yoke)], [(2, core_left), (2, core_right)],
            removeObject=True, removeTool=True,
        )
        core_surfaces = [(dim, tag) for dim, tag in core_fused if dim == 2]
        if not core_surfaces:
            raise RuntimeError("Gmsh did not create the U-core surface.")
        n_core = len(core_surfaces)

        # ---- Coils ----
        coil_y = leg_y + p.coil_y_offset
        coil_pos = occ.addRectangle(
            left_x - p.coil_width, coil_y, 0, p.coil_width, p.coil_height,
        )
        coil_neg = occ.addRectangle(
            left_x + p.pole_width, coil_y, 0, p.coil_width, p.coil_height,
        )

        # ---- Stress slab inside the gap ----
        gap_slab = occ.addRectangle(
            -p.air_box_x, slab_lo, 0, 2 * p.air_box_x, slab_hi - slab_lo,
        )

        # ---- Fragment everything to get a conformal mesh ----
        tools = rail_parts + list(core_surfaces) + [(2, coil_pos), (2, coil_neg), (2, gap_slab)]
        out_dimtags, out_map = occ.fragment(
            [(2, air)], tools, removeObject=True, removeTool=True,
        )
        occ.synchronize()

        def mapped(i: int) -> set[int]:
            return {tag for dim, tag in out_map[i] if dim == 2}

        rail_surfaces_set: set[int] = set()
        for i in range(1, 1 + n_rail):
            rail_surfaces_set |= mapped(i)
        core_surfaces_set: set[int] = set()
        for i in range(1 + n_rail, 1 + n_rail + n_core):
            core_surfaces_set |= mapped(i)
        base = 1 + n_rail + n_core
        coil_pos_surfaces = mapped(base)
        coil_neg_surfaces = mapped(base + 1)
        gap_surfaces = mapped(base + 2)

        all_surfaces = {tag for dim, tag in out_dimtags if dim == 2}
        occupied = (rail_surfaces_set | core_surfaces_set | coil_pos_surfaces
                    | coil_neg_surfaces | gap_surfaces)
        air_surfaces = all_surfaces - occupied

        groups = [
            (AIR, "Air", air_surfaces),
            (RAIL, "SteelRail", rail_surfaces_set),
            (CORE, "IronCore", core_surfaces_set),
            (COIL_POS, "CoilPositive", coil_pos_surfaces),
            (COIL_NEG, "CoilNegative", coil_neg_surfaces),
            (GAP, "GapStressSlab", gap_surfaces),
        ]
        for physical_id, name, surfaces in groups:
            if not surfaces:
                raise RuntimeError(f"No surfaces found for physical group {name}.")
            gmsh.model.addPhysicalGroup(2, sorted(surfaces), physical_id)
            gmsh.model.setPhysicalName(2, physical_id, name)

        # ---- Interface-adapted size field ----
        refine_surfaces = sorted(occupied)
        boundary_entities = gmsh.model.getBoundary(
            [(2, t) for t in refine_surfaces], combined=False, oriented=False,
        )
        curves = sorted({abs(tag) for dim, tag in boundary_entities if dim == 1})
        dist = gmsh.model.mesh.field.add("Distance")
        gmsh.model.mesh.field.setNumbers(dist, "CurvesList", curves)
        gmsh.model.mesh.field.setNumber(dist, "Sampling", p.mesh_boundary_sampling)
        thr = gmsh.model.mesh.field.add("Threshold")
        gmsh.model.mesh.field.setNumber(thr, "InField", dist)
        gmsh.model.mesh.field.setNumber(thr, "SizeMin", p.mesh_size_min_eff)
        gmsh.model.mesh.field.setNumber(thr, "SizeMax", p.mesh_size_max_eff)
        gmsh.model.mesh.field.setNumber(thr, "DistMin", p.mesh_refine_dist_min * p.mesh_scale)
        gmsh.model.mesh.field.setNumber(thr, "DistMax", p.mesh_refine_dist_max * p.mesh_scale)
        gmsh.model.mesh.field.setAsBackgroundMesh(thr)
        gmsh.option.setNumber("Mesh.MeshSizeFromPoints", 0)
        gmsh.option.setNumber("Mesh.MeshSizeFromCurvature", 0)
        gmsh.option.setNumber("Mesh.MeshSizeExtendFromBoundary", 0)

        gmsh.model.mesh.generate(2)
        gmsh.write(str(mesh_file))

        types, element_tags, _ = gmsh.model.mesh.getElements(2)
        n_tri = sum(len(t) for typ, t in zip(types, element_tags) if typ == 2)
        n_nodes = len(gmsh.model.mesh.getNodes()[0])
        print(f"Mesh written: {mesh_file}")
        print(f"Stator: {len(p.stator_tooth_centers())} teeth, "
              f"pitch {p.stator_pitch*1e3:.0f} mm, slot depth {tooth_h*1e3:.0f} mm")
        print(f"Nodes: {n_nodes}, triangles: {n_tri}")
    finally:
        gmsh.finalize()