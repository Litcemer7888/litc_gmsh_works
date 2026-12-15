"""FEniCSx solver for 2D magnetostatics with B-H saturation and force output.

Unknown: A_z [Wb/m].  B_x = dA_z/dy,  B_y = -dA_z/dx,  s = |B|^2.

Nonlinear residual:
    F(A; v) = int nu(s) grad(A).grad(v) dx - int J_z v dx = 0
    nu(s)   = nu_init + c*s**bh_power   (iron regions)

Force: Maxwell stress tensor integrated over the tagged air slab GAP inside
the working gap, then divided by the slab thickness. This equals the average
of the line integrals across the gap and is insensitive to mesh noise:
    F_y/depth = 1/(2*mu0*t) * int_GAP (B_y^2 - B_x^2) dA
    F_x/depth = 1/(mu0*t)   * int_GAP  B_x*B_y        dA

Target API: dolfinx 0.11 / basix 0.11 / ufl 2026.1.
"""
from pathlib import Path

import numpy as np
from mpi4py import MPI
from petsc4py import PETSc
import ufl
from ufl import TrialFunction, TestFunction, inner, grad, dx
from basix.ufl import element as basix_element

from dolfinx import fem
from dolfinx import plot as dplot
from dolfinx.io import gmsh as gmshio
from dolfinx.fem import locate_dofs_geometrical, dirichletbc
from dolfinx.fem.petsc import LinearProblem

from parameters import P, Parameters
from geometry import AIR, RAIL, CORE, COIL_POS, COIL_NEG, GAP

MU0 = 4.0e-7 * np.pi

_PETSC_DIRECT = {
    "ksp_type": "preonly",
    "pc_type": "lu",
    "pc_factor_mat_solver_type": "mumps",
}


def bh_constants(p: Parameters) -> tuple[float, float, float]:
    """Return (nu_air, nu_init, c) of the saturation model."""
    nu_air = 1.0 / MU0
    nu_init = 1.0 / (MU0 * p.mu_r_initial)
    c = (p.h_sat - nu_init * p.b_sat) / p.b_sat ** p.bh_exponent
    if c <= 0.0:
        raise ValueError("h_sat too small for the chosen mu_r_initial / b_sat.")
    return nu_air, nu_init, c


def _residual_norm(vec, form, bc_dofs) -> float:
    """Assemble residual, zero constrained dofs, return the 2-norm."""
    vec.zeroEntries()
    fem.petsc.assemble_vector(vec, form)
    vec.ghostUpdate(addv=PETSc.InsertMode.ADD, mode=PETSc.ScatterMode.REVERSE)
    if len(bc_dofs) > 0:
        with vec.localForm() as loc:
            loc.array[bc_dofs] = 0.0
    vec.ghostUpdate(addv=PETSc.InsertMode.INSERT, mode=PETSc.ScatterMode.FORWARD)
    return float(vec.norm(PETSc.NormType.NORM_2))


def solve(mesh_file: str | Path, p: Parameters = P) -> dict:
    """Solve the (non)linear problem; return fields, energies and forces."""
    mesh_data = gmshio.read_from_msh(str(Path(mesh_file)), MPI.COMM_WORLD, rank=0, gdim=2)
    domain = mesh_data.mesh
    cell_tags = mesh_data.cell_tags
    if cell_tags is None:
        raise RuntimeError("Mesh contains no cell tags (physical groups).")
    comm = domain.comm

    lagrange = basix_element("Lagrange", domain.topology.cell_name(), degree=1)
    V = fem.functionspace(domain, lagrange)
    v = TestFunction(V)
    A_h = fem.Function(V)
    dA = TrialFunction(V)

    dx_sub = dx(domain=domain, subdomain_data=cell_tags)
    nu_air, nu_init, c_bh = bh_constants(p)
    power = p.bh_power
    Jz = p.coil_current_density

    # Air-like regions: background air, both coil windows and the stress slab.
    air_like = (AIR, COIL_POS, COIL_NEG, GAP)

    def air_terms(u):
        return sum(nu_air * inner(grad(u), grad(v)) * dx_sub(t) for t in air_like)

    # ---- Boundary condition A_z = 0 on the outer box ----
    def outer_boundary(x):
        eps = 1e-8
        return (
            np.isclose(x[0], -p.air_box_x, atol=eps)
            | np.isclose(x[0], p.air_box_x, atol=eps)
            | np.isclose(x[1], p.air_box_y_min, atol=eps)
            | np.isclose(x[1], p.air_box_y_max, atol=eps)
        )

    bc_dofs = locate_dofs_geometrical(V, outer_boundary)
    if len(bc_dofs) == 0:
        raise RuntimeError("Could not identify outer-boundary dofs.")
    bc = dirichletbc(np.float64(0.0), bc_dofs, V)

    # ---- Linear solve: seed for Newton, or the final solution in linear mode ----
    if p.nonlinear:
        nu_core_lin = nu_rail_lin = 1.0 / (MU0 * p.newton_seed_mu_r)
    else:
        nu_core_lin = 1.0 / (MU0 * p.mu_r_core)
        nu_rail_lin = 1.0 / (MU0 * p.mu_r_rail)

    az = TrialFunction(V)
    a_lin = (
        air_terms(az)
        + nu_core_lin * inner(grad(az), grad(v)) * dx_sub(CORE)
        + nu_rail_lin * inner(grad(az), grad(v)) * dx_sub(RAIL)
    )
    L_lin = Jz * v * dx_sub(COIL_POS) - Jz * v * dx_sub(COIL_NEG)
    lin = LinearProblem(
        a_lin, L_lin, bcs=[bc],
        petsc_options=_PETSC_DIRECT, petsc_options_prefix="linear_",
    ).solve()
    A_h.x.array[:] = lin.x.array
    A_h.x.scatter_forward()

    # ---- Newton iteration on the nonlinear residual ----
    B2 = A_h.dx(1) ** 2 + A_h.dx(0) ** 2
    history: list[dict] = []
    converged = True

    if p.nonlinear:
        nu_iron = nu_init + c_bh * B2 ** power
        F = (
            air_terms(A_h)
            + nu_iron * inner(grad(A_h), grad(v)) * dx_sub(CORE)
            + nu_iron * inner(grad(A_h), grad(v)) * dx_sub(RAIL)
            - Jz * v * dx_sub(COIL_POS)
            + Jz * v * dx_sub(COIL_NEG)
        )
        F_form = fem.form(F)
        J_form = fem.form(ufl.derivative(F, A_h, dA))

        res_vec = fem.petsc.create_vector(V)   # function space, not the form
        delta = res_vec.duplicate()

        ksp = PETSc.KSP().create(comm)
        ksp.setType("preonly")
        pc = ksp.getPC()
        pc.setType("lu")
        pc.setFactorSolverType("mumps")

        res = _residual_norm(res_vec, F_form, bc_dofs)
        res0 = max(res, 1e-300)
        tol = max(p.newton_atol, p.newton_rtol * res0)
        converged = res <= tol

        for it in range(1, p.newton_max_iter + 1):
            if converged:
                break
            J_mat = fem.petsc.assemble_matrix(J_form, bcs=[bc])
            J_mat.assemble()
            ksp.setOperators(J_mat)
            ksp.solve(res_vec, delta)
            delta.scale(-1.0)                  # J * dA = -F
            delta.ghostUpdate(addv=PETSc.InsertMode.INSERT,
                              mode=PETSc.ScatterMode.FORWARD)

            base = A_h.x.array.copy()
            step_arr = delta.array.copy()
            step = 1.0
            res_new = res
            for _ in range(p.newton_max_backtracks + 1):
                A_h.x.array[:] = base + step * step_arr
                A_h.x.scatter_forward()
                res_new = _residual_norm(res_vec, F_form, bc_dofs)
                if res_new < res or res_new <= tol:
                    break
                step *= 0.5

            history.append({"iter": it, "residual": res_new, "step": step})
            res = res_new
            converged = res <= tol
            J_mat.destroy()

        ksp.destroy()
        res_vec.destroy()
        delta.destroy()
        nu_core_used = nu_rail_used = nu_iron
    else:
        nu_core_used, nu_rail_used = nu_core_lin, nu_rail_lin

    # ---- Fields: element-wise (DG0) and smooth nodal (CG1) ----
    DG0 = fem.functionspace(domain, ("DG", 0))
    Bx_dg0, By_dg0 = fem.Function(DG0), fem.Function(DG0)
    Bx_dg0.interpolate(fem.Expression(A_h.dx(1), DG0.element.interpolation_points))
    By_dg0.interpolate(fem.Expression(-A_h.dx(0), DG0.element.interpolation_points))

    CG1 = fem.functionspace(domain, ("CG", 1))
    u_cg, v_cg = TrialFunction(CG1), TestFunction(CG1)
    proj_a = inner(u_cg, v_cg) * dx
    Bx_cg1 = LinearProblem(proj_a, inner(Bx_dg0, v_cg) * dx,
                           petsc_options=_PETSC_DIRECT,
                           petsc_options_prefix="proj_bx_").solve()
    By_cg1 = LinearProblem(proj_a, inner(By_dg0, v_cg) * dx,
                           petsc_options=_PETSC_DIRECT,
                           petsc_options_prefix="proj_by_").solve()

    topology, cell_types, geometry = dplot.vtk_mesh(domain, domain.topology.dim)
    n_cells = len(cell_types)
    triangles = topology.reshape(n_cells, 4)[:, 1:]
    xy = geometry[:, :2]

    bx_elem = np.asarray(Bx_dg0.x.array)
    by_elem = np.asarray(By_dg0.x.array)
    bmag_elem = np.hypot(bx_elem, by_elem)

    materials = np.full(n_cells, AIR, dtype=np.int32)
    for tag in (AIR, RAIL, CORE, COIL_POS, COIL_NEG, GAP):
        sel = cell_tags.values == tag
        materials[cell_tags.indices[sel]] = tag

    iron = (materials == CORE) | (materials == RAIL)
    if p.nonlinear:
        mu_r_elem = 1.0 / (MU0 * (nu_init + c_bh * (bmag_elem ** 2) ** power))
        mu_r_elem[~iron] = 1.0
    else:
        mu_r_elem = np.ones(n_cells)
        mu_r_elem[materials == CORE] = p.mu_r_core
        mu_r_elem[materials == RAIL] = p.mu_r_rail

    xy_tri = xy[triangles]
    x_t, y_t = xy_tri[:, :, 0], xy_tri[:, :, 1]
    area = 0.5 * np.abs(
        (x_t[:, 1] - x_t[:, 0]) * (y_t[:, 2] - y_t[:, 0])
        - (x_t[:, 2] - x_t[:, 0]) * (y_t[:, 1] - y_t[:, 0])
    )

    # ---- Energies (exact UFL quadrature) ----
    # w  = nu_init*s/2 + c*s^(p+1)/(2p+2)          (stored energy density)
    # w' = nu_init*s/2 + c*s^(p+1)*(2p+1)/(2p+2)   (co-energy density)
    def scalar(form):
        return float(comm.allreduce(fem.assemble_scalar(fem.form(form)), op=MPI.SUM))

    if p.nonlinear:
        e_iron = nu_init * B2 / 2 + c_bh * B2 ** (power + 1) / (2 * power + 2)
        c_iron = nu_init * B2 / 2 + c_bh * B2 ** (power + 1) * (2 * power + 1) / (2 * power + 2)
    else:
        e_iron = None
        c_iron = None

    energy = sum(0.5 * nu_air * B2 * dx_sub(t) for t in air_like)
    coenergy = sum(0.5 * nu_air * B2 * dx_sub(t) for t in air_like)
    if p.nonlinear:
        energy += e_iron * dx_sub(CORE) + e_iron * dx_sub(RAIL)
        coenergy += c_iron * dx_sub(CORE) + c_iron * dx_sub(RAIL)
    else:
        energy += 0.5 * nu_core_used * B2 * dx_sub(CORE) + 0.5 * nu_rail_used * B2 * dx_sub(RAIL)
        coenergy += 0.5 * nu_core_used * B2 * dx_sub(CORE) + 0.5 * nu_rail_used * B2 * dx_sub(RAIL)

    energy_val = scalar(energy)
    coenergy_val = scalar(coenergy)

    # ---- Maxwell stress over the tagged gap slab ----
    slab_t = (p.gap_slab_bot_frac - p.gap_slab_top_frac) * p.air_gap
    q = {"quadrature_degree": 4}
    Bx, By = A_h.dx(1), -A_h.dx(0)
    fy_depth = scalar((By ** 2 - Bx ** 2) / (2 * MU0) * dx_sub(GAP, metadata=q)) / slab_t
    fx_depth = scalar(Bx * By / MU0 * dx_sub(GAP, metadata=q)) / slab_t

    depth = p.stack_depth
    length = p.model_length_along_track
    fy_N = fy_depth * depth
    fx_N = fx_depth * depth
    fy_per_track = fy_N / length
    fx_per_track = fx_N / length

    print(f"Solved {n_cells:,} triangles, {len(xy):,} nodes "
          f"({'nonlinear B-H' if p.nonlinear else 'linear'}).")
    if p.nonlinear:
        print(f"Newton: {'converged' if converged else 'NOT converged'} "
              f"in {len(history)} iterations.")
    print(f"Peak |B| overall: {bmag_elem.max():.3f} T")
    if iron.any():
        print(f"Peak |B| in iron: {bmag_elem[iron].max():.3f} T, "
              f"min mu_r = {mu_r_elem[iron].min():.1f}")
        print(f"Saturated iron cells (mu_r<200): "
              f"{int(np.sum(mu_r_elem[iron] < 200))}/{int(iron.sum())}")
    print(f"Energy {energy_val:.6e} J/m, co-energy {coenergy_val:.6e} J/m")
    print(f"Force (Maxwell, gap slab): Fy = {fy_N:.3f} N, Fx = {fx_N:.3f} N "
          f"for the slice (depth {depth} m)")
    print(f"Per metre of track:        Fy = {fy_per_track:.1f} N/m "
          f"(lift {fy_per_track / 9.80665:.1f} kg/m)")

    return {
        "xy": xy,
        "triangles": triangles,
        "potential": np.asarray(A_h.x.array),
        "bx_node": np.asarray(Bx_cg1.x.array),
        "by_node": np.asarray(By_cg1.x.array),
        "bx_elem": bx_elem,
        "by_elem": by_elem,
        "bmag_elem": bmag_elem,
        "materials": materials,
        "element_area": area,
        "mu_r_elem": mu_r_elem,
        "energy": energy_val,
        "coenergy": coenergy_val,
        "fy_N_per_m_depth": fy_depth,
        "fx_N_per_m_depth": fx_depth,
        "fy_N": fy_N,
        "fx_N": fx_N,
        "fy_N_per_m_track": fy_per_track,
        "fx_N_per_m_track": fx_per_track,
        "newton_iterations": len(history),
        "newton_converged": bool(converged),
        "newton_history": history,
        "nonlinear": bool(p.nonlinear),
    }