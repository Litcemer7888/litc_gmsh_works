"""SI-unit parameters for the real-scale 2D EMS maglev longitudinal slice."""
from dataclasses import dataclass

G_ACC = 9.80665


@dataclass(frozen=True)
class Parameters:
    # ---------------- Stator geometry (metres) ----------------
    # One real pack = 4 x 258 mm pole pitches; tooth/slot pitch = 86 mm.
    rail_width: float = 1.032
    rail_height: float = 0.090           # = stator_slot_height + back height
    stator_slot_height: float = 0.043    # tooth height = slot depth
    stator_tooth_width: float = 0.043
    stator_slot_width: float = 0.043

    # ---------------- Air gap ----------------
    air_gap: float = 0.010

    # ---------------- Mover geometry (metres) ----------------
    pole_width: float = 0.170
    pole_spacing: float = 0.2665
    core_yoke_height: float = 0.045
    core_leg_length: float = 0.080
    coil_width: float = 0.0965
    coil_height: float = 0.065
    coil_y_offset: float = 0.008

    # ---------------- Excitation ----------------
    turns: int = 270
    current: float = 25.0

    # ---------------- Linear materials (if nonlinear=False) ----------------
    mu_r_core: float = 1000.0
    mu_r_rail: float = 1000.0

    # ---------------- Nonlinear B-H ----------------
    nonlinear: bool = True
    mu_r_initial: float = 5000.0
    b_sat: float = 1.8
    h_sat: float = 10000.0
    bh_exponent: int = 13

    # ---------------- Newton ----------------
    newton_seed_mu_r: float = 1000.0
    newton_max_iter: int = 40
    newton_rtol: float = 1e-9
    newton_atol: float = 1e-14
    newton_max_backtracks: int = 8

    # ---------------- Forces ----------------
    stack_depth: float = 0.185
    model_length_along_track: float = 0.533
    gap_slab_top_frac: float = 0.2
    gap_slab_bot_frac: float = 0.8
    run_virtual_work_check: bool = True
    virtual_work_delta: float = 0.0005

    # ---------------- Levitation current search ----------------
    target_lift_kg_per_m: float = 1290.0 /2# mass this magnet line must support per metre of track
    search_current_low: float = 1.0        # A, initial lower bracket
    search_current_high: float = 60.0      # A, initial upper bracket
    search_tol_force_frac: float = 0.005   # stop when |F-target|/target < this
    search_max_iter: int = 25              # max bisection steps

    # ---------------- Gap sweep: holding current I(g) ----------------
    gap_sweep_k_min: float = 0.5         # gap multiplier, lower bound
    gap_sweep_k_max: float = 1.5         # gap multiplier, upper bound
    gap_sweep_k_step: float = 0.05       # gap multiplier step
    gap_sweep_tol_force_frac: float = 0.02   # relative force tolerance (coarser for speed)
    gap_sweep_max_iter: int = 15         # max bisection steps per gap
    gap_sweep_mesh_scale: float = 2.0    # coarser mesh for the sweep; <=0 or None -> use mesh_scale

    # ---------------- Mesh (metres) ----------------
    mesh_scale: float = 0.7
    mesh_size_min: float = 0.0015
    mesh_size_max: float = 0.100
    mesh_refine_dist_min: float = 0.003
    mesh_refine_dist_max: float = 0.050
    mesh_boundary_sampling: int = 300

    # ---------------- Air box (metres) ----------------
    air_box_x: float = 1.50
    air_box_y_min: float = -0.70
    air_box_y_max: float = 0.50

    # ---------------- Air-box study ----------------
    airbox_factors: tuple[float, ...] = (1.0, 1.5, 2.0, 3.0)
    airbox_tol: float = 0.01
    airbox_keep_meshes: bool = False

    # ---------------- Derived ----------------
    @property
    def coil_window_area(self) -> float:
        return self.coil_width * self.coil_height

    @property
    def coil_current_density(self) -> float:
        return self.turns * self.current / self.coil_window_area

    @property
    def mesh_size_min_eff(self) -> float:
        return self.mesh_size_min * self.mesh_scale

    @property
    def mesh_size_max_eff(self) -> float:
        return self.mesh_size_max * self.mesh_scale

    @property
    def bh_power(self) -> int:
        if self.bh_exponent % 2 != 1 or self.bh_exponent < 3:
            raise ValueError("bh_exponent must be an odd integer >= 3.")
        return (self.bh_exponent - 1) // 2

    @property
    def core_top_y(self) -> float:
        return -self.air_gap

    @property
    def coil_top_y(self) -> float:
        yoke_y = -self.air_gap - self.core_leg_length - self.core_yoke_height
        leg_y = yoke_y + self.core_yoke_height
        return leg_y + self.coil_y_offset + self.coil_height

    @property
    def stator_pitch(self) -> float:
        return self.stator_tooth_width + self.stator_slot_width

    @property
    def stator_back_height(self) -> float:
        h = self.rail_height - self.stator_slot_height
        if h <= 0:
            raise ValueError("rail_height must exceed stator_slot_height.")
        return h

    def stator_tooth_centers(self) -> list[float]:
        """Symmetric tooth centre positions filling the rail width."""
        half_w = self.rail_width / 2
        centers = [0.0]
        k = 1
        while k * self.stator_pitch + self.stator_tooth_width / 2 <= half_w:
            centers.append(k * self.stator_pitch)
            centers.append(-k * self.stator_pitch)
            k += 1
        return sorted(centers)


P = Parameters()