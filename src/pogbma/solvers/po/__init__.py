"""物理光学（PO / FPO）、近场 FPO、PTD 边缘绕射与孔径场法求解器。"""

from pogbma.solvers.po.po_solver import compute_po_far_field
from pogbma.solvers.po.fpo_solver import (
    _chebyshev_barycentric_matrix,
    build_fpo_subdomains,
    compute_fpo_far_field,
    project_po_current_dxdy,
    compute_fpo_far_field_2d,
    compute_po_far_field_2d_nufft,
)
from pogbma.solvers.po.fpo_nearfield import (
    _periodic_trig_interp_matrix,
    compute_spillover,
    compute_po_near_field,
    compute_fpo_near_field_cut,
    prepare_fpo_near_field_polar,
    eval_fpo_near_field_polar,
    compute_fpo_near_field_polar,
    compute_fpo_near_field_2d,
)
from pogbma.solvers.po.auto_converge import (
    build_farfield_probe_dirs,
    build_nearfield_probe_points,
    eval_po_far_field_probes,
    auto_converge_po_grid,
    auto_converge_subreflector_po,
    auto_converge_main_reflector_po,
    auto_converge_single_reflector_po,
)
from pogbma.solvers.po.ptd_solver import (
    prepare_ptd_edge_data,
    compute_ptd_far_field,
    verify_ptd_physics,
)
from pogbma.solvers.po.aperture_solver import (
    build_aperture_field,
    compute_aperture_far_field,
)

__all__ = [
    "_chebyshev_barycentric_matrix",
    "_periodic_trig_interp_matrix",
    "compute_po_far_field",
    "build_fpo_subdomains",
    "compute_fpo_far_field",
    "project_po_current_dxdy",
    "compute_fpo_far_field_2d",
    "compute_po_far_field_2d_nufft",
    "compute_spillover",
    "compute_po_near_field",
    "compute_fpo_near_field_cut",
    "prepare_fpo_near_field_polar",
    "eval_fpo_near_field_polar",
    "compute_fpo_near_field_polar",
    "compute_fpo_near_field_2d",
    "build_farfield_probe_dirs",
    "build_nearfield_probe_points",
    "eval_po_far_field_probes",
    "auto_converge_po_grid",
    "auto_converge_subreflector_po",
    "auto_converge_main_reflector_po",
    "auto_converge_single_reflector_po",
    "prepare_ptd_edge_data",
    "compute_ptd_far_field",
    "verify_ptd_physics",
    "build_aperture_field",
    "compute_aperture_far_field",
]
