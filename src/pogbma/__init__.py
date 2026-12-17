"""pogbma — 面向毫米波单/多反射面天线的快速高频电磁仿真包（PO / FPO / GBMA / SBR / PTD）。"""

__version__ = "0.2.0"

from pogbma.core.ticra_field import (
    C0,
    DB_FLOOR,
    safe_db,
    neumaier_sum,
    spherical_hats,
    project_polarization,
    save_cut_file,
    save_combined_cut_file,
    load_cut_file,
    compare_pattern_cuts,
)
from pogbma.core.coordinates import CoordinateFrame
from pogbma.core.feed_csp import ComplexGaussianFeed, build_feed_frame, verify_feed_physics
from pogbma.core.surface import (
    ReflectorSurface,
    LocalQuadraticSurface,
    ParabolicReflector,
    HyperboloidReflector,
    EllipsoidReflector,
    FlatReflector,
    LocalSurfaceModel,
    LocalHyperboloidModel,
)

__all__ = [
    "__version__",
    "C0",
    "DB_FLOOR",
    "safe_db",
    "neumaier_sum",
    "spherical_hats",
    "project_polarization",
    "save_cut_file",
    "save_combined_cut_file",
    "load_cut_file",
    "compare_pattern_cuts",
    "CoordinateFrame",
    "ComplexGaussianFeed",
    "build_feed_frame",
    "verify_feed_physics",
    "ReflectorSurface",
    "LocalQuadraticSurface",
    "ParabolicReflector",
    "HyperboloidReflector",
    "EllipsoidReflector",
    "FlatReflector",
    "LocalSurfaceModel",
    "LocalHyperboloidModel",
]
