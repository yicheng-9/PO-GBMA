"""核心基础层：TICRA 规范与 .cut I/O、3D 坐标系、馈源模型与通用反射面几何。"""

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
    ShapedParabolicReflector,
    HyperboloidReflector,
    EllipsoidReflector,
    FlatReflector,
    LocalSurfaceModel,
    LocalHyperboloidModel,
)

__all__ = [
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
    "ShapedParabolicReflector",
    "HyperboloidReflector",
    "EllipsoidReflector",
    "FlatReflector",
    "LocalSurfaceModel",
    "LocalHyperboloidModel",
]
