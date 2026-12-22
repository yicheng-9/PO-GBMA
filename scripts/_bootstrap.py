"""脚本公共引导：无需预先 pip install -e . 即可直接导入 src/pogbma，并统一管理项目路径。"""
from __future__ import annotations
from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parent.parent
SRC_DIR = PROJECT_ROOT / "src"
DATA_DIR = PROJECT_ROOT / "data"
GRASP_REF_DIR = DATA_DIR / "grasp_ref"
OUTPUTS_DIR = PROJECT_ROOT / "outputs"
CUTS_SINGLE_DIR = OUTPUTS_DIR / "cuts" / "single"
CUTS_DUAL_DIR = OUTPUTS_DIR / "cuts" / "dual"
CUTS_OFFSET_DUAL_DIR = OUTPUTS_DIR / "cuts" / "offset_dual_50ghz"
FIGURES_DIR = OUTPUTS_DIR / "figures"

if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))
