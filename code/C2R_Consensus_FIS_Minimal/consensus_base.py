"""Locate the verified C2R implementation reused by this isolated project."""

from __future__ import annotations

import sys
from pathlib import Path


CODE_DIR = Path(__file__).resolve().parent
BASE_C2R_DIR = CODE_DIR.parent / "C2R_FIS"

if not BASE_C2R_DIR.is_dir():
    raise RuntimeError(f"找不到基础C2R项目：{BASE_C2R_DIR}")

base_path = str(BASE_C2R_DIR)
if base_path not in sys.path:
    sys.path.insert(0, base_path)

