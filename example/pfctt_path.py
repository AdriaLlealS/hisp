"""Make PFC-Tritium-Transport importable (bins, materials, scenarios, plasma data).

Set PFC_TT_PATH to your clone of PFC-Tritium-Transport (see the HISP README).
"""
import os
import sys
from pathlib import Path

_path = os.environ.get("PFC_TT_PATH") or os.environ.get("HISP_PFC_TT_PATH")
if not _path:
    raise ImportError("Set PFC_TT_PATH to your clone of PFC-Tritium-Transport")
if str(Path(_path).resolve()) not in sys.path:
    sys.path.insert(0, str(Path(_path).resolve()))
