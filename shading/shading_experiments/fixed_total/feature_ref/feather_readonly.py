"""Loads the shared Feather reader in electricity/scripts/feather_readonly.py."""
import importlib.util
from pathlib import Path

_SOURCE = Path(__file__).resolve().parents[4] / "electricity" / "scripts" / "feather_readonly.py"
_spec = importlib.util.spec_from_file_location("_shared_feather_readonly", _SOURCE)
_shared = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_shared)

read_feather = _shared.read_feather
