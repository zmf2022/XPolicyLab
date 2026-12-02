#!/usr/bin/env python3
"""Start RoboDojo's XPolicy bridge with a repository-owned import contract.

The bridge is a thin local WebSocket server the simulator talks to; it hosts
:class:`cogwam.eval.robodojo_policy.Model`, which in turn talks to the remote
CogWAM policy server. Running it through this launcher (instead of RoboDojo's
own ``setup_policy_server.py``) makes the overlay import deterministic.
"""

from __future__ import annotations

import importlib
import importlib.util
import os
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
OVERLAY_ROOT = Path(__file__).resolve().parent / "xpolicy_overlay"
POLICY_NAME = "cogwam"


def _robodojo_root() -> Path:
    raw = os.environ.get("ROBODOJO_ROOT", "").strip()
    if not raw:
        raise ValueError("ROBODOJO_ROOT is not set; see README.md for the pinned benchmark checkout")
    return Path(raw).resolve()


def _prepend_import_paths(robodojo_root: Path, xpolicy_root: Path) -> None:
    ordered = (OVERLAY_ROOT, REPO_ROOT, robodojo_root, xpolicy_root.parent, xpolicy_root)
    resolved = {str(path) for path in ordered}
    sys.path[:] = [entry for entry in sys.path if str(Path(entry or ".").resolve()) not in resolved]
    sys.path[:0] = [str(path) for path in ordered]


def _verify_overlay() -> None:
    module = importlib.import_module(f"XPolicyLab.policy.{POLICY_NAME}.model")
    actual = Path(module.__file__).resolve()
    expected = (OVERLAY_ROOT / f"XPolicyLab/policy/{POLICY_NAME}/model.py").resolve()
    if actual != expected:
        raise RuntimeError(f"RoboDojo loaded the wrong CogWAM adapter: expected {expected}, got {actual}")
    print(f"[RoboDojo] verified CogWAM adapter={actual}", flush=True)


def _load_xpolicy_setup_module(xpolicy_root: Path):
    setup_path = xpolicy_root / "setup_policy_server.py"
    spec = importlib.util.spec_from_file_location("_robodojo_xpolicy_setup", setup_path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"cannot load XPolicy setup module: {setup_path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def main() -> None:
    robodojo_root = _robodojo_root()
    xpolicy_root = Path(os.environ.get("ROBODOJO_XPOLICYLAB_ROOT", robodojo_root / "XPolicyLab")).resolve()
    _prepend_import_paths(robodojo_root, xpolicy_root)
    _verify_overlay()
    setup = _load_xpolicy_setup_module(xpolicy_root)
    setup.main(setup.parse_args_and_config())


if __name__ == "__main__":
    main()
