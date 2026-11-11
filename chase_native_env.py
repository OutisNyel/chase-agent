"""Windows-native training environment backed by ChaseGameCore.

Selected by code/native_train.py through the aisrv ``direct`` framework. It
replaces the Linux-only official GameCore container.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[1]


def _gamecore_src() -> Path:
    configured = os.environ.get("CHASE_GAMECORE_SRC")
    candidates = [Path(configured)] if configured else []
    candidates.append(_REPO_ROOT.parent / "ChaseGameCore" / "src")
    for candidate in candidates:
        if (candidate / "chase_gamecore").is_dir():
            return candidate
    raise RuntimeError(
        "ChaseGameCore source not found. Set CHASE_GAMECORE_SRC to its 'src' directory "
        f"(tried: {', '.join(str(c) for c in candidates)})"
    )


src_dir = str(_gamecore_src())
if src_dir not in sys.path:
    sys.path.insert(0, src_dir)

from chase_gamecore import ChaseGameCore  # noqa: E402


class ChaseNativeEnv:
    """reset(usr_conf) / step(action) adapter with the shape aisrv direct_env expects."""

    def __init__(self):
        map_dir = os.environ.get("CHASE_MAP_DIR") or str(_REPO_ROOT / "assets" / "maps")
        self.env = ChaseGameCore(map_dir=map_dir)

    def reset(self, usr_conf):
        return self.env.reset(usr_conf)

    def step(self, action):
        return self.env.step(int(action))

    def close(self):
        self.env.close()
