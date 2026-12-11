"""Delete old agy conversations that were created by the bridge (via `agy conversations clean`)."""

from __future__ import annotations

import os
import subprocess
import time

from .config import Config
from .store import Store


def prune(cfg: Config, days: float) -> int:
    store = Store(os.path.join(cfg.data_dir, "bridge.sqlite"))
    cutoff = time.time() - days * 86400
    old = [sid for sid, used in store.all_sessions() if used < cutoff]
    if not old:
        print("nothing to prune")
        return 0
    agy = list(cfg.agy_cmd) or [cfg.agy_path]
    for i in range(0, len(old), 50):
        batch = old[i : i + 50]
        r = subprocess.run(agy + ["conversations", "clean", "--yes", *batch], capture_output=True, text=True)
        if r.returncode != 0:
            print(r.stderr or r.stdout)
            return 1
        store.forget_sessions(batch)
    print(f"pruned {len(old)} conversation(s)")
    return 0
