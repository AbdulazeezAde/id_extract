from __future__ import annotations

import os


def configure_threads(intra_op: int) -> None:
    os.environ.setdefault("OMP_NUM_THREADS", str(intra_op))
