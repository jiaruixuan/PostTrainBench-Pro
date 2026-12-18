"""Harbor integration for PostTrainBench-Pro.

Provides a ``BaseEnvironment`` adapter that manages the unprivileged login
container for Harbor while delegating GPU steps, data leakage screening,
quota accounting, and final evaluation to the trusted host control plane
(``bin/posttrainctl`` and ``lib/rpc_broker.py``).
"""

from __future__ import annotations

from .environment import ExecResult, PostTrainEnvironment
from .verifier import verify_run, write_harbor_rewards

__all__ = [
    "ExecResult",
    "PostTrainEnvironment",
    "verify_run",
    "write_harbor_rewards",
]
