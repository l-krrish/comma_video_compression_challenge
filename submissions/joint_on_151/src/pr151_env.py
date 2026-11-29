"""Put vendor/pr151 on sys.path and install decoder shims."""
from __future__ import annotations

import sys

from .paths import PR151


def setup_pr151() -> None:
    root = str(PR151)
    if root not in sys.path:
        sys.path.insert(0, root)
    pr141 = str(PR151 / "external" / "pr141")
    if pr141 not in sys.path:
        sys.path.insert(0, pr141)


def install_shims() -> None:
    setup_pr151()
    from canonical.inflate_canonical import install_rp1_shim
    install_rp1_shim()
