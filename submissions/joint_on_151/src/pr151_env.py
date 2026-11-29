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


def materialize_hpac(hpac_blob: bytes, renderer) -> bytes:
    """Return the canonical IHS1 HPAC bytes that `renderer.load_hpac` expects.

    #151 stores HPAC in the #148 RP1 rowpack layout. Its decoder undoes that only through a
    POST_PURGE_HOOK inside `decode_tokens`, so code calling `materialize_ihs1` directly would
    hand rowpacked bytes to the loader ("self-compressed integer model has trailing data").
    """
    install_shims()
    from runtime import ihs2
    from hpac import rowpack

    if hpac_blob.startswith(ihs2.IHS1_MAGIC):
        layout = ihs2.layout_from_runtime(renderer)
        if rowpack.is_rowpack(hpac_blob, layout):
            hpac_blob = rowpack.inverse(hpac_blob, layout)
    return ihs2.materialize_ihs1(hpac_blob, renderer)
