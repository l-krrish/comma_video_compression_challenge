#!/usr/bin/env python3
"""Extract editable #151 state (tokens, renderer, carrier, HPAC blobs) from an archive.

Usage:
  python -m submissions.joint_on_151.src.extract_state \
      [--archive artifacts/archive_pr151.zip] [--out checkpoints/state_pr151]
"""
from __future__ import annotations

import argparse
import hashlib
import json
import struct
import sys
import tempfile
import zipfile
from pathlib import Path

import numpy as np

from .native_libs import ensure_libs
from .paths import ARCHIVE_PR151, CHECKPOINTS, PR151
from .pr151_env import install_shims, setup_pr151


def _sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _read_payload(archive: Path) -> bytes:
    with zipfile.ZipFile(archive) as zf:
        names = zf.namelist()
        if names == ["p"]:
            return zf.read("p")
        raise ValueError(f"unexpected zip members: {names}")


def maybe_unpack_smp(payload: bytes) -> bytes:
    """If payload is SMP3/SMP4 (#152/#153), restore the #151-shaped BLK2 payload."""
    if payload[:4] in (b"SMP3", b"SMP4"):
        sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "vendor" / "pr153"))
        import packing
        return packing.decode(payload)
    return payload


def extract(archive: Path, out_dir: Path) -> dict:
    ensure_libs()
    install_shims()
    setup_pr151()

    import torch
    from container.payload_format import split_inner_payload, write_archive
    from container.archive_writer import EXTERNAL_ATTR_PR141
    from container.token_decode import decode_tokens
    from container.warp_signal import decode_warp_signal
    from decoder import extfmt
    from runtime import residual_archive as ra
    from runtime.carrier_repack import materialize_cpr1, split_frame0_selector_carrier
    from runtime.entropy.renderer_weight_codec import decode_wans1
    from runtime.f26_inflate import _load_renderer
    from runtime.frame0_selector import decode_selector

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    raw_zip = archive.read_bytes()
    payload = maybe_unpack_smp(_read_payload(archive))
    # Re-zip BLK2 core for the inherited residual reader.
    with tempfile.TemporaryDirectory() as tmp:
        full_zip = Path(tmp) / "full.zip"
        write_archive(full_zip, payload, EXTERNAL_ATTR_PR141)

        core, warp_blob = split_inner_payload(payload)
        core_only = Path(tmp) / "core.zip"
        write_archive(core_only, core, EXTERNAL_ATTR_PR141)
        parts = ra.read_residual_archive(core_only)

        device_name = "cuda"
        try:
            import torch as _torch
            if not _torch.cuda.is_available():
                device_name = "cpu"
        except Exception:
            device_name = "cpu"
        tokens, info = decode_tokens(full_zip, PR151 / "external" / "pr141", device_name)
        renderer = _load_renderer(PR151 / "external" / "pr141" / "cpr1")
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        carrier_blob, selector_blob = split_frame0_selector_carrier(parts.carrier_blob)
        canon = materialize_cpr1(carrier_blob, renderer)
        sp = struct.pack("<II", 40_252, len(canon)) + bytes(40_252) + canon
        _, basis, coefficients = renderer.unpack_semantic_pose(sp)

        semantic = renderer.SemanticTokenRenderer(96)
        tagged = renderer.unpack_variant_semantic_or_none(parts.semantic_blob, semantic.state_dict())
        if tagged is None:
            tagged = {
                rec.schema.name: torch.from_numpy(np.ascontiguousarray(rec.values, dtype=np.float32))
                for rec in decode_wans1(parts.semantic_blob)
            }
        semantic.load_state_dict(tagged, strict=True)

        warp_ids = decode_warp_signal(warp_blob, count=renderer.N)
        _, ext_payload = extfmt.split_trailer(warp_blob, renderer.N)
        exts = extfmt.parse_payload(ext_payload) if ext_payload else {}

        selector = None
        if selector_blob is not None:
            modes, indices = decode_selector(selector_blob)
            # Store modes as plain int tuples (kind, a, b, c): the vendored SelectorMode class can be
            # imported twice under the same name, which makes torch.save's pickler reject it.
            selector = {
                "modes": [(int(m.kind), int(m.a), int(m.b), int(m.c)) for m in modes],
                "indices": np.asarray(indices),
            }

        state = {
            "tokens": tokens.cpu().numpy().astype(np.uint8),
            "renderer": {k: v.detach().cpu() for k, v in semantic.state_dict().items()},
            "basis": basis.detach().cpu(),
            "coefficients": coefficients.detach().cpu(),
            "gray": 127.5,
            "amplitude": float(getattr(renderer, "CARRIER_AMPLITUDE", 64.0)),
            "hpac_blob": parts.hpac_blob,
            "semantic_blob": parts.semantic_blob,
            "carrier_blob": parts.carrier_blob,
            "table_values": parts.table.values.copy(),
            "token_stream": parts.token_stream,
            "residual_payload": parts.residual_payload,
            "compressed_models": getattr(parts, "compressed_models", b""),
            "warp_blob": warp_blob,
            "warp_ids": warp_ids,
            "ext_payload": ext_payload or b"",
            "selector": selector,
            "payload": payload,
            "archive_sha256": _sha(raw_zip),
            "token_sha256": info.get("decoded_token_sha256") or _sha(tokens.numpy().tobytes()),
        }

        # Persist parts needed to splice a new token stream into the archive.
        # Outer p = compressed_models + compact_residual + token_stream (+ warp trailer via payload_format).
        from runtime.residual_archive import FIXED_MAGIC
        # Recover compressed_models by: payload core = models + residual_without_magic + stream
        compact = parts.residual_payload[len(FIXED_MAGIC):]
        assert core.endswith(parts.token_stream), "token stream is not the tail of core"
        head = core[: len(core) - len(parts.token_stream)]
        assert head.endswith(compact), "compact residual framing mismatch"
        compressed_models = head[: len(head) - len(compact)]
        state["compressed_models"] = compressed_models
        state["compact_residual"] = compact
        state["fixed_magic"] = FIXED_MAGIC

    tokens_path = out_dir / "tokens.u8"
    state["tokens"].tofile(tokens_path)
    torch.save(
        {k: v for k, v in state.items() if k != "tokens"},
        out_dir / "state.pt",
    )
    (out_dir / "tokens.u8").write_bytes(state["tokens"].tobytes())

    # Also dump raw section blobs for lossless packing / debugging.
    blobs = out_dir / "blobs"
    blobs.mkdir(exist_ok=True)
    (blobs / "hpac.bin").write_bytes(state["hpac_blob"])
    (blobs / "semantic.bin").write_bytes(state["semantic_blob"])
    (blobs / "carrier.bin").write_bytes(state["carrier_blob"])
    (blobs / "token_stream.bin").write_bytes(state["token_stream"])
    (blobs / "warp.bin").write_bytes(state["warp_blob"])
    (blobs / "payload.bin").write_bytes(state["payload"])

    meta = {
        "archive": str(archive),
        "archive_sha256": state["archive_sha256"],
        "token_sha256": state["token_sha256"],
        "tokens_shape": list(state["tokens"].shape),
        "token_stream_bytes": len(state["token_stream"]),
        "hpac_sha256": _sha(state["hpac_blob"]),
        "semantic_sha256": _sha(state["semantic_blob"]),
        "carrier_sha256": _sha(state["carrier_blob"]),
        "warp_ids_unique": sorted(set(state["warp_ids"])),
        "gray": state["gray"],
        "amplitude": state["amplitude"],
        "decode_info": {k: info[k] for k in info if k != "warp_choice_counts"},
    }
    (out_dir / "meta.json").write_text(json.dumps(meta, indent=2) + "\n")
    print(json.dumps(meta, indent=2))
    return meta


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--archive", type=Path, default=ARCHIVE_PR151)
    ap.add_argument("--out", type=Path, default=CHECKPOINTS / "state_pr151")
    args = ap.parse_args(argv)
    try:
        import torch
        if not torch.cuda.is_available():
            print("warning: CUDA recommended for extract (token decode)", file=sys.stderr)
    except Exception:
        print("warning: torch/CUDA check failed", file=sys.stderr)
    extract(args.archive, args.out)


if __name__ == "__main__":
    main()
