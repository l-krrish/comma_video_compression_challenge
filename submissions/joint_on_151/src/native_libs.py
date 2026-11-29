"""Build and export the native RC64 + F26 corrector libraries required by #151."""
from __future__ import annotations

import os
import shutil
import subprocess
from pathlib import Path

from .paths import BUILD, PR151, HERE


def _cc() -> str:
    return os.environ.get("CC") or shutil.which("cc") or shutil.which("gcc") or "cc"


def ensure_libs(build_dir: Path | None = None) -> dict[str, Path]:
    """Compile (once) and export CPR1_RC64_LIBRARY / F26_CORRECTOR_NATIVE_LIBRARY."""
    build_dir = Path(build_dir or BUILD)
    build_dir.mkdir(parents=True, exist_ok=True)
    cc = _cc()
    pr141 = PR151 / "external" / "pr141"

    rc64 = build_dir / "rc64_backend.so"
    if not rc64.exists():
        subprocess.run(
            [cc, "-O3", "-std=c11", "-shared", "-fPIC",
             str(pr141 / "runtime/entropy/rc64_backend.c"), "-o", str(rc64)],
            check=True,
        )

    corr = build_dir / "f26_corrector_native.so"
    if not corr.exists():
        subprocess.run(
            [cc, "-O3", "-std=c11", "-shared", "-fPIC", "-ffp-contract=off", "-fno-fast-math",
             str(pr141 / "runtime/f26_corrector_native.c"), "-lm", "-o", str(corr)],
            check=True,
        )

    enc = build_dir / "rc64_encoder.so"
    if not enc.exists():
        from .entropy.rc64 import compile_backend
        compile_backend(enc, compiler=cc)

    os.environ["CPR1_RC64_LIBRARY"] = str(rc64)
    os.environ["F26_CORRECTOR_NATIVE_LIBRARY"] = str(corr)
    os.environ["RC64_ENCODER_LIBRARY"] = str(enc)
    return {"rc64": rc64, "corrector": corr, "encoder": enc}


if __name__ == "__main__":
    print(ensure_libs())
