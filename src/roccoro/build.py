"""Build helper for compiling the native ROCm/HIP `roccoro-engine` binary."""

from __future__ import annotations

import os
from pathlib import Path
import re
import shutil
import subprocess

from .engine import _package_csrc_dir, cache_dir


def detect_gpu_arch(rocm_path: str | Path = "/opt/rocm") -> str:
    """Auto-detect the active AMD GPU ISA (e.g. `gfx1151`, `gfx1100`) via `rocminfo`."""
    rocminfo = Path(rocm_path) / "bin" / "rocminfo"
    cmd = str(rocminfo) if rocminfo.is_file() else shutil.which("rocminfo")
    if cmd:
        try:
            out = subprocess.check_output([cmd], text=True, stderr=subprocess.DEVNULL, timeout=10)
            for match in re.findall(r"\bgfx[0-9a-f]+\b", out):
                if match != "gfx000":
                    return match
        except Exception:
            pass
    return "gfx1151"


def build_engine(
    arch: str | None = None,
    rocm_path: str | Path | None = None,
    install_dir: str | Path | None = None,
    targets: tuple[str, ...] = ("roccoro-engine",),
) -> Path:
    """Compile the HIP C++ sources into a writable cache build dir and install `roccoro-engine`."""
    rocm = Path(rocm_path or os.environ.get("ROCM_PATH", "/opt/rocm"))
    hipcc = rocm / "bin" / "hipcc"
    if not hipcc.is_file():
        found = shutil.which("hipcc")
        if not found:
            raise FileNotFoundError(
                f"hipcc not found at {hipcc} or in PATH. Install ROCm or set ROCM_PATH."
            )
        hipcc = Path(found)
        rocm = hipcc.parent.parent

    gpu_arch = arch or detect_gpu_arch(rocm)
    csrc = _package_csrc_dir()
    if not (csrc / "kokoro_kernels.hip").is_file():
        raise FileNotFoundError(f"Missing C++/HIP sources under {csrc}")

    dest_dir = Path(install_dir).expanduser() if install_dir else cache_dir()
    build_dir = dest_dir / "build"
    build_dir.mkdir(parents=True, exist_ok=True)
    dest_dir.mkdir(parents=True, exist_ok=True)

    for src_file in csrc.iterdir():
        if src_file.is_file() and (
            src_file.name == "Makefile" or src_file.suffix in (".h", ".cpp", ".hip")
        ):
            shutil.copy2(src_file, build_dir / src_file.name)

    cmd = [
        "make",
        "-C", str(build_dir),
        f"ROCM_PATH={rocm}",
        f"HIPCC={hipcc}",
        f"ARCH={gpu_arch}",
        f"INSTALL_DIR={dest_dir}",
        *targets,
        "install",
    ]
    subprocess.run(cmd, check=True)
    return dest_dir / "roccoro-engine"
