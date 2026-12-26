"""Builds the Cython engine. Project metadata lives in pyproject.toml."""

import platform
import sys
from pathlib import Path

from Cython.Build import cythonize
from setuptools import Extension, setup


def windows_vectors() -> list[str]:
    """MSVC has no -march=native, and without being told uses only what CPUs had in 2003."""
    import ctypes

    has = ctypes.windll.kernel32.IsProcessorFeaturePresent
    # PF_AVX512F_INSTRUCTIONS_AVAILABLE and PF_AVX2_INSTRUCTIONS_AVAILABLE
    return ["/arch:AVX512"] if has(41) else ["/arch:AVX2"] if has(40) else []


if sys.platform == "win32":
    BASE = ["/O2", *windows_vectors()]
    FAST = [*BASE, "/fp:fast"]
else:
    # Built on the machine that runs it, so target the local CPU's vector units.
    native = "-mcpu=native" if platform.machine() in ("arm64", "aarch64") else "-march=native"
    BASE = ["-O3", native, "-Wno-unused-function", "-Wno-unreachable-code"]
    # Only the network does float maths that is safe to re-associate for SIMD.
    FAST = [*BASE, "-ffast-math"]


def extensions():
    for path in sorted(Path("shengji_bot/engine").glob("*.pyx")):
        args = FAST if path.stem == "net" else BASE
        yield Extension(f"shengji_bot.engine.{path.stem}", [str(path)], extra_compile_args=args)


setup(
    ext_modules=cythonize(
        list(extensions()),
        compiler_directives={
            "language_level": 3,
            "boundscheck": False,
            "wraparound": False,
            "initializedcheck": False,
            "cdivision": True,
        },
    )
)
