"""Cross-platform runtime helpers for the local quant system.

The application is intentionally CPU-first.  This module keeps operating-system
details out of strategy and report code so the same Python entry points work on
macOS and Windows.
"""

from __future__ import annotations

import multiprocessing as mp
import os
import sys
from contextlib import contextmanager
from pathlib import Path


def project_root(anchor: Path | None = None) -> Path:
    """Return the repository root, independent of the current working directory."""
    if anchor is not None:
        candidate = Path(anchor).resolve()
        if candidate.is_file():
            candidate = candidate.parent
        return candidate
    return Path(__file__).resolve().parents[1]


ROOT = project_root()


def virtualenv_python(root: Path = ROOT, platform: str | None = None) -> Path:
    """Locate the project virtual-environment interpreter on either platform."""
    platform = platform or sys.platform
    windows_candidates = (
        root / "lianghua-env" / "Scripts" / "python.exe",
        root / ".venv-windows" / "Scripts" / "python.exe",
        root / ".venv" / "Scripts" / "python.exe",
        root / ".venv" / "Scripts" / "python",
    )
    posix_candidates = (
        root / ".venv" / "bin" / "python",
        root / ".venv" / "bin" / "python3",
    )
    candidates = windows_candidates + posix_candidates if platform.startswith("win") else posix_candidates + windows_candidates
    for candidate in candidates:
        if candidate.is_file():
            return candidate
    return Path(sys.executable).resolve()


def cpu_thread_count() -> int:
    """Use a bounded number of CPU threads, overridable for smaller machines."""
    try:
        configured = int(os.environ.get("QUANT_CPU_THREADS", "0"))
    except ValueError:
        configured = 0
    if configured > 0:
        return max(1, configured)
    count = os.cpu_count() or 2
    return max(1, min(8, count - 1 if count > 2 else count))


def cpu_environment() -> dict[str, str]:
    """Environment for deterministic CPU-only scientific Python execution."""
    threads = str(cpu_thread_count())
    return {
        "CUDA_VISIBLE_DEVICES": "-1",
        "OMP_NUM_THREADS": threads,
        "MKL_NUM_THREADS": threads,
        "OPENBLAS_NUM_THREADS": threads,
        "NUMEXPR_NUM_THREADS": threads,
        "VECLIB_MAXIMUM_THREADS": threads,
        "LIGHTGBM_NUM_THREADS": threads,
        "TOKENIZERS_PARALLELISM": "false",
    }


def is_windows() -> bool:
    return os.name == "nt"


def configure_cpu_runtime() -> None:
    """Apply CPU defaults before numpy/sklearn/xgboost are imported."""
    for key, value in cpu_environment().items():
        os.environ.setdefault(key, value)


def multiprocessing_context() -> mp.context.BaseContext:
    """Choose a context supported by the current operating system.

    Windows only supports spawn.  Spawn is also safer for scripts that import
    pandas/numpy and therefore is used on macOS when fork is unavailable.
    """
    preferred = "spawn" if os.name == "nt" else "fork"
    try:
        return mp.get_context(preferred)
    except ValueError:
        return mp.get_context("spawn")


def worker_limit(requested: int | None = None) -> int:
    """Keep process pools bounded on CPU-only Windows laptops."""
    available = max(1, (os.cpu_count() or 2) - 1)
    default = max(1, min(4, available))
    if requested is None:
        return default
    return max(1, min(int(requested), default, available))


def runtime_dirs(root: Path = ROOT) -> dict[str, Path]:
    dirs = {
        "data": root / "data",
        "logs": root / "data" / "logs",
        "runtime": root / "data" / "runtime",
        "reports": root / "data" / "reports",
    }
    for directory in dirs.values():
        directory.mkdir(parents=True, exist_ok=True)
    return dirs


@contextmanager
def nonblocking_process_lock(path: Path):
    """跨平台非阻塞进程锁；锁文件可长期存在，锁本身随进程释放。"""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    handle = path.open("a+")
    acquired = False
    try:
        if os.name == "nt":
            import msvcrt

            handle.seek(0)
            handle.write("0")
            handle.flush()
            handle.seek(0)
            try:
                msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
                acquired = True
            except OSError:
                acquired = False
        else:
            import fcntl

            try:
                fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
                acquired = True
            except OSError:
                acquired = False
        yield acquired
    finally:
        if acquired:
            try:
                if os.name == "nt":
                    import msvcrt

                    handle.seek(0)
                    msvcrt.locking(handle.fileno(), msvcrt.LK_UNLCK, 1)
                else:
                    import fcntl

                    fcntl.flock(handle.fileno(), fcntl.LOCK_UN)
            except OSError:
                pass
        handle.close()
