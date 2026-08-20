from pathlib import Path

from src.runtime_paths import cpu_environment, virtualenv_python, worker_limit


def _touch(path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("", encoding="utf-8")


def test_virtualenv_python_prefers_platform_specific_environment(tmp_path):
    mac_python = tmp_path / ".venv" / "bin" / "python"
    windows_python = tmp_path / ".venv-windows" / "Scripts" / "python.exe"
    _touch(mac_python)
    _touch(windows_python)

    assert virtualenv_python(tmp_path, platform="darwin") == mac_python
    assert virtualenv_python(tmp_path, platform="win32") == windows_python


def test_cpu_environment_disables_cuda_and_bounds_workers(monkeypatch):
    monkeypatch.setenv("QUANT_CPU_THREADS", "3")
    environment = cpu_environment()

    assert environment["CUDA_VISIBLE_DEVICES"] == "-1"
    assert environment["OMP_NUM_THREADS"] == "3"
    assert worker_limit(999) <= 4
