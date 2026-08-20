import os
import subprocess
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.runtime_paths import cpu_environment, virtualenv_python


PYTHON = virtualenv_python(ROOT)


if __name__ == "__main__":
    port = sys.argv[1] if len(sys.argv) > 1 else "8770"
    environment = dict(os.environ)
    environment.update(cpu_environment())
    subprocess.run(
        [str(PYTHON), "-B", str(ROOT / "scripts" / "dashboard_server.py"), port],
        cwd=str(ROOT),
        env=environment,
    )
