import subprocess
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
PROJECT_PYTHON = ROOT / ".venv" / "bin" / "python"
PYTHON = PROJECT_PYTHON if PROJECT_PYTHON.exists() else Path(sys.executable)


if __name__ == "__main__":
    port = sys.argv[1] if len(sys.argv) > 1 else "8765"
    subprocess.run([str(PYTHON), "-B", str(ROOT / "scripts" / "dashboard_server.py"), port], cwd=str(ROOT))
