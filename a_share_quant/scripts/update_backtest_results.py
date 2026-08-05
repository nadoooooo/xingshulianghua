import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.backtest_engine import update_backtest_results


ROOT = Path(__file__).resolve().parents[1]
DB_PATH = ROOT / "data" / "quant_data.sqlite"


if __name__ == "__main__":
    result = update_backtest_results(ROOT, DB_PATH)
    print(json.dumps(result, ensure_ascii=False, indent=2))
