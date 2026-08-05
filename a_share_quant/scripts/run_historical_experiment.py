import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.historical_experiment import run_historical_experiment


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="运行星枢量化历史随机截点盲测")
    parser.add_argument("--rounds", type=int, default=50)
    parser.add_argument("--training-trade-days", type=int, default=180)
    parser.add_argument("--stock-sample-size", type=int, default=100)
    parser.add_argument("--etf-sample-size", type=int, default=30)
    parser.add_argument("--periods", default="daily,weekly,monthly")
    parser.add_argument("--algorithms", default="balanced")
    parser.add_argument("--random-seed", type=int, default=20260729)
    args = parser.parse_args()

    root = Path(__file__).resolve().parents[1]
    config = {
        "rounds": args.rounds,
        "training_trade_days": args.training_trade_days,
        "stock_sample_size": args.stock_sample_size,
        "etf_sample_size": args.etf_sample_size,
        "periods": [item.strip() for item in args.periods.split(",") if item.strip()],
        "algorithms": [item.strip() for item in args.algorithms.split(",") if item.strip()],
        "asset_types": ["stock", "etf"],
        "scope": "all",
        "random_seed": args.random_seed,
    }

    def progress(payload: dict) -> None:
        print(json.dumps(payload, ensure_ascii=False, default=str), flush=True)

    result = run_historical_experiment(root, config, progress=progress)
    print(json.dumps({
        "experiment_id": result["experiment_id"],
        "output_dir": result["output_dir_relative"],
        "report_path": result["files"]["中文报告"],
    }, ensure_ascii=False), flush=True)
