import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.cycle_engine import CYCLE_MODEL_LABELS, run_cycle_training
from src.quant_app import QuantApp


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="训练星枢量化长短周期顶底模型")
    parser.add_argument("--models", default="", help=f"逗号分隔：{','.join(CYCLE_MODEL_LABELS)}")
    parser.add_argument("--cycles", default="short,long", help="逗号分隔：short,long")
    parser.add_argument("--stock-sample-size", type=int, default=80)
    parser.add_argument("--etf-sample-size", type=int, default=20)
    parser.add_argument("--max-training-rows", type=int, default=24000)
    parser.add_argument("--max-validation-rows", type=int, default=8000)
    parser.add_argument("--validation-folds", type=int, default=2)
    parser.add_argument("--random-cutoffs", action="store_true", help="随机选择历史验证截点，模拟抹去截点后数据的盲测")
    parser.add_argument("--random-seed", type=int, default=None, help="随机截点与训练抽样种子")
    parser.add_argument("--evaluation-only", action="store_true", help="只保存盲测结果，不替换当前生产模型")
    parser.add_argument("--full-sample", action="store_true", help="使用当天正式个股池、ETF池的全部标的及最大训练/验证样本")
    args = parser.parse_args()

    root = Path(__file__).resolve().parents[1]
    if args.full_sample:
        app = QuantApp()
        stock_sample_size = len(app._stock_universe_for_scope("all"))
        etf_sample_size = len(app._etf_universe())
    else:
        stock_sample_size = args.stock_sample_size
        etf_sample_size = args.etf_sample_size
    overrides = {
        "models": [item.strip() for item in args.models.split(",") if item.strip()] or list(CYCLE_MODEL_LABELS),
        "cycles": [item.strip() for item in args.cycles.split(",") if item.strip()],
        "asset_types": ["stock", "etf"],
        "stock_sample_size": stock_sample_size,
        "etf_sample_size": etf_sample_size,
        "max_training_rows": 500000 if args.full_sample else args.max_training_rows,
        "max_validation_rows": 200000 if args.full_sample else args.max_validation_rows,
        "validation_folds": args.validation_folds,
        "random_validation_cutoffs": args.random_cutoffs,
        "evaluation_only": args.evaluation_only,
    }
    if args.random_seed is not None:
        overrides["random_seed"] = args.random_seed

    def progress(payload: dict) -> None:
        print(json.dumps(payload, ensure_ascii=False, default=str), flush=True)

    result = run_cycle_training(root, root / "data" / "quant_data.sqlite", overrides, progress=progress)
    print(json.dumps({
        "training_run_id": result["training_run_id"],
        "output_dir": result["output_dir"],
        "report_path": result["report_path"],
    }, ensure_ascii=False), flush=True)
