import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.ml_engine import MODEL_LABELS, run_ml_training


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="训练星枢量化多模型机器学习推荐系统")
    parser.add_argument("--models", default="", help=f"逗号分隔：{','.join(MODEL_LABELS)}")
    parser.add_argument("--periods", default="", help="逗号分隔：daily,weekly,monthly")
    parser.add_argument("--max-training-rows", type=int, default=None)
    parser.add_argument("--max-validation-rows", type=int, default=None)
    parser.add_argument("--validation-folds", type=int, default=None)
    parser.add_argument("--random-cutoffs", action="store_true", help="随机选择历史验证截点，模拟抹去截点后数据的盲测")
    parser.add_argument("--random-seed", type=int, default=None, help="随机截点与训练抽样种子")
    parser.add_argument("--evaluation-only", action="store_true", help="只保存盲测结果，不替换当前生产模型")
    parser.add_argument("--full-sample", action="store_true", help="使用全部可用训练和验证样本")
    args = parser.parse_args()

    root = Path(__file__).resolve().parents[1]
    overrides = {}
    if args.models:
        overrides["models"] = [item.strip() for item in args.models.split(",") if item.strip()]
    if args.periods:
        overrides["periods"] = [item.strip() for item in args.periods.split(",") if item.strip()]
    if args.full_sample:
        overrides["max_training_rows"] = 500000
        overrides["max_validation_rows"] = 200000
    elif args.max_training_rows is not None:
        overrides["max_training_rows"] = args.max_training_rows
    if args.max_validation_rows is not None:
        overrides["max_validation_rows"] = args.max_validation_rows
    if args.validation_folds is not None:
        overrides["validation_folds"] = args.validation_folds
    if args.random_cutoffs:
        overrides["random_validation_cutoffs"] = True
    if args.random_seed is not None:
        overrides["random_seed"] = args.random_seed
    if args.evaluation_only:
        overrides["evaluation_only"] = True

    def progress(payload: dict) -> None:
        print(json.dumps(payload, ensure_ascii=False, default=str), flush=True)

    result = run_ml_training(root, root / "data" / "quant_data.sqlite", overrides, progress=progress)
    print(result["output_dir"])
