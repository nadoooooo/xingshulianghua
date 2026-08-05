import sys
import argparse
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.quant_app import run_report


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--scope", default="all", help="all/sh/cyb/kcb")
    parser.add_argument("--algorithm", default=None, help="balanced/momentum/reversal/defensive or custom key")
    args = parser.parse_args()
    path = run_report("monthly", scope=args.scope, algorithm=args.algorithm)
    print(path)
