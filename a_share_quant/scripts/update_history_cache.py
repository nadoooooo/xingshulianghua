import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts.update_all_data import sync_database, update_history_and_aux


if __name__ == "__main__":
    stock_ok, etf_ok, _ = update_history_and_aux(include_aux=False)
    db_counts = sync_database()
    print(f"stock_history_cached={stock_ok}")
    print(f"etf_history_cached={etf_ok}")
    print(f"db_stock_hist_rows={db_counts.get('stock_hist', 0)}")
    print(f"db_etf_hist_rows={db_counts.get('etf_hist', 0)}")
