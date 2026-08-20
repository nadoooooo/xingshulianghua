import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd

from src.symbols import is_beijing_stock


ROOT = Path(__file__).resolve().parents[1]
MIN_STOCK_MARKET_CAP = 10_000_000_000
MIN_ETF_SCALE = 10_000_000_000


def normalize_code(value) -> str:
    text = "".join(ch for ch in str(value) if ch.isdigit())
    return text[:6].zfill(6)


def load_cached_stock_industries(root: Path = ROOT) -> dict[str, str]:
    """读取本地基本面缓存中的最新非空行业。"""
    target_dir = Path(root) / "data" / "cache" / "fundamentals"
    frames = []
    for path in sorted(target_dir.glob("stock_yjbb_*.csv")):
        try:
            frame = pd.read_csv(path, dtype={"股票代码": str})
        except Exception:
            continue
        if frame.empty or "股票代码" not in frame.columns or "所处行业" not in frame.columns:
            continue
        frame["code"] = frame["股票代码"].map(normalize_code)
        frame["industry"] = frame["所处行业"].fillna("").astype(str).str.strip()
        frame = frame[(frame["code"] != "") & (~frame["industry"].isin({"", "nan", "None", "未分类"}))]
        if frame.empty:
            continue
        frame["report_date"] = pd.to_datetime(frame.get("报告期"), errors="coerce")
        frame["announcement_date"] = pd.to_datetime(frame.get("最新公告日期"), errors="coerce")
        frames.append(frame[["code", "industry", "report_date", "announcement_date"]])
    if not frames:
        return {}
    data = pd.concat(frames, ignore_index=True)
    data = data.sort_values(["code", "report_date", "announcement_date"]).drop_duplicates("code", keep="last")
    return dict(zip(data["code"], data["industry"]))


def _valid_industry(value) -> bool:
    return str(value or "").strip() not in {"", "nan", "None", "未分类"}


def enabled_value(value) -> bool:
    return str(value).strip().lower() not in {"false", "0", "no", "n", "否", "停用", "nan", "none", ""}


def preserve_manual_rows(generated: pd.DataFrame, target: Path) -> pd.DataFrame:
    """保留前端手工加入的标的，避免自动重建基础池时将其删除。"""
    out = generated.copy()
    if "manual_added" not in out.columns:
        out["manual_added"] = False
    if not target.exists():
        return out
    try:
        existing = pd.read_csv(target, dtype={"code": str})
    except Exception:
        return out
    if existing.empty or "manual_added" not in existing.columns:
        return out
    manual = existing[existing["manual_added"].map(enabled_value)].copy()
    if manual.empty:
        return out
    manual["code"] = manual["code"].astype(str).str.zfill(6)
    out["code"] = out["code"].astype(str).str.zfill(6)
    manual_codes = set(manual["code"])
    out.loc[out["code"].isin(manual_codes), "manual_added"] = True
    missing = manual[~manual["code"].isin(set(out["code"]))].copy()
    for column in out.columns:
        if column not in missing.columns:
            missing[column] = False if column in {"enabled", "manual_added"} else ""
    missing = missing[out.columns]
    return pd.concat([out, missing], ignore_index=True).drop_duplicates("code", keep="first")


def preserve_existing_values(generated: pd.DataFrame, target: Path, columns: list[str]) -> pd.DataFrame:
    """数据源缺字段时保留同代码的上一版值，避免临时接口降级清空股票池。"""
    out = generated.copy()
    if not target.exists() or "code" not in out.columns:
        return out
    try:
        existing = pd.read_csv(target, dtype={"code": str})
    except Exception:
        return out
    if existing.empty or "code" not in existing.columns:
        return out
    out["code"] = out["code"].astype(str).str.zfill(6)
    existing["code"] = existing["code"].astype(str).str.zfill(6)
    existing = existing.drop_duplicates("code", keep="first").set_index("code")
    for column in columns:
        if column not in out.columns or column not in existing.columns:
            continue
        missing = out[column].isna() | out[column].astype(str).str.strip().isin({"", "nan", "None", "未分类"})
        out.loc[missing, column] = out.loc[missing, "code"].map(existing[column])
    return out


def finalize_stock_pool(generated: pd.DataFrame, target: Path) -> pd.DataFrame:
    """应用正式个股池的唯一准入口径，不限制数量。"""
    out = generated.copy()
    if "code" in out.columns:
        out = out[~out["code"].map(is_beijing_stock)].copy()
    out = preserve_existing_values(
        out,
        target,
        ["market_cap", "float_market_cap", "amount", "price", "pct_change", "pe_ttm", "pb", "industry", "category"],
    )
    out = preserve_manual_rows(out, target)
    # 旧名单中的人工行也不能把北交所重新带回正式股票池。
    out = out[~out["code"].map(is_beijing_stock)].copy()
    out["market_cap"] = pd.to_numeric(out["market_cap"], errors="coerce")
    out["amount"] = pd.to_numeric(out["amount"], errors="coerce")
    out = out[~out["name"].astype(str).str.contains(r"ST|退", case=False, regex=True, na=False)]
    out = out[out["market_cap"] >= MIN_STOCK_MARKET_CAP]
    return out.sort_values(["market_cap", "amount"], ascending=[False, False], na_position="last").drop_duplicates("code").reset_index(drop=True)


def to_float(value) -> float:
    try:
        if isinstance(value, str):
            value = value.replace(",", "").replace("%", "")
        return float(value)
    except Exception:
        return float("nan")


def _try_call(ak, func_names: list[str]) -> tuple[pd.DataFrame, str, str]:
    last_error = ""
    for func in func_names:
        if not hasattr(ak, func):
            continue
        try:
            data = getattr(ak, func)()
            if isinstance(data, pd.DataFrame) and not data.empty:
                return data, func, ""
        except Exception as exc:
            last_error = f"{type(exc).__name__}: {exc}"
    return pd.DataFrame(), "", last_error


def classify_stock(name: str) -> tuple[str, str]:
    rules = [
        ("银行", "银行", "金融核心"),
        ("证券", "非银金融", "券商核心"),
        ("保险", "非银金融", "保险核心"),
        ("电力", "公用事业", "防守核心"),
        ("能源", "公用事业", "能源核心"),
        ("煤", "煤炭", "资源核心"),
        ("石油", "石油石化", "资源核心"),
        ("矿", "有色金属", "资源核心"),
        ("铜", "有色金属", "资源核心"),
        ("铝", "有色金属", "资源核心"),
        ("钢", "钢铁", "周期核心"),
        ("化", "基础化工", "周期核心"),
        ("药", "医药生物", "医药核心"),
        ("医疗", "医药生物", "医药核心"),
        ("生物", "医药生物", "医药核心"),
        ("酒", "食品饮料", "消费核心"),
        ("食品", "食品饮料", "消费核心"),
        ("乳", "食品饮料", "消费核心"),
        ("家", "家用电器", "消费核心"),
        ("汽车", "汽车", "制造核心"),
        ("车", "汽车", "制造核心"),
        ("电池", "电力设备", "新能源核心"),
        ("光伏", "电力设备", "新能源核心"),
        ("锂", "电力设备", "新能源核心"),
        ("电子", "电子", "科技核心"),
        ("芯", "电子", "科技核心"),
        ("半导", "电子", "科技核心"),
        ("通信", "通信", "科技核心"),
        ("软件", "计算机", "科技核心"),
        ("科技", "计算机", "科技核心"),
        ("网络", "传媒/计算机", "科技核心"),
        ("传媒", "传媒", "成长核心"),
        ("军", "国防军工", "军工核心"),
        ("航", "国防军工", "军工核心"),
        ("建筑", "建筑装饰", "基建核心"),
        ("建材", "建筑材料", "基建核心"),
        ("地产", "房地产", "地产核心"),
        ("高速", "交通运输", "高股息核心"),
        ("港", "交通运输", "交通运输"),
        ("物流", "交通运输", "交通运输"),
    ]
    for keyword, industry, category in rules:
        if keyword in name:
            return industry, category
    return "未分类", "大市值核心"


def apply_stock_classification(frame: pd.DataFrame, root: Path = ROOT) -> pd.DataFrame:
    """行业优先使用已有值和基本面缓存，名称关键词仅作最后兜底。"""
    out = frame.copy()
    cached = load_cached_stock_industries(root)
    guessed = out.get("name", pd.Series("", index=out.index)).map(classify_stock)
    cached_industry = out.get("code", pd.Series("", index=out.index)).map(
        lambda value: cached.get(normalize_code(value), "")
    )
    existing_industry = out.get("industry", pd.Series("", index=out.index))
    out["industry"] = [
        str(existing).strip()
        if _valid_industry(existing)
        else (str(cached_value).strip() if _valid_industry(cached_value) else guess[0])
        for existing, cached_value, guess in zip(existing_industry, cached_industry, guessed)
    ]
    existing_category = out.get("category", pd.Series("", index=out.index))
    out["category"] = [
        str(existing).strip() if _valid_industry(existing) else guess[1]
        for existing, guess in zip(existing_category, guessed)
    ]
    return out


def classify_etf(name: str) -> tuple[str, str, str]:
    if any(x in name for x in ["沪深300", "中证500", "中证1000", "A500", "创业板", "科创50", "上证50", "宽基"]):
        return "宽基", "核心宽基", name.replace("ETF", "")
    if any(x in name for x in ["货币", "添益", "日利"]):
        return "货币", "现金管理", name.replace("ETF", "")
    if any(x in name for x in ["债", "国债", "政金债", "信用债"]):
        return "债券", "防守", name.replace("ETF", "")
    if "黄金" in name:
        return "商品", "防守", "黄金"
    if any(x in name for x in ["恒生", "港股", "纳指", "纳斯达克", "标普", "中概", "日经", "德国"]):
        return "跨境", "海外", name.replace("ETF", "")
    if any(x in name for x in ["证券", "券商", "银行", "保险", "金融"]):
        return "行业", "金融", name.replace("ETF", "")
    if any(x in name for x in ["医药", "医疗", "创新药"]):
        return "行业", "医药", name.replace("ETF", "")
    if any(x in name for x in ["消费", "酒", "食品"]):
        return "行业", "消费", name.replace("ETF", "")
    if any(x in name for x in ["半导", "芯片", "通信", "人工智能", "软件", "云", "数据"]):
        return "行业", "科技", name.replace("ETF", "")
    if any(x in name for x in ["新能源", "光伏", "电池", "汽车"]):
        return "行业", "新能源", name.replace("ETF", "")
    if any(x in name for x in ["军工", "国防"]):
        return "行业", "军工", name.replace("ETF", "")
    if any(x in name for x in ["有色", "煤炭", "化工"]):
        return "行业", "资源化工", name.replace("ETF", "")
    if any(x in name for x in ["电力", "电网"]):
        return "行业", "公用事业", name.replace("ETF", "")
    if any(x in name for x in ["机器人", "卫星"]):
        return "行业", "先进制造", name.replace("ETF", "")
    if any(x in name for x in ["自由现金流", "高股息"]):
        return "策略", "红利价值", name.replace("ETF", "")
    if any(x in name for x in ["上证180", "上证指数", "科创创业"]):
        return "宽基", "核心宽基", name.replace("ETF", "")
    if any(x in name for x in ["红利", "央企", "价值", "低波"]):
        return "策略", "红利价值", name.replace("ETF", "")
    return "主题", "其他", name.replace("ETF", "")


def update_stocks(ak, root: Path = ROOT, *, require_fresh_snapshot: bool = False) -> pd.DataFrame:
    spot_path = root / "data" / "cache" / "spot" / "stock_zh_a_spot_em.csv"
    raw, source_func, source_error = _try_call(ak, [
        "stock_zh_a_spot_em",
        "stock_zh_a_spot_tx",
        "stock_zh_a_spot",
    ])
    if raw.empty and require_fresh_snapshot:
        raise RuntimeError(f"个股全市场快照接口失败：{source_error or 'empty response'}")
    if raw.empty and spot_path.exists():
        try:
            cached_spot = pd.read_csv(spot_path, dtype={"代码": str, "code": str})
        except Exception:
            cached_spot = pd.DataFrame()
        if not cached_spot.empty and any(column in cached_spot.columns for column in ["总市值", "zsz", "market_cap"]):
            raw = cached_spot
            source_func = "全市场行情缓存"
    if raw.empty:
        names, _, name_error = _try_call(ak, [
            "stock_info_a_code_name",
            "stock_info_sh_name_code",
            "stock_info_sz_name_code",
        ])
        if names.empty:
            raise RuntimeError(f"个股名单接口全部失败：{source_error or name_error or 'unknown error'}")
        df = names.copy()
        columns = df.columns.tolist()
        code_col = next((c for c in columns if "代码" in c or "code" in c.lower()), None)
        name_col = next((c for c in columns if "名称" in c or "name" in c.lower()), None)
        if code_col is None or name_col is None:
            raise RuntimeError("个股名单接口缺少代码或名称列")
        df = pd.DataFrame({
            "code": df[code_col].astype(str).map(normalize_code),
            "name": df[name_col].astype(str),
            "market_cap": np.nan,
            "float_market_cap": np.nan,
            "amount": np.nan,
            "price": np.nan,
            "pct_change": np.nan,
            "pe_ttm": np.nan,
            "pb": np.nan,
        })
        df = df.drop_duplicates("code")
        df = apply_stock_classification(df, root)
        df["note"] = f"备用接口名单生成：{name_col or '代码名称列表'}；东方财富失败后自动回退"
        out = df[["code", "name", "market_cap", "float_market_cap", "amount", "price", "pct_change", "pe_ttm", "pb", "industry", "category", "note"]].copy()
        out.insert(2, "enabled", True)
        out["manual_added"] = False
        target = root / "lists" / "stocks.csv"
        target.parent.mkdir(parents=True, exist_ok=True)
        out = finalize_stock_pool(out, target)
        out.to_csv(target, index=False, encoding="utf-8-sig")
        return out

    spot_path.parent.mkdir(parents=True, exist_ok=True)
    df = raw.copy()
    code_col = "代码" if "代码" in df.columns else next((c for c in df.columns if "代码" in c or "code" in c.lower()), None)
    name_col = "名称" if "名称" in df.columns else next((c for c in df.columns if "名称" in c or "name" in c.lower()), None)
    if code_col is None or name_col is None:
        raise RuntimeError(f"个股名单接口返回数据缺少代码或名称列：{source_func or source_error}")
    df["code"] = df[code_col].astype(str).map(normalize_code)
    df["name"] = df[name_col].astype(str)
    market_cap_col = "总市值" if "总市值" in df.columns else ("zsz" if "zsz" in df.columns else None)
    float_market_cap_col = "流通市值" if "流通市值" in df.columns else ("ltsz" if "ltsz" in df.columns else None)
    amount_col = "成交额" if "成交额" in df.columns else ("turnover" if "turnover" in df.columns else None)
    price_col = "最新价" if "最新价" in df.columns else ("zxj" if "zxj" in df.columns else None)
    pct_change_col = "涨跌幅" if "涨跌幅" in df.columns else ("zdf" if "zdf" in df.columns else None)
    pe_col = next((column for column in df.columns if "市盈率" in str(column)), "pe_ttm" if "pe_ttm" in df.columns else None)
    pb_col = next((column for column in df.columns if "市净率" in str(column)), "pn" if "pn" in df.columns else None)
    market_cap_scale = 1e8 if market_cap_col == "zsz" else 1.0
    float_market_cap_scale = 1e8 if float_market_cap_col == "ltsz" else 1.0
    amount_scale = 1e4 if amount_col == "turnover" else 1.0
    df["market_cap"] = df[market_cap_col].map(to_float) * market_cap_scale if market_cap_col else np.nan
    df["float_market_cap"] = df[float_market_cap_col].map(to_float) * float_market_cap_scale if float_market_cap_col else np.nan
    df["amount"] = df[amount_col].map(to_float) * amount_scale if amount_col else np.nan
    df["price"] = df[price_col].map(to_float) if price_col else np.nan
    df["pct_change"] = df[pct_change_col].map(to_float) if pct_change_col else np.nan
    df["pe_ttm"] = df[pe_col].map(to_float) if pe_col else np.nan
    df["pb"] = df[pb_col].map(to_float) if pb_col else np.nan
    # 全市场接口即使返回北交所，也不写入本地快照缓存。
    df = df[~df["code"].map(is_beijing_stock)].copy()
    cache = raw.loc[df.index].copy()
    snapshot_time = pd.Timestamp.now(tz="Asia/Shanghai")
    for column, values in {
        "代码": df["code"], "名称": df["name"], "最新价": df["price"],
        "涨跌幅": df["pct_change"], "成交额": df["amount"], "总市值": df["market_cap"],
        "流通市值": df["float_market_cap"], "市盈率-动态": df["pe_ttm"], "市净率": df["pb"],
        "数据日期": snapshot_time.date().isoformat(),
        "更新时间": snapshot_time.isoformat(timespec="seconds"),
        "行情源": source_func or "未知实时接口",
    }.items():
        cache[column] = values
    cache.to_csv(spot_path, index=False, encoding="utf-8-sig")
    df = df[~df["name"].str.contains("ST|退", case=False, regex=True, na=False)]
    df = apply_stock_classification(df, root)
    df["note"] = f"实时列表筛选：优先使用东方财富；{source_func or '备用代码名单'}；排除ST/退市，总市值100亿元以上，不限数量"
    out = df[["code", "name", "market_cap", "float_market_cap", "amount", "price", "pct_change", "pe_ttm", "pb", "industry", "category", "note"]].copy()
    out.insert(2, "enabled", True)
    out["manual_added"] = False
    target = root / "lists" / "stocks.csv"
    target.parent.mkdir(parents=True, exist_ok=True)
    out = finalize_stock_pool(out, target)
    out.to_csv(target, index=False, encoding="utf-8-sig")
    return out


def update_etfs(ak, root: Path = ROOT, *, require_fresh_snapshot: bool = False) -> pd.DataFrame:
    spot_path = root / "data" / "cache" / "spot" / "fund_etf_spot_em.csv"
    from_cache = False
    try:
        raw = ak.fund_etf_spot_em()
    except Exception as exc:
        if require_fresh_snapshot:
            raise RuntimeError(f"ETF全市场快照接口失败：{type(exc).__name__}: {exc}") from exc
        raw = pd.read_csv(spot_path, dtype={"代码": str}) if spot_path.exists() else pd.DataFrame()
        from_cache = True
    if raw.empty:
        if require_fresh_snapshot:
            raise RuntimeError("ETF全市场快照接口返回空数据")
        raise RuntimeError("ETF实时行情和全市场行情缓存均不可用")
    spot_path.parent.mkdir(parents=True, exist_ok=True)
    if not from_cache:
        raw.to_csv(spot_path, index=False, encoding="utf-8-sig")
    df = raw.copy()
    df["code"] = df["代码"].astype(str).str.zfill(6)
    df["name"] = df["名称"].astype(str)
    df["scale"] = df["总市值"].map(to_float)
    df["amount"] = df["成交额"].map(to_float)
    df["price"] = df["最新价"].map(to_float)
    df["pct_change"] = df["涨跌幅"].map(to_float)
    df = df[~df["name"].str.contains("LOF|REIT|REITS|退", case=False, regex=True, na=False)]
    combined = df[df["scale"] >= MIN_ETF_SCALE].copy()
    combined = combined.sort_values(["scale", "amount"], ascending=[False, False]).drop_duplicates("code").reset_index(drop=True)
    classified = combined["name"].map(classify_etf)
    combined["type"] = classified.map(lambda x: x[0])
    combined["category"] = classified.map(lambda x: x[1])
    combined["tracking"] = classified.map(lambda x: x[2])
    combined["note"] = "规模100亿元以上，不限数量"
    out = combined[["code", "name", "type", "category", "tracking", "scale", "amount", "price", "pct_change", "note"]].copy()
    out.insert(2, "enabled", True)
    out["manual_added"] = False
    target = root / "lists" / "etfs.csv"
    target.parent.mkdir(parents=True, exist_ok=True)
    out = preserve_manual_rows(out, target)
    out["scale"] = pd.to_numeric(out["scale"], errors="coerce")
    out["amount"] = pd.to_numeric(out["amount"], errors="coerce")
    out = out[out["scale"] >= MIN_ETF_SCALE]
    out = out.sort_values(["scale", "amount"], ascending=[False, False], na_position="last").drop_duplicates("code").reset_index(drop=True)
    out.to_csv(target, index=False, encoding="utf-8-sig")
    return out


def write_markdown(stocks: pd.DataFrame, etfs: pd.DataFrame, root: Path = ROOT) -> None:
    lines = [
        "# 个股与ETF名单明细",
        "",
        f"更新时间：{pd.Timestamp.now().strftime('%Y-%m-%d %H:%M:%S')}",
        "",
        f"- 个股：{len(stocks)} 只，排除北交所、ST/*ST/退市且总市值不低于100亿元，展示当日全部符合标的。",
        f"- ETF：{len(etfs)} 只，规模不低于100亿元，展示当日全部符合标的。",
        "",
        "## 个股名单",
        "",
        "| 代码 | 名称 | 市值(亿) | 流通市值(亿) | 成交额(亿) | 行业 | 分类 |",
        "|---|---:|---:|---:|---:|---|---|",
    ]
    for _, row in stocks.iterrows():
        lines.append(f"| {row['code']} | {row['name']} | {row['market_cap'] / 1e8:.1f} | {row['float_market_cap'] / 1e8:.1f} | {row['amount'] / 1e8:.2f} | {row['industry']} | {row['category']} |")
    lines.extend([
        "",
        "## ETF名单",
        "",
        "| 代码 | 名称 | 类型 | 分类 | 规模(亿) | 成交额(亿) | 说明 |",
        "|---|---:|---|---|---:|---:|---|",
    ])
    for _, row in etfs.iterrows():
        lines.append(f"| {row['code']} | {row['name']} | {row['type']} | {row['category']} | {row['scale'] / 1e8:.1f} | {row['amount'] / 1e8:.2f} | {row['note']} |")
    target = root / "lists" / "名单明细.md"
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    # 命令行入口也遵守统一时间桶；底层 update_stocks/update_etfs 仅供已经
    # 判断“确有新时段”的更新协调器调用，避免人工连续执行时重复拉全市场。
    import datetime as dt
    import akshare as ak

    from scripts.update_all_data import refresh_market_snapshots, refresh_trade_calendar
    from src.incremental_update import latest_complete_trade_date

    now = dt.datetime.now().replace(tzinfo=None)
    trading_dates, calendar_coverage, calendar_summary = refresh_trade_calendar(
        ak,
        now,
        root=ROOT,
    )
    target_trade_date = latest_complete_trade_date(
        now,
        trading_dates,
        calendar_complete_through=calendar_coverage,
    )
    print(
        f"trade_calendar_status={calendar_summary.get('status', '')};"
        f"rows={calendar_summary.get('rows', 0)};"
        f"error={calendar_summary.get('error', '')}"
    )
    if not trading_dates or target_trade_date not in set(trading_dates):
        detail = calendar_summary.get("error") or "本地和数据源均无可用交易日历"
        print(f"incremental_update_error=无法确认最近交易日，本轮未继续检查，避免制造虚假缺口：{detail}")
        raise SystemExit(1)
    stocks, etfs, results = refresh_market_snapshots(
        ak,
        now,
        target_trade_date,
        root=ROOT,
        is_trading_day=now.date() in set(trading_dates) if trading_dates else None,
    )
    for asset_type, item in results.items():
        print(
            f"{asset_type}_snapshot_status={item.get('status', '')};"
            f"rows={item.get('rows', 0)};bucket={item.get('bucket', '')};"
            f"error={item.get('error', '')}"
        )
    print(f"stock_list_rows={len(stocks)}")
    print(f"etf_list_rows={len(etfs)}")
    if (
        calendar_summary.get("status") in {"failed", "skipped_retry_cooldown"}
        or any(not item.get("ok", False) for item in results.values())
    ):
        raise SystemExit(1)
