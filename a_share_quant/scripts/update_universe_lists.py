import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
STOCK_TARGET = 1000
ETF_TARGET = 100
MIN_STOCK_MARKET_CAP = 10_000_000_000
MIN_ETF_SCALE_PREFERRED = 10_000_000_000
MIN_ETF_SCALE_FALLBACK = 5_000_000_000
MIN_STOCK_AMOUNT = 100_000_000
MIN_ETF_AMOUNT = 50_000_000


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


def to_float(value) -> float:
    try:
        if isinstance(value, str):
            value = value.replace(",", "").replace("%", "")
        return float(value)
    except Exception:
        return float("nan")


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


def classify_etf(name: str) -> tuple[str, str, str]:
    if any(x in name for x in ["沪深300", "中证500", "中证1000", "A500", "创业板", "科创50", "上证50", "宽基"]):
        return "宽基", "核心宽基", name.replace("ETF", "")
    if any(x in name for x in ["货币", "添益", "日利"]):
        return "货币", "现金管理", name.replace("ETF", "")
    if any(x in name for x in ["债", "国债", "政金债", "信用债"]):
        return "债券", "防守", name.replace("ETF", "")
    if "黄金" in name:
        return "商品", "防守", "黄金"
    if any(x in name for x in ["恒生", "港股", "纳指", "标普", "中概", "日经", "德国"]):
        return "跨境", "海外", name.replace("ETF", "")
    if any(x in name for x in ["证券", "银行", "保险", "金融"]):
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
    if any(x in name for x in ["红利", "央企", "价值", "低波"]):
        return "策略", "红利价值", name.replace("ETF", "")
    return "主题", "其他", name.replace("ETF", "")


def update_stocks(ak, root: Path = ROOT) -> pd.DataFrame:
    raw = ak.stock_zh_a_spot_em()
    spot_path = root / "data" / "cache" / "spot" / "stock_zh_a_spot_em.csv"
    spot_path.parent.mkdir(parents=True, exist_ok=True)
    raw.to_csv(spot_path, index=False, encoding="utf-8-sig")
    df = raw.copy()
    df["code"] = df["代码"].astype(str).str.zfill(6)
    df["name"] = df["名称"].astype(str)
    df["market_cap"] = df["总市值"].map(to_float)
    df["float_market_cap"] = df["流通市值"].map(to_float)
    df["amount"] = df["成交额"].map(to_float)
    df["price"] = df["最新价"].map(to_float)
    df["pct_change"] = df["涨跌幅"].map(to_float)
    df = df[~df["name"].str.contains("ST|退", case=False, regex=True, na=False)]
    df = df[df["market_cap"] >= MIN_STOCK_MARKET_CAP]
    liquid = df[df["amount"] >= MIN_STOCK_AMOUNT]
    if len(liquid) >= STOCK_TARGET:
        df = liquid
    df = df.sort_values(["market_cap", "amount"], ascending=[False, False]).head(STOCK_TARGET).copy()
    classified = df["name"].map(classify_stock)
    df["industry"] = classified.map(lambda x: x[0])
    df["category"] = classified.map(lambda x: x[1])
    df["note"] = "东方财富实时列表筛选：市值100亿以上，排除ST/退市，按市值和成交额优先"
    out = df[["code", "name", "market_cap", "float_market_cap", "amount", "price", "pct_change", "industry", "category", "note"]].copy()
    out.insert(2, "enabled", True)
    out["manual_added"] = False
    target = root / "lists" / "stocks.csv"
    target.parent.mkdir(parents=True, exist_ok=True)
    out = preserve_manual_rows(out, target)
    out.to_csv(target, index=False, encoding="utf-8-sig")
    return out


def update_etfs(ak, root: Path = ROOT) -> pd.DataFrame:
    raw = ak.fund_etf_spot_em()
    spot_path = root / "data" / "cache" / "spot" / "fund_etf_spot_em.csv"
    spot_path.parent.mkdir(parents=True, exist_ok=True)
    raw.to_csv(spot_path, index=False, encoding="utf-8-sig")
    df = raw.copy()
    df["code"] = df["代码"].astype(str).str.zfill(6)
    df["name"] = df["名称"].astype(str)
    df["scale"] = df["总市值"].map(to_float)
    df["amount"] = df["成交额"].map(to_float)
    df["price"] = df["最新价"].map(to_float)
    df["pct_change"] = df["涨跌幅"].map(to_float)
    df = df[~df["name"].str.contains("LOF|REIT|REITS|退", case=False, regex=True, na=False)]
    preferred = df[df["scale"] >= MIN_ETF_SCALE_PREFERRED]
    fallback = df[(df["scale"] >= MIN_ETF_SCALE_FALLBACK) & (df["amount"] >= MIN_ETF_AMOUNT)]
    combined = pd.concat([preferred, fallback, df], ignore_index=True).drop_duplicates("code")
    combined = combined.sort_values(["scale", "amount"], ascending=[False, False]).head(ETF_TARGET).copy()
    classified = combined["name"].map(classify_etf)
    combined["type"] = classified.map(lambda x: x[0])
    combined["category"] = classified.map(lambda x: x[1])
    combined["tracking"] = classified.map(lambda x: x[2])
    combined["note"] = combined["scale"].map(lambda x: "规模100亿以上优先" if x >= MIN_ETF_SCALE_PREFERRED else "规模不足100亿，按规模和成交额补足到100只")
    out = combined[["code", "name", "type", "category", "tracking", "scale", "amount", "price", "pct_change", "note"]].copy()
    out.insert(2, "enabled", True)
    out["manual_added"] = False
    target = root / "lists" / "etfs.csv"
    target.parent.mkdir(parents=True, exist_ok=True)
    out = preserve_manual_rows(out, target)
    out.to_csv(target, index=False, encoding="utf-8-sig")
    return out


def write_markdown(stocks: pd.DataFrame, etfs: pd.DataFrame, root: Path = ROOT) -> None:
    lines = [
        "# 个股与ETF名单明细",
        "",
        f"更新时间：{pd.Timestamp.now().strftime('%Y-%m-%d %H:%M:%S')}",
        "",
        f"- 个股：{len(stocks)} 只，按市值100亿以上、排除ST/退市、优先大市值和高成交额生成。",
        f"- ETF：{len(etfs)} 只，规模100亿以上优先；当前严格100亿以上不足100只时，按规模和成交额补足。",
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
    import akshare as ak

    stocks = update_stocks(ak)
    etfs = update_etfs(ak)
    write_markdown(stocks, etfs)
    etf_100b = int((etfs["scale"] >= MIN_ETF_SCALE_PREFERRED).sum())
    print(f"stock_list_updated={len(stocks)}")
    print(f"stock_min_market_cap={stocks['market_cap'].min():.0f}")
    print(f"etf_list_updated={len(etfs)}")
    print(f"etf_scale_100b_or_above={etf_100b}")
    print(f"stocks_csv={ROOT / 'lists' / 'stocks.csv'}")
    print(f"etfs_csv={ROOT / 'lists' / 'etfs.csv'}")
    print(f"detail_md={ROOT / 'lists' / '名单明细.md'}")
