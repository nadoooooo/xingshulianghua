# 个股与 ETF 名单维护说明

本系统当前只使用 CSV 文件维护正式股票池，不再使用旧版十几只 `stock_seed_universe` / `etf_universe` 内嵌种子名单。

## 1. 当前正式名单入口

在 `configs/data.yaml` 中配置名单文件：

```yaml
stock_pool_file: lists/stocks.csv # 正式个股池文件
etf_pool_file: lists/etfs.csv     # 正式 ETF 池文件
prefer_local_stock_pool: true     # true 表示以本地完整个股池为扫描范围
```

控制台“数据与股票池”页签顶部会实时显示两个文件的实际启用数量和来源路径。数量来自 CSV 当前内容，不是写死的页面数字。

## 2. 个股池维护

默认文件：

```text
lists/stocks.csv
```

主要列：

- `code`：6 位股票代码，例如 `600519`、`300750`。
- `name`：股票名称。
- `enabled`：是否启用；`true` / `1` 表示参与扫描，`false` / `0` 表示停用。
- `market_cap`：总市值，单位为元。
- `float_market_cap`：流通市值，单位为元。
- `amount`：最近日成交额，单位为元。
- `industry`：行业，用于页面分类查看。
- `category`：自定义股票池分类。
- `note`：名单来源或维护备注。

系统读取 CSV 中全部启用股票，再执行 `data.yaml` 中的市值、流动性、ST 和价格过滤；生成报告时不会按固定数量截断推荐结果。

## 3. ETF 池维护

默认文件：

```text
lists/etfs.csv
```

主要列：

- `code`：6 位 ETF 代码，例如 `510300`、`159915`。
- `name`：ETF 名称。
- `enabled`：是否启用。
- `type`：宽基、行业、主题、跨境、债券、货币、商品或策略等类型。
- `category`：自定义分类。
- `tracking`：跟踪指数或标的。
- `scale`：基金规模，单位为元。
- `amount`：最近日成交额，单位为元。
- `note`：名单来源或维护备注。

ETF 历史行情接口不可用时，系统会降级为实时行情观察信号，并在报告里明确标注。

## 4. 两种个股池模式

### 本地正式池模式（建议日常使用）

```yaml
prefer_local_stock_pool: true
refresh_stock_spot: true
```

扫描 `stock_pool_file` 中全部启用股票，范围稳定、数量可核对。实时行情刷新失败时仍可使用本地名单和缓存。

### 全市场实时列表模式

```yaml
prefer_local_stock_pool: false
refresh_stock_spot: true
```

系统会尝试读取全市场实时 A 股列表，再执行市值、流动性和名称过滤。免费接口波动时可能变慢或失败；失败后自动回到本地正式个股池。

## 5. 推荐维护流程

1. 在控制台查看正式个股池和 ETF 池实际数量。
2. 编辑 `lists/stocks.csv` 或 `lists/etfs.csv`。
3. 点击“刷新页面数据”，确认新数量和名单明细正确。
4. 点击“更新历史缓存”。
5. 再生成日报、周报或月报。

命令行也可更新历史缓存：

```bash
/Users/zmd/Desktop/量化系统方案/a_share_quant/.venv/bin/python -B scripts/update_history_cache.py
```

## 6. 注意事项

- 股票和 ETF 代码都应保持 6 位，尤其要保留 `000`、`002`、`300`、`159` 开头的前导零。
- 大幅修改名单后，应先更新历史缓存，避免因日线不足只能生成观察信号。
- `enabled=false` 的标的不进入页面计数、策略扫描和报告推荐。
- 每个英文配置参数在前台 YAML 编辑器中都附有中文含义、单位和调节说明。
