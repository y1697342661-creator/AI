# 美股量化交易系统独立技术审计与修复复核报告（v2.2.0）

> **审计与复核声明**：本报告先以指定基线提交 `14dcdf054a86ddc9c952d7f30afaacd124711da0` 的真实代码和数据独立审计，再吸收外部独立复核意见收紧证据链，随后完成全部工程/数据/时区/口径对齐修复（**未修改 `v2.2.0` 策略核心参数与因子权重**），并在冻结数据快照上重跑全部可复现验证。任何测试通过均**不等同于策略未来有效或收益有保证**。

---

## 一、审计对象与可复现产物

| 审计项 | 核实结果 |
|---|---|
| **仓库地址** | `https://github.com/y1697342661-creator/AI.git`（branch: `main`） |
| **初审基线 Commit SHA** | `14dcdf054a86ddc9c952d7f30afaacd124711da0` |
| **可复现审计脚本（已入库）** | `research/audit/run_independent_audit.py`（任意环境 `git checkout` 后运行 `python research/audit/run_independent_audit.py` 即可独立复现） |
| **冻结研究数据清单（已入库）** | `research/screener_backtest/snapshot_manifest.json`（含 44 只核心标的 CSV 行数、起止日期及 SHA256 哈希） |
| **核心行情覆盖区间（修复后）** | 44/44 核心标的同源单基数 `2020-01-01 ~ 2026-12-04`（`SPY.csv` 为 `2019-12-05 ~ 2026-12-04`，1,759 行）；仅 8 只实际上市晚于 `2021-01-04` 的股票从真实上市/历史起点开始：`APP` (`2021-04-15`)、`COIN` (`2021-04-14`)、`OKLO` (`2021-07-08`)、`HOOD` (`2021-07-29`)、`NU` (`2021-12-09`)、`CEG` (`2022-02-02`)、`ARM` (`2023-09-14`)、`GEV` (`2024-03-27`)。`WMT` 与 `PLTR` 已完整补齐至 2020 年。 |
| **模拟盘实盘样本** | `data/rotation/alpaca_paper_orders.csv` 中 `screener-v2.2.0` 仅 6 笔建仓单（`2026-12-02` ~ `2026-12-04`，共 3 个交易日），样本极短，不作统计显著性推断。 |

---

## 二、问题清单、原始证据与修复闭环记录

### 1. 收盘信号约束与数据口径缺陷（已修复并复测）

#### [R-1] 生产行情缺少“美东当日未收盘 K 线”门禁（违反收盘信号约束；非传统未来前视）
- **严重程度**：`High`（生产与日线回测不一致风险）
- **原代码位置**：`src/mu_quant/screener/engine.py` L88–L114、`.github/workflows/us_screener_daily.yml` L5–L9
- **初审原始证据（收紧后表述）**：
  - `data/screener/scan_history.csv` L11–L12 记录系统曾于 `2026-12-02T17:28:50` 与 `17:54:26`（UTC = 美东 `12:28 ~ 12:54 EST` 盘中时段）运行并输出 `signal_date=2026-12-02`；
  - 需严谨说明：日志未保存当时 API 原始响应与瞬时 `latest_allocation.json`，且盘中价格在当时是已知的，因此该问题本质是**缺少未收盘 bar 过滤门禁、导致盘中触发时违反日线收盘信号约束**（注：原 `us_screener_daily.yml` 中 `on: push` 仅在修改 workflow/config 路径时触发，`workflow_dispatch` 可任意时段手动触发）。
- **已实施修复**：
  1. 在 `src/mu_quant/screener/engine.py` 新增 `_filter_completed_us_bars(df, now_ny=None)`，按 `ZoneInfo("America/New_York")` 在交易日 `16:05 ET` 前强制剔除 `Date >= ny_today` 的未完成 K 线，并应用于 `_fetch_eastmoney_kline` 与 `_fetch_yahoo_kline`；
  2. 移除 `.github/workflows/us_screener_daily.yml` 中的 `on: push` 自动写回触发。
- **修复验证**：新增单元测试 `test_incomplete_intraday_bar_filtered_before_ny_close`（`tests/test_screener_v1.py`），mock 美东 `12:30 EST`（剔除当日 bar）与 `16:10 EST`（保留当日 bar），断言通过。

---

#### [R-2] 前复权（`fqt=1`）局部增量拼接导致 `2022-12-30 -> 2023-01-03` 价格与成交量断层
- **严重程度**：`High`（数据质量与回测污染）
- **原代码位置**：`src/mu_quant/screener/engine.py` L297–L333（原 `load_or_refresh_stock` 仅拉取 `beg="20230101"` 与旧长历史直接 `pd.concat`）
- **修复前原始 CSV 行证据**（Commit `14dcdf0` 本地 CSV 实录）：
  ```csv
  # data/screener/raw/SPY.csv (修复前：2022-12-30 为 6 位小数旧源未复权价；2023-01-03 变为 3 位小数 EastMoney fqt=1)
  2022-12-30,380.640015,382.579987,378.429993,382.429993,84022200.0
  2023-01-03,366.618,368.583,360.381,363.232,74850731.0   # 隔夜 OpenGap = -4.13%

  # data/screener/raw/NVDA.csv (修复前：2022-12-30 成交量 3.10 亿为 10 拆 1 复权量纲；2023-01-03 骤降至 4,012 万原始量纲)
  2022-12-30,14.334,14.629,14.233,14.614,310490000.0
  2023-01-03,14.001,14.146,13.246,13.465,40127658.0       # 隔夜 OpenGap = -4.19%，成交量跳变 7.7x
  ```
- **已实施修复**：
  1. `load_or_refresh_stock` 改为统一从 `beg="20200101"` 单源全量拉取同基数前复权历史（Yahoo 备用源同步扩大至 `range_str="7y"`；极端转板场景按重叠首日比值校准后再合并）；
  2. 全量重建 44 只核心标的 CSV，并生成 `research/screener_backtest/snapshot_manifest.json` 锁定 SHA256 哈希。
- **修复后原始验证输出**（`research/audit/run_independent_audit.py`）：
  ```text
  Check SPY  : 2022-12-30 C=364.768 V=84022200 -> 2023-01-03 O=366.618 (Gap=+0.51%) C=363.232 V=74850700
  Check NVDA : 2022-12-30 C=13.764  V=31048983 -> 2023-01-03 O=14.001  (Gap=+1.72%) C=13.465  V=40127658
  Check WMT  : 2022-12-30 C=45.277  V=11505900 -> 2023-01-03 O=45.520  (Gap=+0.54%) C=45.855  V=17249700
  Snapshot SHA256 manifest verified: True (mismatches=[])
  ```
  价格跨年断层与 NVDA 10 倍成交量量纲断层均已彻底消除，且 `WMT` 完整补齐 2020–2026 历史。

---

#### [R-3] 因子函数 `len(df)` 调用契约风险（降级为潜在风险，原生产未触发，已修复）
- **严重程度**：`Low`（潜在调用契约风险；原生产路径仅传入截至当日数据取末行，未发生泄漏）
- **修复**：`src/mu_quant/screener/engine.py` 去除 `min_ma200` 与 `high_52w` 对 `len(df)` 的依赖，改用固定常量窗口。静态扫描 `LenDfRolling = 0`，新增单测 `test_defense_factors_independent_of_future_length` 通过。

---

#### [R-4] 宿主机本地 naive 时间戳混用（UTC / UTC+8 / ET）
- **严重程度**：`Medium`
- **修复**：`engine.py` 与 `alpaca_paper.py` 所有持久化时间戳统一为带时区标识的 UTC ISO（`+00:00`），所有美股交易日判定与 Yahoo 日线时间戳转换统一使用 `ZoneInfo("America/New_York")`。静态扫描 `NaiveNow = 0`。

---

#### [R-5] 研究数据离线不可复现 & 回测引擎与生产执行器对齐（部分可对齐项已修复）
- **已修复项**：
  1. `run_screener_backtest.py` 新增 `offline_only=True`，`run_v22_experiments.py` 与 `run_walk_forward.py` 严格只读冻结的本地 CSV 快照（配合 `snapshot_manifest.json` SHA256 校验），不再联网静默改写磁盘；
  2. `run_v22_experiments.py` 的 `LiveAligned_v2.2.0 + Stop18%` 补齐了与生产一致的 **`prev_reg` 每日持久化更新**、**`rebalance_tol=0.02`**（2% 权重容忍度）及 **`dd_halt=0.30`**（`-30%` 熔断锁定）。
- **仍存在且无法在日线回测中完全消除的实盘/回测差异（必须披露）**：
  1. **成交时点与撮合价差异（高）**：回测按次日开盘价 `Open[T+1]` 撮合，生产执行窗口在美东 `09:50 ~ 11:30 ET`（目标约 `10:00 ET`）以市价单成交，二者存在开盘后 30 分钟内价格波动与额外滑点差异（回测不得称为“完全实盘对齐”，需参考 `30bp / 50bp` 滑点压力测试作为保守对照）；
  2. **选股池范围差异**：生产 `us_screener_daily.yml` 启用 `--scan-mode full_market`（当前 3 只进攻持仓 `DIS, SN, MRNA` 来自全市场漏斗），但缺少历史每日全市场成交额/市值快照，回测仅覆盖 44 只核心池；
  3. **止损触发时点差异**：生产 `-18%` 移动止损在每日 ~10:00 ET 盘中以实时价触发并当场市价卖出，回测在日线收盘触发、次日开盘卖出。

#### [R-6] 二次只读审阅发现的 3 项执行安全与 Fail-Closed 漏洞（已全部修复并单测覆盖）
1. **`data_health.core_total` 分母防漏计（高）**：`engine.py` 原先用成功拉取的 `len(core_rows)` 作分母，若核心标的大面积取数失败，`fresh_ratio` 仍可能误报 `100%`。已改为以配置核心池全集 `expected_core_syms` 为分母，并将 `core_loaded`、`failed_core_symbols`、`errors_count` 写入 `data_health`；
2. **风险状态文件损坏/写入失败 Fail-Closed（中高）**：`alpaca_paper.py` 原 `_load_risk_state` 在 JSON 损坏时静默回退默认空状态、`_save_risk_state` 失败仅打日志。已改为：文件存在但损坏/不可读时立即 fail-closed 锁定 `halted=True` 且保留损坏文件供取证；持久化改为原子写入（`.tmp -> os.replace` + `.bak` 备份），写入失败同样阻断全部买入；
3. **缺失 `signal_date` / `data_health` 强制拒单（中）**：`check_allocation_freshness` 已改为 fail-closed，缺 `signal_date`、日期非法、或缺少合法 `data_health`（`core_total <= 0`、`benchmarks_fresh is not True`、`healthy is not True`）一律拒单。

---

## 三、修复后可复现验证结果（全套原始输出）

### 1. 单元测试套件（24/24 通过）
```powershell
$env:PYTHONPATH="src"; E:\s\p\python.exe -m unittest discover -s tests -v
# 输出：Ran 24 tests in 0.213s — OK
```

### 2. 入库独立审计脚本（`research/audit/run_independent_audit.py`）
```text
OHLC anomalies: 0 | Snapshot SHA256 manifest verified: True (mismatches=[])
Static Scan: negative_shift=0, centered_rolling=0, bfill=0, ffill=0, naive_today_now=0, len_df_in_rolling=0

[AUDIT 3] DYNAMIC TRUNCATION & FUTURE PERTURBATION TESTS (6 CHECKPOINTS)
CP=2021-11-15 | PanelDiff(Trunc=0.00e+00, Pert=0.00e+00) | BT_Trunc=True BT_Pert=True | ProdScore=True | Ret=+54.0% Trades=108 Stops=7
CP=2022-06-15 | PanelDiff(Trunc=0.00e+00, Pert=0.00e+00) | BT_Trunc=True BT_Pert=True | ProdScore=True | Ret=+21.3% Trades=226 Stops=9
CP=2023-03-15 | PanelDiff(Trunc=0.00e+00, Pert=0.00e+00) | BT_Trunc=True BT_Pert=True | ProdScore=True | Ret=+23.2% Trades=346 Stops=15
CP=2024-07-15 | PanelDiff(Trunc=0.00e+00, Pert=0.00e+00) | BT_Trunc=True BT_Pert=True | ProdScore=True | Ret=+248.8% Trades=483 Stops=23
CP=2025-04-15 | PanelDiff(Trunc=0.00e+00, Pert=0.00e+00) | BT_Trunc=True BT_Pert=True | ProdScore=True | Ret=+617.5% Trades=600 Stops=36
CP=2026-06-15 | PanelDiff(Trunc=0.00e+00, Pert=0.00e+00) | BT_Trunc=True BT_Pert=True | ProdScore=True | Ret=+629.1% Trades=702 Stops=46

[AUDIT 4] WALK-FORWARD FOLD1 ISOLATION (Full Panel vs Truncated <= 2023-12-29)
  5/5 candidate parameter sets Match=True (Calmar / Ret / MaxDD bit-exact)
```

### 3. 冻结纯净快照上的全量实验与 Walk-Forward OOS 复算（`2021-01-04 ~ 2026-12-04`，双边 15bp）
- **核心对照（44 只核心池，含静态池幸存者偏差）**：
  - `LiveAligned_v2.2.0 + Stop18%`（14 自然日 + 每日 MA200/状态降级退出 + `rebalance_tol=2%` + `-30%` 熔断）：CAGR **`+39.7%`**、MaxDD **`-30.2%`**、Sharpe **`1.38`**、Calmar **`1.32`**、2022 熊市 **`-17.4%`**、滚动 12 月胜率 **`68.2%`**。
- **严格 Expanding-Window Walk-Forward 3 折 OOS（2024 / 2025 / 2026 YTD）**：
  - **Pool A（44 核心池，含幸存者偏差）**：2024 `+234.1%`（DD `-13.2%`）、2025 `-16.2%`（DD `-31.6%`）、2026 YTD `+18.2%`（DD `-22.3%`）→ 3 年复利 OOS **`+230.9%`**（SPY `+59.2%`、QQQ `+65.5%`）。
  - **Pool B（30 成熟大盘对照组，剔除后期 IPO 与 2024 极端主题小盘）**：2024 **`+39.6%`**（DD `-16.4%`）、2025 **`+18.6%`**（DD `-23.4%`）、2026 YTD **`+45.5%`**（DD `-21.6%`）→ 3 年复利 OOS **`+140.9%`**（SPY `+59.2%`、QQQ `+65.5%`），最差单折回撤 **`-23.4%`**。

---

## 四、无法通过工程手段消除的客观边界（未解决风险）

1. **静态选股池幸存者偏差与退市股缺失（Critical）**：44 只核心池（乃至 30 只 Pool B）均基于当下已知存续标的构建，缺乏 CRSP/Compustat 退市股与 Point-in-Time 历史成分数据。
2. **因子权重全样本消融残留（Low–Medium）**：核心因子权重（`40/25/18/7/10`）源自全样本消融实验，Walk-Forward 仅对 5 组风控/滞回参数做 3 折盲测。
3. **生产 `full_market` 漏斗与盘中实时止损未经历史回测覆盖（High）**：需通过长期（3–6 个月以上）模拟盘前瞻运行积累真实样本验证。

---

## 五、分维度最终审查结论

| 审查维度 | 最终结论 | 依据说明 |
|---|---|---|
| **1. 前视偏差（Look-ahead Bias）审查** | **`PASS`** | 静态扫描（`shift(-)=0`, `bfill=0`, `center=0`, `len_df_in_rolling=0`）、6 检查点截断与未来随机扰动（`PanelDiff = 0.00e+00`）、T 日收盘→T+1 开盘成交与止损顺序、Walk-Forward 截断隔离（5/5 `Match=True`）及美东 `16:05 ET` 未收盘 K 线门禁均已通过实测验证。 |
| **2. 回测可信度与生产一致性审查** | **`CONDITIONAL PASS`** | `2022/2023` 前复权与成交量断层、`WMT` 截断、时区混用、回测与实盘 `prev_reg`/`rebalance_tol`/`dd_halt` 背离均已修复并由入库脚本与 SHA256 快照闭环验证；但仍存在**静态选池幸存者偏差、退市股缺失、`full_market` 漏斗无历史回测以及模拟盘仅 3 个交易日样本**等客观限制，**不可将历史回测等同于已验证的实盘表现或未来收益保证**。 |
