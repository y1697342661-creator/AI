"""Three-Strategy Forward Shadow Paper Trading Arena (Zero Broker Dependency).

Runs 3 completely independent virtual $100,000 portfolios side-by-side on real daily US market bars
with ZERO Alpaca API calls and ZERO lookahead:
  1. `v22_biweekly`       : Baseline v2.2.0 (14-day biweekly pure stock selection + DVol21)
  2. `route2_monthly_mdv` : Route 2 (28-day monthly pure stock selection + max(DVol21, DVol60))
  3. `route1b_core_sat`   : Route 1B (Core-Satellite: 50% QQQ bull core + 30% satellite + 28-day + max(DVol21, DVol60))

Execution realism:
  - Signals generated strictly on T-day completed Close.
  - Pending orders fill at T+1 real Open with 15bp (0.15%) per-side slippage/commission.
  - Zero leverage hard cap; 2% rebalance tolerance; -18% catastrophic trailing stop on individual stocks.
  - Idempotent per `signal_date` (re-running on the same trading date is a safe no-op).
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

_SRC = Path(__file__).resolve().parents[2]
if str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))

from mu_quant.config import ROOT
from mu_quant.logs.logger import get_logger
from mu_quant.screener.engine import (
    SCREENER_RAW_DIR,
    _pct_ranks,
    _utc_now_iso,
    load_or_refresh_stock,
    load_screener_config,
)

log = get_logger("mu_quant.shadow_arena")

ARENA_DIR = ROOT / "data" / "arena"
ARENA_STATE_FILE = ARENA_DIR / "arena_state.json"
ARENA_EQUITY_FILE = ARENA_DIR / "arena_equity_curve.csv"
ARENA_TRADES_FILE = ARENA_DIR / "arena_trades.csv"
ARENA_DIR.mkdir(parents=True, exist_ok=True)

INITIAL_CASH = 100_000.0
COST_RATE = 0.0015
REBALANCE_TOL = 0.02
CATASTROPHIC_STOP_PCT = 0.18
_SEV = {"BULL_OFFENSE": 0, "NEUTRAL_BALANCE": 1, "BEAR_DEFENSE": 2}

STRATEGIES: dict[str, dict[str, Any]] = {
    "v22_biweekly": {
        "name": "现役 v2.2.0 (双周纯选股)",
        "short": "现役 v2.2.0",
        "desc": "14天双周调仓 · DVol21限仓 · 进攻3只+防守3只",
        "cadence_days": 14,
        "use_max_dvol": False,
        "core_qqq": {"BULL_OFFENSE": 0.00, "NEUTRAL_BALANCE": 0.00, "BEAR_DEFENSE": 0.00},
        "sat_off":  {"BULL_OFFENSE": 0.80, "NEUTRAL_BALANCE": 0.45, "BEAR_DEFENSE": 0.15},
        "defense":  {"BULL_OFFENSE": 0.20, "NEUTRAL_BALANCE": 0.45, "BEAR_DEFENSE": 0.65},
        "cash_fl":  {"BULL_OFFENSE": 0.00, "NEUTRAL_BALANCE": 0.10, "BEAR_DEFENSE": 0.20},
    },
    "route2_monthly_mdv": {
        "name": "路线 2 (月度纯选股 + MaxDVol)",
        "short": "路线 2 · 月度MaxDV",
        "desc": "28天月度降频减磨 · max(DVol21,DVol60) · 20年盲测跑赢QQQ",
        "cadence_days": 28,
        "use_max_dvol": True,
        "core_qqq": {"BULL_OFFENSE": 0.00, "NEUTRAL_BALANCE": 0.00, "BEAR_DEFENSE": 0.00},
        "sat_off":  {"BULL_OFFENSE": 0.80, "NEUTRAL_BALANCE": 0.45, "BEAR_DEFENSE": 0.15},
        "defense":  {"BULL_OFFENSE": 0.20, "NEUTRAL_BALANCE": 0.45, "BEAR_DEFENSE": 0.65},
        "cash_fl":  {"BULL_OFFENSE": 0.00, "NEUTRAL_BALANCE": 0.10, "BEAR_DEFENSE": 0.20},
    },
    "route1b_core_sat": {
        "name": "路线 1B (核心QQQ + 卫星月度)",
        "short": "路线 1B · 核心卫星",
        "desc": "牛市50%QQQ底仓+30%龙头卫星 · 28天月度 · 极低回撤王",
        "cadence_days": 28,
        "use_max_dvol": True,
        "core_qqq": {"BULL_OFFENSE": 0.50, "NEUTRAL_BALANCE": 0.25, "BEAR_DEFENSE": 0.00},
        "sat_off":  {"BULL_OFFENSE": 0.30, "NEUTRAL_BALANCE": 0.20, "BEAR_DEFENSE": 0.15},
        "defense":  {"BULL_OFFENSE": 0.20, "NEUTRAL_BALANCE": 0.45, "BEAR_DEFENSE": 0.65},
        "cash_fl":  {"BULL_OFFENSE": 0.00, "NEUTRAL_BALANCE": 0.10, "BEAR_DEFENSE": 0.20},
    },
}


def _default_account(strat_id: str) -> dict[str, Any]:
    return {
        "strategy_id": strat_id,
        "name": STRATEGIES[strat_id]["name"],
        "cash": INITIAL_CASH,
        "equity": INITIAL_CASH,
        "peak_equity": INITIAL_CASH,
        "max_dd_pct": 0.0,
        "shares": {},          # sym -> float qty
        "avg_cost": {},        # sym -> float avg fill price
        "high_px": {},         # sym -> float post-entry high close
        "stop_px": {},         # sym -> float -18% trailing stop
        "pending_tw": None,    # target weights generated on T-close, to fill at T+1 Open
        "pending_reason": "",
        "spy_above_ma200": None,
        "qqq_above_ma200": None,
        "prev_regime": "",
        "last_rebalance_date": "",
        "last_action": "INIT",
        "last_reason": "INITIALIZED",
        "trades_count": 0,
        "total_cost_usd": 0.0,
    }


def _load_state() -> dict[str, Any]:
    if ARENA_STATE_FILE.exists():
        try:
            obj = json.loads(ARENA_STATE_FILE.read_text(encoding="utf-8-sig"))
            if isinstance(obj, dict) and "accounts" in obj:
                for sid in STRATEGIES:
                    obj["accounts"].setdefault(sid, _default_account(sid))
                return obj
        except Exception:
            log.exception("Failed to read arena_state.json; re-initializing.")
    return {
        "started_at": "",
        "last_date": "",
        "updated_at": _utc_now_iso(),
        "benchmarks": {"SPY_base": None, "QQQ_base": None, "SPY_equity": INITIAL_CASH, "QQQ_equity": INITIAL_CASH},
        "accounts": {sid: _default_account(sid) for sid in STRATEGIES},
    }


def _save_state(state: dict[str, Any]) -> None:
    tmp = ARENA_STATE_FILE.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(state, ensure_ascii=False, indent=2), encoding="utf-8")
    tmp.replace(ARENA_STATE_FILE)


def _compute_snapshot_features(cfg: dict[str, Any], refresh: bool = False) -> tuple[str, dict[str, dict[str, Any]]]:
    """Compute strictly causal T-day close indicators (including DVol60) for all 44 core symbols concurrently."""
    feats: dict[str, dict[str, Any]] = {}

    def _load_one(item: dict[str, Any]) -> tuple[dict[str, Any], pd.DataFrame | None]:
        try:
            df = load_or_refresh_stock(item, refresh=refresh)
            return item, df
        except Exception as exc:
            log.warning("Arena skipped %s: %s", item["symbol"], exc)
            return item, None

    loaded: list[tuple[dict[str, Any], pd.DataFrame]] = []
    if refresh:
        with ThreadPoolExecutor(max_workers=10) as pool:
            futs = [pool.submit(_load_one, it) for it in cfg["universe"]]
            for f in as_completed(futs):
                it, df = f.result()
                if df is not None and not df.empty and len(df) >= 65:
                    loaded.append((it, df))
    else:
        for it in cfg["universe"]:
            _, df = _load_one(it)
            if df is not None and not df.empty and len(df) >= 65:
                loaded.append((it, df))

    for item, df in loaded:
        sym = item["symbol"].upper()
        close = df["Close"]
        ret = close.pct_change()
        sma20 = close.rolling(20, min_periods=20).mean().iloc[-1]
        sma50 = close.rolling(50, min_periods=50).mean().iloc[-1]
        min_ma200 = 120 if item.get("role") == "defense" else 200
        sma200 = close.rolling(200, min_periods=min_ma200).mean().iloc[-1]
        mom20 = float(close.iloc[-1] / close.iloc[-21] - 1.0) if len(close) >= 21 else None
        mom60 = float(close.iloc[-1] / close.iloc[-61] - 1.0) if len(close) >= 61 else None

        neg_sq = np.where(ret < 0.0, ret ** 2, 0.0)
        ns = pd.Series(neg_sq, index=df.index)
        dv21 = ns.rolling(21, min_periods=21).mean().iloc[-1]
        dv60 = ns.rolling(60, min_periods=60).mean().iloc[-1]
        dvol21 = float(np.sqrt(dv21 * 252.0)) if pd.notna(dv21) else None
        dvol60 = float(np.sqrt(dv60 * 252.0)) if pd.notna(dv60) else dvol21

        h52 = df["High"].rolling(252, min_periods=20).max().iloc[-1]
        c_val = float(close.iloc[-1])
        o_val = float(df["Open"].iloc[-1])
        dd52w = float(c_val / float(h52) - 1.0) if pd.notna(h52) and float(h52) > 0 else None

        feats[sym] = {
            "symbol": sym,
            "role": item.get("role", "offense"),
            "sector": item.get("sector", "其他"),
            "date": str(df.index[-1].date()),
            "open": o_val,
            "close": c_val,
            "sma20": float(sma20) if pd.notna(sma20) else None,
            "sma50": float(sma50) if pd.notna(sma50) else None,
            "sma200": float(sma200) if pd.notna(sma200) else None,
            "above_ma200": bool(pd.notna(sma200) and c_val > float(sma200)),
            "above_ma50": bool(pd.notna(sma50) and c_val > float(sma50)),
            "bull_aligned": bool(
                pd.notna(sma20) and pd.notna(sma50) and pd.notna(sma200)
                and c_val > float(sma20) > float(sma50) > float(sma200)
            ),
            "mom20": mom20,
            "mom60": mom60,
            "dvol21": dvol21,
            "dvol60": dvol60,
            "dd52w": dd52w,
        }
    sig_date = max((v["date"] for v in feats.values()), default="")
    qqq_m60 = (feats.get("QQQ") or {}).get("mom60") or 0.0
    for r in feats.values():
        r["rs60"] = (r["mom60"] - qqq_m60) if r["mom60"] is not None else None
    return sig_date, feats


def _eval_regime_for_account(acct: dict[str, Any], feats: dict[str, dict[str, Any]]) -> tuple[str, bool, bool, float]:
    spy = feats.get("SPY")
    qqq = feats.get("QQQ")
    off_rows = [r for r in feats.values() if r["role"] == "offense"]
    breadth = sum(1 for r in off_rows if r["above_ma200"]) / max(1, len(off_rows))
    band = 0.015

    def _hyst(row: dict[str, Any] | None, prev_st: Any) -> bool:
        if not row or row["sma200"] is None:
            return False
        c, ma = row["close"], row["sma200"]
        if prev_st is None:
            return c > ma
        return (not (c < ma * (1.0 - band))) if bool(prev_st) else (c > ma * (1.0 + band))

    spy_up = _hyst(spy, acct.get("spy_above_ma200"))
    qqq_up = _hyst(qqq, acct.get("qqq_above_ma200"))
    if spy_up and qqq_up and breadth >= 0.50:
        reg = "BULL_OFFENSE"
    elif (not spy_up and not qqq_up) or breadth < 0.25:
        reg = "BEAR_DEFENSE"
    else:
        reg = "NEUTRAL_BALANCE"
    return reg, spy_up, qqq_up, breadth


def _step_one_account(
    sid: str,
    acct: dict[str, Any],
    sig_date: str,
    feats: dict[str, dict[str, Any]],
) -> list[dict[str, Any]]:
    scfg = STRATEGIES[sid]
    trades_log: list[dict[str, Any]] = []
    shares: dict[str, float] = {k: float(v) for k, v in acct["shares"].items() if float(v) > 1e-6}
    avg_cost: dict[str, float] = {k: float(v) for k, v in acct.get("avg_cost", {}).items()}
    high_px: dict[str, float] = {k: float(v) for k, v in acct.get("high_px", {}).items()}
    stop_px: dict[str, float] = {k: float(v) for k, v in acct.get("stop_px", {}).items()}
    cash = float(acct["cash"])

    # 1) Execute pending orders from previous trading day at TODAY's Open (strict T-1 -> T Open)
    pending_tw = acct.get("pending_tw")
    if isinstance(pending_tw, dict):
        port_open = cash + sum(
            sh * (feats[s]["open"] if s in feats else avg_cost.get(s, 0.0))
            for s, sh in shares.items()
        )
        # Sells first (also fallback to local raw CSV open price if a legacy held symbol was retired from universe)
        for sym in sorted(set(shares) | set(pending_tw)):
            if sym in feats:
                px = feats[sym]["open"]
            else:
                p_csv = SCREENER_RAW_DIR / f"{sym}.csv"
                px = 0.0
                if p_csv.exists():
                    try:
                        df_leg = pd.read_csv(p_csv)
                        if not df_leg.empty:
                            px = float(df_leg["Open"].iloc[-1])
                    except Exception:
                        px = 0.0
                if px <= 0:
                    px = avg_cost.get(sym, 0.0)
            if px <= 0:
                continue
            tw_s = float(pending_tw.get(sym, 0.0))
            cw_s = (shares.get(sym, 0.0) * px) / max(port_open, 1e-6)
            if tw_s > 0.0 and (cw_s - tw_s) < REBALANCE_TOL:
                continue
            dv = port_open * tw_s - shares.get(sym, 0.0) * px
            if dv < -15.0 and shares.get(sym, 0.0) > 0:
                sh_s = min(shares[sym], -dv / px)
                gross = sh_s * px
                fee = gross * COST_RATE
                cash += gross - fee
                shares[sym] = shares[sym] - sh_s
                acct["trades_count"] = int(acct.get("trades_count", 0)) + 1
                acct["total_cost_usd"] = round(float(acct.get("total_cost_usd", 0.0)) + fee, 2)
                trades_log.append({
                    "date": sig_date, "recorded_at": _utc_now_iso(), "strategy_id": sid,
                    "symbol": sym, "side": "SELL", "fill_price": round(px, 3),
                    "qty": round(sh_s, 4), "notional_usd": round(gross, 2), "cost_usd": round(fee, 2),
                    "reason": acct.get("pending_reason", ""),
                })
                if shares[sym] < 1e-6:
                    shares.pop(sym, None)
                    avg_cost.pop(sym, None)
                    high_px.pop(sym, None)
                    stop_px.pop(sym, None)

        # Buys second (cash only, zero leverage)
        for sym in sorted(pending_tw.keys(), key=lambda x: pending_tw[x], reverse=True):
            if sym not in feats:
                continue
            px = feats[sym]["open"]
            if px <= 0:
                continue
            tw_s = float(pending_tw.get(sym, 0.0))
            cw_s = (shares.get(sym, 0.0) * px) / max(port_open, 1e-6)
            if (tw_s - cw_s) < REBALANCE_TOL:
                continue
            dv = port_open * tw_s - shares.get(sym, 0.0) * px
            if dv > 15.0:
                spend = min(dv, cash / (1.0 + COST_RATE))
                if spend > 15.0:
                    fee = spend * COST_RATE
                    buy_sh = spend / px
                    old_sh = shares.get(sym, 0.0)
                    new_sh = old_sh + buy_sh
                    avg_cost[sym] = ((old_sh * avg_cost.get(sym, px)) + spend) / max(new_sh, 1e-9)
                    shares[sym] = new_sh
                    cash -= (spend + fee)
                    if sym != "QQQ" and sym not in high_px:
                        high_px[sym] = px
                        stop_px[sym] = px * (1.0 - CATASTROPHIC_STOP_PCT)
                    acct["trades_count"] = int(acct.get("trades_count", 0)) + 1
                    acct["total_cost_usd"] = round(float(acct.get("total_cost_usd", 0.0)) + fee, 2)
                    trades_log.append({
                        "date": sig_date, "recorded_at": _utc_now_iso(), "strategy_id": sid,
                        "symbol": sym, "side": "BUY", "fill_price": round(px, 3),
                        "qty": round(buy_sh, 4), "notional_usd": round(spend, 2), "cost_usd": round(fee, 2),
                        "reason": acct.get("pending_reason", ""),
                    })
        acct["pending_tw"] = None
        acct["pending_reason"] = ""

    # 2) Mark-to-market at TODAY's Close + check -18% catastrophic trailing stop (excluding core QQQ)
    equity = cash
    stopped_today: set[str] = set()
    for sym, sh in shares.items():
        px = feats[sym]["close"] if sym in feats else avg_cost.get(sym, 0.0)
        equity += sh * px
        if sym == "QQQ":
            continue
        high_px[sym] = max(high_px.get(sym, px), px)
        stop_px[sym] = max(stop_px.get(sym, 0.0), high_px[sym] * (1.0 - CATASTROPHIC_STOP_PCT))
        if px < stop_px[sym]:
            stopped_today.add(sym)

    peak_eq = max(float(acct.get("peak_equity", INITIAL_CASH)), equity, INITIAL_CASH)
    cur_dd = max(0.0, 1.0 - equity / peak_eq) if peak_eq > 0 else 0.0
    acct["max_dd_pct"] = round(min(float(acct.get("max_dd_pct", 0.0)), -cur_dd * 100.0), 2)

    # 3) Evaluate macro regime & rebalance trigger at TODAY's Close
    cur_reg, spy_up, qqq_up, _breadth = _eval_regime_for_account(acct, feats)
    prev_reg = str(acct.get("prev_regime") or "")
    reg_downgraded = bool(prev_reg in _SEV and _SEV[cur_reg] > _SEV[prev_reg])
    ma200_broken = [s for s in shares if s != "QQQ" and s in feats and not feats[s]["above_ma200"]]
    retired_holdings = [s for s in shares if s != "QQQ" and s not in feats]

    last_rb = str(acct.get("last_rebalance_date") or "")
    cadence = int(scfg["cadence_days"])
    days_elapsed = cadence
    if last_rb:
        try:
            days_elapsed = max(0, (dt.date.fromisoformat(sig_date) - dt.date.fromisoformat(last_rb)).days)
        except ValueError:
            days_elapsed = cadence

    is_initial = (not last_rb)
    is_rebal = is_initial or (days_elapsed >= cadence) or reg_downgraded or bool(ma200_broken) or bool(retired_holdings)

    if is_rebal:
        reason = (
            "INITIAL_ENTRY" if is_initial else
            f"CONFIG_DEFENSE_UPGRADE({','.join(retired_holdings)})" if retired_holdings else
            f"EMERGENCY_REGIME_DOWNGRADE({prev_reg}->{cur_reg})" if reg_downgraded else
            f"EMERGENCY_MA200_STOP({','.join(ma200_broken)})" if ma200_broken else
            f"SCHEDULED_{cadence}D"
        )
        # Build target_weights for next trading day's Open
        valid_rows = [r for r in feats.values() if r["mom60"] is not None and r["dvol21"] is not None]
        eff_dv = {
            r["symbol"]: (max(r["dvol21"], r["dvol60"] or r["dvol21"]) if scfg["use_max_dvol"] else r["dvol21"])
            for r in valid_rows
        }
        ram_vals = [r["mom60"] / max(eff_dv[r["symbol"]], 0.15) for r in valid_rows]
        r_ram = dict(zip([r["symbol"] for r in valid_rows], _pct_ranks(ram_vals)))
        r_rs = dict(zip([r["symbol"] for r in valid_rows], _pct_ranks([r["rs60"] for r in valid_rows])))
        r_m20 = dict(zip([r["symbol"] for r in valid_rows], _pct_ranks([r["mom20"] for r in valid_rows])))
        r_dd = dict(zip([r["symbol"] for r in valid_rows], _pct_ranks([r["dd52w"] for r in valid_rows])))
        r_lv = dict(zip([r["symbol"] for r in valid_rows], _pct_ranks([-eff_dv[r["symbol"]] for r in valid_rows])))

        scale = 1.0 if cur_dd <= 0.15 else max(0.40, 1.0 - min(1.0, (cur_dd - 0.15) / 0.10) * 0.60)
        qb = float(scfg["core_qqq"][cur_reg])
        ob = float(scfg["sat_off"][cur_reg])
        db = float(scfg["defense"][cur_reg])
        cf = float(scfg["cash_fl"][cur_reg])

        # Pick top 3 offense (sector cap 2, +5pt incumbent buffer)
        off_scored = []
        for r in valid_rows:
            s = r["symbol"]
            if r["role"] != "offense" or s in stopped_today or not r["above_ma200"]:
                continue
            if r["mom60"] <= 0.0 or (r["rs60"] is None or r["rs60"] <= 0.0):
                continue
            al = 1.0 if r["bull_aligned"] else (0.5 if r["above_ma50"] else 0.0)
            sc = 40 * r_ram[s] + 25 * r_rs[s] + 18 * r_m20[s] + 7 * r_dd[s] + 10 * al + (5.0 if s in shares else 0.0)
            off_scored.append((sc, s, r["sector"]))
        off_scored.sort(reverse=True)
        po, scnt = [], {}
        for _, s, sec in off_scored:
            if scnt.get(sec, 0) >= 2:
                continue
            po.append(s)
            scnt[sec] = scnt.get(sec, 0) + 1
            if len(po) >= 3:
                break

        # Pick top 3 defense (+5pt incumbent buffer)
        def_scored = []
        for r in valid_rows:
            s = r["symbol"]
            if r["role"] != "defense" or s in stopped_today or not r["above_ma200"]:
                continue
            al = 1.0 if r["bull_aligned"] else (0.5 if r["above_ma50"] else 0.0)
            sc = 35 * r_ram[s] + 25 * r_lv[s] + 20 * r_rs[s] + 10 * r_dd[s] + 10 * al + (5.0 if s in shares else 0.0)
            def_scored.append((sc, s))
        def_scored.sort(reverse=True)
        pd_ = [s for _, s in def_scored[:3]]

        tw: dict[str, float] = {}
        if qb > 0.0:
            tw["QQQ"] = round(qb * scale, 4)
        if po and ob > 0.0:
            for s in po:
                dcap = float(np.clip(0.55 / max(eff_dv[s], 0.10), 0.0, 1.0))
                tw[s] = round(min(0.35, (ob / len(po)) * max(0.35, dcap)) * scale, 4)
        if pd_ and db > 0.0:
            for s in pd_:
                dcap = float(np.clip(0.55 / max(eff_dv[s], 0.10), 0.0, 1.0))
                tw[s] = round(min(0.35, (db / len(pd_)) * max(0.60, dcap)) * scale, 4)
        mt = max(0.0, 1.0 - cf)
        s_tw = sum(tw.values())
        if s_tw > mt and s_tw > 0:
            tw = {k: round(v * mt / s_tw, 4) for k, v in tw.items()}

        acct["pending_tw"] = tw
        acct["pending_reason"] = reason
        acct["last_rebalance_date"] = sig_date
        acct["last_action"] = "REBALANCE_QUEUED"
        acct["last_reason"] = reason
    elif stopped_today:
        cur_tw = {
            s: round((sh * feats[s]["close"]) / max(equity, 1e-6), 4)
            for s, sh in shares.items() if s not in stopped_today and s in feats
        }
        acct["pending_tw"] = cur_tw
        acct["pending_reason"] = f"STOP18({','.join(sorted(stopped_today))})"
        acct["last_action"] = "STOP18_QUEUED"
        acct["last_reason"] = acct["pending_reason"]
    else:
        rem = max(1, cadence - days_elapsed)
        acct["last_action"] = "HOLD"
        acct["last_reason"] = f"HOLD ({rem}d to next {cadence}d rebalance)"

    acct["cash"] = round(cash, 2)
    acct["equity"] = round(equity, 2)
    acct["peak_equity"] = round(peak_eq, 2)
    acct["shares"] = {k: round(v, 6) for k, v in shares.items()}
    acct["avg_cost"] = {k: round(v, 3) for k, v in avg_cost.items()}
    acct["high_px"] = {k: round(v, 3) for k, v in high_px.items()}
    acct["stop_px"] = {k: round(v, 3) for k, v in stop_px.items()}
    acct["spy_above_ma200"] = spy_up
    acct["qqq_above_ma200"] = qqq_up
    acct["prev_regime"] = cur_reg
    return trades_log


def step_arena(refresh: bool = False) -> dict[str, Any]:
    """Advance all 3 virtual strategy accounts by 1 trading day (idempotent on same signal_date)."""
    cfg = load_screener_config()
    sig_date, feats = _compute_snapshot_features(cfg, refresh=refresh)
    if not sig_date or "SPY" not in feats or "QQQ" not in feats:
        return {"ok": False, "error": "Missing SPY/QQQ close data"}

    state = _load_state()
    if state.get("last_date") == sig_date:
        return {"ok": True, "skipped": True, "reason": f"already_processed({sig_date})", "state": state}

    if not state.get("started_at"):
        state["started_at"] = sig_date

    # Update SPY / QQQ virtual buy-and-hold benchmarks from arena start date
    bm = state["benchmarks"]
    spy_c = feats["SPY"]["close"]
    qqq_c = feats["QQQ"]["close"]
    if bm.get("SPY_base") is None:
        bm["SPY_base"] = spy_c
        bm["QQQ_base"] = qqq_c
    bm["SPY_equity"] = round(INITIAL_CASH * (spy_c / float(bm["SPY_base"])), 2)
    bm["QQQ_equity"] = round(INITIAL_CASH * (qqq_c / float(bm["QQQ_base"])), 2)

    all_trades: list[dict[str, Any]] = []
    for sid in STRATEGIES:
        all_trades.extend(_step_one_account(sid, state["accounts"][sid], sig_date, feats))

    state["last_date"] = sig_date
    state["updated_at"] = _utc_now_iso()
    _save_state(state)

    # Append equity curve row
    eq_row = {
        "date": sig_date,
        "v22_biweekly": state["accounts"]["v22_biweekly"]["equity"],
        "route2_monthly_mdv": state["accounts"]["route2_monthly_mdv"]["equity"],
        "route1b_core_sat": state["accounts"]["route1b_core_sat"]["equity"],
        "SPY": bm["SPY_equity"],
        "QQQ": bm["QQQ_equity"],
    }
    if ARENA_EQUITY_FILE.exists():
        df_eq = pd.read_csv(ARENA_EQUITY_FILE, encoding="utf-8-sig")
        df_eq = df_eq[df_eq["date"].astype(str) != sig_date]
        df_eq = pd.concat([df_eq, pd.DataFrame([eq_row])], ignore_index=True)
    else:
        df_eq = pd.DataFrame([eq_row])
    df_eq.sort_values("date").to_csv(ARENA_EQUITY_FILE, index=False, encoding="utf-8-sig")

    if all_trades:
        df_tr = pd.read_csv(ARENA_TRADES_FILE, encoding="utf-8-sig") if ARENA_TRADES_FILE.exists() else pd.DataFrame()
        pd.concat([df_tr, pd.DataFrame(all_trades)], ignore_index=True).to_csv(
            ARENA_TRADES_FILE, index=False, encoding="utf-8-sig"
        )

    return {"ok": True, "skipped": False, "signal_date": sig_date, "trades_executed": len(all_trades), "state": state}


def load_arena_view() -> dict[str, Any]:
    """Read-only dashboard view for the 3-strategy forward comparison arena."""
    state = _load_state()
    curve: list[dict[str, Any]] = []
    if ARENA_EQUITY_FILE.exists():
        try:
            curve = pd.read_csv(ARENA_EQUITY_FILE, encoding="utf-8-sig").to_dict(orient="records")
        except Exception:
            curve = []
    trades: list[dict[str, Any]] = []
    if ARENA_TRADES_FILE.exists():
        try:
            trades = pd.read_csv(ARENA_TRADES_FILE, encoding="utf-8-sig").tail(300).iloc[::-1].to_dict(orient="records")
        except Exception:
            trades = []

    # Attach latest close prices for position valuation display
    latest_px: dict[str, float] = {}
    for p in SCREENER_RAW_DIR.glob("*.csv"):
        try:
            df = pd.read_csv(p, usecols=["Close"])
            if not df.empty:
                latest_px[p.stem.upper()] = float(df["Close"].iloc[-1])
        except Exception:
            pass

    cards = []
    for sid, meta in STRATEGIES.items():
        a = state["accounts"][sid]
        eq = float(a.get("equity", INITIAL_CASH))
        ret_pct = (eq / INITIAL_CASH - 1.0) * 100.0
        pos_rows = []
        for sym, sh in (a.get("shares") or {}).items():
            px = latest_px.get(sym, float((a.get("avg_cost") or {}).get(sym, 0.0)))
            mv = float(sh) * px
            ac = float((a.get("avg_cost") or {}).get(sym, px))
            pos_rows.append({
                "symbol": sym,
                "qty": round(float(sh), 3),
                "avg_cost": round(ac, 2),
                "last_price": round(px, 2),
                "market_value": round(mv, 2),
                "weight_pct": round(mv / max(eq, 1e-6) * 100.0, 1),
                "pl_pct": round((px / ac - 1.0) * 100.0, 2) if ac > 0 else 0.0,
            })
        pos_rows.sort(key=lambda x: x["market_value"], reverse=True)
        cards.append({
            "strategy_id": sid,
            "name": meta["name"],
            "short": meta["short"],
            "desc": meta["desc"],
            "equity": round(eq, 2),
            "cash": round(float(a.get("cash", INITIAL_CASH)), 2),
            "total_return_pct": round(ret_pct, 2),
            "max_dd_pct": round(float(a.get("max_dd_pct", 0.0)), 2),
            "regime": a.get("prev_regime", ""),
            "last_action": a.get("last_action", ""),
            "last_reason": a.get("last_reason", ""),
            "pending_tw": a.get("pending_tw"),
            "trades_count": int(a.get("trades_count", 0)),
            "total_cost_usd": round(float(a.get("total_cost_usd", 0.0)), 2),
            "positions": pos_rows,
        })

    return {
        "ok": True,
        "started_at": state.get("started_at", ""),
        "last_date": state.get("last_date", ""),
        "updated_at": state.get("updated_at", ""),
        "initial_cash": INITIAL_CASH,
        "benchmarks": state.get("benchmarks", {}),
        "strategies": cards,
        "equity_curve": curve,
        "trades": trades,
    }


def load_arena_strategy_detail(strategy_id: str) -> dict[str, Any]:
    """Rich interactive detail payload for one arena strategy (like /screener + /trading combined)."""
    if strategy_id not in STRATEGIES:
        return {"ok": False, "error": f"Unknown strategy_id: {strategy_id}"}

    scfg = STRATEGIES[strategy_id]
    state = _load_state()
    acct = state["accounts"][strategy_id]
    cfg = load_screener_config()
    sig_date, feats = _compute_snapshot_features(cfg, refresh=False)
    cur_reg, spy_up, qqq_up, breadth = _eval_regime_for_account(acct, feats)

    # Compute strategy-specific factor rankings (DVol21 vs max(DVol21, DVol60))
    valid_rows = [r for r in feats.values() if r["mom60"] is not None and r["dvol21"] is not None]
    eff_dv = {
        r["symbol"]: (max(r["dvol21"], r["dvol60"] or r["dvol21"]) if scfg["use_max_dvol"] else r["dvol21"])
        for r in valid_rows
    }
    ram_vals = [r["mom60"] / max(eff_dv[r["symbol"]], 0.15) for r in valid_rows]
    r_ram = dict(zip([r["symbol"] for r in valid_rows], _pct_ranks(ram_vals)))
    r_rs = dict(zip([r["symbol"] for r in valid_rows], _pct_ranks([r["rs60"] for r in valid_rows])))
    r_m20 = dict(zip([r["symbol"] for r in valid_rows], _pct_ranks([r["mom20"] for r in valid_rows])))
    r_dd = dict(zip([r["symbol"] for r in valid_rows], _pct_ranks([r["dd52w"] for r in valid_rows])))
    r_lv = dict(zip([r["symbol"] for r in valid_rows], _pct_ranks([-eff_dv[r["symbol"]] for r in valid_rows])))

    shares_map = {k: float(v) for k, v in (acct.get("shares") or {}).items() if float(v) > 1e-6}
    pending_tw = acct.get("pending_tw") or {}
    theme_map = {x["symbol"].upper(): x.get("theme", "") for x in cfg["universe"]}

    # Load 60-day sparklines for quick interactive inspection
    spark_map: dict[str, dict[str, Any]] = {}
    for item in cfg["universe"]:
        sym = item["symbol"].upper()
        p = SCREENER_RAW_DIR / f"{sym}.csv"
        if not p.exists():
            continue
        try:
            df = pd.read_csv(p, parse_dates=["Date"]).set_index("Date").sort_index()
            for col in ("Open", "High", "Low", "Close", "Volume"):
                df[col] = pd.to_numeric(df[col], errors="coerce")
            df = df.dropna(subset=["Open", "High", "Low", "Close"])
            c = df["Close"]
            ma20 = c.rolling(20, min_periods=20).mean()
            ma50 = c.rolling(50, min_periods=50).mean()
            t = df.tail(60)
            spark_map[sym] = {
                "dates": [str(d.date()) for d in t.index],
                "open": [round(float(x), 2) for x in t["Open"]],
                "high": [round(float(x), 2) for x in t["High"]],
                "low": [round(float(x), 2) for x in t["Low"]],
                "close": [round(float(x), 2) for x in t["Close"]],
                "ma20": [None if pd.isna(x) else round(float(x), 2) for x in ma20.tail(60)],
                "ma50": [None if pd.isna(x) else round(float(x), 2) for x in ma50.tail(60)],
            }
        except Exception:
            pass

    scored_table: list[dict[str, Any]] = []
    for r in valid_rows:
        s = r["symbol"]
        al = 1.0 if r["bull_aligned"] else (0.5 if r["above_ma50"] else 0.0)
        if r["role"] == "defense":
            raw_sc = 35 * r_ram[s] + 25 * r_lv[s] + 20 * r_rs[s] + 10 * r_dd[s] + 10 * al
            bd = {
                "ram": round(35 * r_ram[s], 1),
                "lowvol_or_m20": round(25 * r_lv[s], 1),
                "rs60": round(20 * r_rs[s], 1),
                "dd52w": round(10 * r_dd[s], 1),
                "trend": round(10 * al, 1),
            }
        else:
            raw_sc = 40 * r_ram[s] + 25 * r_rs[s] + 18 * r_m20[s] + 7 * r_dd[s] + 10 * al
            bd = {
                "ram": round(40 * r_ram[s], 1),
                "lowvol_or_m20": round(18 * r_m20[s], 1),
                "rs60": round(25 * r_rs[s], 1),
                "dd52w": round(7 * r_dd[s], 1),
                "trend": round(10 * al, 1),
            }
        final_sc = min(45.0, raw_sc * 0.48) if not r["above_ma200"] else float(np.clip(raw_sc, 0.0, 100.0))
        eff_v = eff_dv[s]
        dcap = float(np.clip(0.55 / max(eff_v, 0.10), 0.0, 1.0))
        scored_table.append({
            "symbol": s,
            "role": r["role"],
            "sector": r["sector"],
            "theme": theme_map.get(s, ""),
            "close": round(r["close"], 2),
            "sma200": round(r["sma200"], 2) if r["sma200"] is not None else None,
            "above_ma200": r["above_ma200"],
            "bull_aligned": r["bull_aligned"],
            "mom20": round(r["mom20"], 4) if r["mom20"] is not None else None,
            "mom60": round(r["mom60"], 4) if r["mom60"] is not None else None,
            "rs60": round(r["rs60"], 4) if r["rs60"] is not None else None,
            "dvol21": round(r["dvol21"], 4),
            "dvol60": round(r["dvol60"], 4) if r["dvol60"] is not None else None,
            "eff_dvol": round(eff_v, 4),
            "dvol_cap": round(dcap, 3),
            "dd52w": round(r["dd52w"], 4) if r["dd52w"] is not None else None,
            "score": round(final_sc, 1),
            "breakdown": bd,
            "held": s in shares_map,
            "target_weight": round(float(pending_tw.get(s, 0.0)), 4),
            "stop18_px": round((acct.get("stop_px") or {}).get(s, r["close"] * 0.82), 2),
            "sparkline": spark_map.get(s),
        })

    scored_table.sort(key=lambda x: (x["above_ma200"], x["score"]), reverse=True)
    for idx, row in enumerate(scored_table, start=1):
        row["rank"] = idx

    # Strategy-specific equity curve & trades
    curve: list[dict[str, Any]] = []
    if ARENA_EQUITY_FILE.exists():
        try:
            df_eq = pd.read_csv(ARENA_EQUITY_FILE, encoding="utf-8-sig")
            for _, row in df_eq.iterrows():
                curve.append({
                    "date": str(row["date"]),
                    "strategy": float(row.get(strategy_id, INITIAL_CASH)),
                    "SPY": float(row.get("SPY", INITIAL_CASH)),
                    "QQQ": float(row.get("QQQ", INITIAL_CASH)),
                })
        except Exception:
            pass

    trades: list[dict[str, Any]] = []
    if ARENA_TRADES_FILE.exists():
        try:
            df_tr = pd.read_csv(ARENA_TRADES_FILE, encoding="utf-8-sig")
            df_tr = df_tr[df_tr["strategy_id"].astype(str) == strategy_id]
            trades = df_tr.tail(200).iloc[::-1].to_dict(orient="records")
        except Exception:
            pass

    # Rebalance countdown
    cadence = int(scfg["cadence_days"])
    last_rb = str(acct.get("last_rebalance_date") or "")
    days_elapsed = 0
    if last_rb and sig_date:
        try:
            days_elapsed = max(0, (dt.date.fromisoformat(sig_date) - dt.date.fromisoformat(last_rb)).days)
        except ValueError:
            days_elapsed = 0

    eq = float(acct.get("equity", INITIAL_CASH))
    return {
        "ok": True,
        "strategy_id": strategy_id,
        "meta": scfg,
        "signal_date": sig_date,
        "regime": {
            "key": cur_reg,
            "spy_above_ma200": spy_up,
            "qqq_above_ma200": qqq_up,
            "offense_breadth": round(breadth, 4),
            "core_qqq_budget": scfg["core_qqq"][cur_reg],
            "sat_off_budget": scfg["sat_off"][cur_reg],
            "defense_budget": scfg["defense"][cur_reg],
            "cash_floor": scfg["cash_fl"][cur_reg],
        },
        "account": {
            "equity": round(eq, 2),
            "cash": round(float(acct.get("cash", INITIAL_CASH)), 2),
            "peak_equity": round(float(acct.get("peak_equity", INITIAL_CASH)), 2),
            "total_return_pct": round((eq / INITIAL_CASH - 1.0) * 100.0, 2),
            "max_dd_pct": round(float(acct.get("max_dd_pct", 0.0)), 2),
            "last_rebalance_date": last_rb,
            "next_rebalance_in_days": max(0, cadence - days_elapsed),
            "last_action": acct.get("last_action", ""),
            "last_reason": acct.get("last_reason", ""),
            "trades_count": int(acct.get("trades_count", 0)),
            "total_cost_usd": round(float(acct.get("total_cost_usd", 0.0)), 2),
            "pending_tw": pending_tw,
            "shares": shares_map,
            "avg_cost": acct.get("avg_cost") or {},
        },
        "scored_stocks": scored_table,
        "equity_curve": curve,
        "trades": trades,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Three-Strategy Forward Shadow Paper Trading Arena")
    parser.add_argument("--step", action="store_true", help="Advance all 3 virtual portfolios for latest close date")
    parser.add_argument("--refresh", action="store_true", help="Refresh market bars before stepping")
    args = parser.parse_args()

    if args.step:
        res = step_arena(refresh=args.refresh)
        print(json.dumps({k: v for k, v in res.items() if k != "state"}, ensure_ascii=False, indent=2))
        if res.get("ok"):
            for sid, a in res["state"]["accounts"].items():
                print(
                    f"  [{sid:<18}] Equity=${a['equity']:>10,.2f} | Cash=${a['cash']:>10,.2f} | "
                    f"Action={a['last_action']:<16} | Pending={a.get('pending_tw')}"
                )
        return 0 if res.get("ok") else 1

    print(json.dumps(load_arena_view(), ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
