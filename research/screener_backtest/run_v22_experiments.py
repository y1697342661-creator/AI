"""v2.2.0 Conservative Upgrade Experiments (P1 Single-Variable Controlled Tests + E6 Cost Stress Test).

Baseline: v2.1.0 (BiWeekly rebalance, +5pt incumbent buffer, -15%/-25% linear drawdown brake, 15bp/side cost).
Tests:
  - E6_Cost_30bp / E6_Cost_50bp : Harsh slippage/cost stress tests (2x and 3.3x baseline cost)
  - ExpA_Regime_Buffer_1.5pct   : +/-1.5% MA200 hysteresis band on SPY/QQQ to prevent regime whipsaw
  - ExpB_Defense_3Slots         : Expand defense slots from 2 -> 3 (cuts max single-stock defense weight 32.5% -> 21.7%)
  - ExpC_TrailStop_2.5ATR / 3.0ATR : Daily ratchet-up Trailing ATR stop inside the backtest
"""
from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from mu_quant.screener.engine import _compute_atr, load_screener_config
from run_screener_backtest import _calc_metrics, _rank_dict, fetch_long_history, precompute_panel


def _calc_rolling_12m(nav_series: pd.Series, window: int = 252) -> dict[str, Any]:
    """Compute rolling 12-month (252 trading day) return & drawdown distribution."""
    if len(nav_series) < window + 5:
        return {}
    roll_ret = (nav_series / nav_series.shift(window) - 1.0).dropna()
    vals = nav_series.to_numpy(dtype=float)
    roll_dds: list[float] = []
    for idx in range(window, len(vals) + 1):
        sub = vals[idx - window : idx]
        peaks = np.maximum.accumulate(sub)
        dd = float(np.min(sub / peaks - 1.0))
        roll_dds.append(dd)
    return {
        "window_days": window,
        "samples": int(len(roll_ret)),
        "median_ret_pct": round(float(roll_ret.median() * 100.0), 1),
        "min_ret_pct": round(float(roll_ret.min() * 100.0), 1),
        "max_ret_pct": round(float(roll_ret.max() * 100.0), 1),
        "win_rate_pct": round(float((roll_ret > 0).mean() * 100.0), 1),
        "worst_12m_dd_pct": round(float(min(roll_dds) * 100.0), 1),
    }


def run_exp(
    panel: dict[str, Any],
    atr_df: pd.DataFrame,
    meta: dict[str, dict[str, Any]],
    *,
    start_date: str = "2021-01-04",
    end_date: str | None = None,
    cost_rate: float = 0.0015,
    regime_band: float = 0.0,
    defense_slots: int = 2,
    trail_atr_mult: float | None = None,
    catastrophic_stop_pct: float | None = None,
    use_live_cadence: bool = False,
    cadence_days: int = 14,
    rebalance_tol: float = 0.0,
    dd_halt: float | None = None,
) -> dict[str, Any]:
    dates = panel["dates"]
    start_idx = int(dates.searchsorted(pd.Timestamp(start_date)))
    end_idx = int(dates.searchsorted(pd.Timestamp(end_date), side="right")) if end_date else len(dates)
    off_syms = [s for s, m in meta.items() if m["role"] == "offense"]
    def_syms = [s for s, m in meta.items() if m["role"] == "defense"]
    sma200_spy = panel["close"]["SPY"].rolling(200, min_periods=200).mean()
    sma200_qqq = panel["close"]["QQQ"].rolling(200, min_periods=200).mean()

    nav, peak_nav, cash = 100_000.0, 100_000.0, 100_000.0
    shares: dict[str, float] = {}
    high_px: dict[str, float] = {}
    stop_px: dict[str, float] = {}
    pending_tw: dict[str, float] | None = None
    nav_s: list[tuple[pd.Timestamp, float]] = []
    trades, turnover, stop_hits = 0, 0.0, 0
    spy_state, qqq_state = True, True
    regime_switches = 0
    prev_reg = ""
    last_rebal_ts: pd.Timestamp | None = None
    halted = False
    _SEV = {"BULL": 0, "NEUTRAL": 1, "BEAR": 2}

    for i in range(start_idx, end_idx):
        # 1. Fill pending orders at Open
        if pending_tw is not None:
            po = cash + sum(
                sh * (panel["open"][sym].iat[i] if pd.notna(panel["open"][sym].iat[i]) else panel["close"][sym].iat[i - 1])
                for sym, sh in shares.items()
            )
            for sym in list(set(shares) | set(pending_tw)):
                px = panel["open"][sym].iat[i]
                if pd.isna(px) or px <= 0:
                    continue
                tw_s = pending_tw.get(sym, 0.0)
                cw_s = (shares.get(sym, 0.0) * px) / max(po, 1e-6)
                is_full_exit = (tw_s == 0.0)
                if not is_full_exit and rebalance_tol > 0.0 and (cw_s - tw_s) < rebalance_tol:
                    continue
                dv = po * tw_s - shares.get(sym, 0.0) * px
                if dv < -10.0:
                    sh_s = min(shares.get(sym, 0.0), -dv / px)
                    cash += sh_s * px * (1.0 - cost_rate)
                    shares[sym] = shares.get(sym, 0.0) - sh_s
                    turnover += (sh_s * px) / max(po, 1e-6)
                    trades += 1
                    if shares[sym] < 1e-6:
                        shares.pop(sym, None)
                        high_px.pop(sym, None)
                        stop_px.pop(sym, None)
            if not halted:
                for sym in list(set(shares) | set(pending_tw)):
                    px = panel["open"][sym].iat[i]
                    if pd.isna(px) or px <= 0:
                        continue
                    tw_s = pending_tw.get(sym, 0.0)
                    cw_s = (shares.get(sym, 0.0) * px) / max(po, 1e-6)
                    if rebalance_tol > 0.0 and (tw_s - cw_s) < rebalance_tol:
                        continue
                    dv = po * tw_s - shares.get(sym, 0.0) * px
                    if dv > 10.0:
                        sp = min(dv, cash / (1.0 + cost_rate))
                        if sp > 10.0:
                            cash -= sp * (1.0 + cost_rate)
                            if sym not in shares:
                                high_px[sym] = px
                                atr_v = atr_df[sym].iat[i - 1] if pd.notna(atr_df[sym].iat[i - 1]) else px * 0.03
                                stop_px[sym] = px - (trail_atr_mult or 2.5) * atr_v
                            shares[sym] = shares.get(sym, 0.0) + sp / px
                            turnover += sp / max(po, 1e-6)
                            trades += 1
            pending_tw = None

        # 2. Mark-to-market at Close + check daily trailing ATR stop if enabled
        nav = cash
        stopped_today: set[str] = set()
        for sym, sh in shares.items():
            px = panel["close"][sym].iat[i]
            if pd.isna(px):
                px = panel["close"][sym].iloc[: i + 1].dropna().iloc[-1]
            nav += sh * px
            if trail_atr_mult is not None:
                high_px[sym] = max(high_px.get(sym, px), px)
                atr_v = atr_df[sym].iat[i] if pd.notna(atr_df[sym].iat[i]) else px * 0.03
                stop_px[sym] = max(stop_px.get(sym, 0.0), high_px[sym] - trail_atr_mult * atr_v)
                if px < stop_px[sym]:
                    stopped_today.add(sym)
            elif catastrophic_stop_pct is not None:
                high_px[sym] = max(high_px.get(sym, px), px)
                stop_px[sym] = max(stop_px.get(sym, 0.0), high_px[sym] * (1.0 - catastrophic_stop_pct))
                if px < stop_px[sym]:
                    stopped_today.add(sym)

        peak_nav = max(peak_nav, nav)
        cur_dd = 1.0 - nav / peak_nav
        if dd_halt is not None and cur_dd >= dd_halt:
            halted = True
        nav_s.append((dates[i], nav))

        # Update SPY/QQQ regime with optional hysteresis band
        sc_spy, ma_spy = panel["close"]["SPY"].iat[i], sma200_spy.iat[i]
        sc_qqq, ma_qqq = panel["close"]["QQQ"].iat[i], sma200_qqq.iat[i]
        if pd.notna(ma_spy):
            if regime_band > 0:
                if spy_state and sc_spy < ma_spy * (1.0 - regime_band):
                    spy_state = False
                elif not spy_state and sc_spy > ma_spy * (1.0 + regime_band):
                    spy_state = True
            else:
                spy_state = bool(sc_spy > ma_spy)
        if pd.notna(ma_qqq):
            if regime_band > 0:
                if qqq_state and sc_qqq < ma_qqq * (1.0 - regime_band):
                    qqq_state = False
                elif not qqq_state and sc_qqq > ma_qqq * (1.0 + regime_band):
                    qqq_state = True
            else:
                qqq_state = bool(sc_qqq > ma_qqq)

        if use_live_cadence:
            # Align strictly with production engine.py: 14 calendar days + daily emergency regime downgrade / MA200 stop
            vs_daily = [s for s in meta if pd.notna(panel["close"][s].iat[i]) and pd.notna(panel["mom60"][s].iat[i])]
            ov_daily = [s for s in off_syms if s in vs_daily]
            br_daily = sum(1 for s in ov_daily if bool(panel["above200"][s].iat[i])) / max(1, len(ov_daily))
            if spy_state and qqq_state and br_daily >= 0.50:
                cur_reg_d = "BULL"
            elif (not spy_state and not qqq_state) or br_daily < 0.25:
                cur_reg_d = "BEAR"
            else:
                cur_reg_d = "NEUTRAL"
            reg_downgraded = bool(prev_reg and _SEV[cur_reg_d] > _SEV[prev_reg])
            ma200_broken = any(
                (s in panel["above200"].columns and not bool(panel["above200"][s].iat[i]))
                for s in shares
            )
            days_elapsed = (dates[i] - last_rebal_ts).days if last_rebal_ts is not None else cadence_days
            is_rebal_day = (last_rebal_ts is None) or (days_elapsed >= cadence_days) or reg_downgraded or ma200_broken
            if is_rebal_day:
                last_rebal_ts = dates[i]
            elif prev_reg != cur_reg_d:
                # Match production engine.py HOLD behavior: daily regime is persisted even on HOLD days
                if prev_reg:
                    regime_switches += 1
                prev_reg = cur_reg_d
        else:
            is_rebal_day = ((i - start_idx) % 10 == 0)

        if stopped_today and not is_rebal_day:
            stop_hits += len(stopped_today)
            # Emergency exit stopped symbols next open
            cur_tw = {}
            for sym, sh in shares.items():
                if sym in stopped_today:
                    continue
                px = panel["close"][sym].iat[i]
                if pd.notna(px):
                    cur_tw[sym] = (sh * px) / max(nav, 1e-6)
            pending_tw = cur_tw
            continue

        if not is_rebal_day:
            continue

        vs = [s for s in meta if pd.notna(panel["close"][s].iat[i]) and pd.notna(panel["mom60"][s].iat[i])]
        r_ram = _rank_dict({s: float(panel["risk_adj_mom"][s].iat[i]) for s in vs if pd.notna(panel["risk_adj_mom"][s].iat[i])})
        r_rs = _rank_dict({s: float(panel["rs60"][s].iat[i]) for s in vs if pd.notna(panel["rs60"][s].iat[i])})
        r_m20 = _rank_dict({s: float(panel["mom20"][s].iat[i]) for s in vs if pd.notna(panel["mom20"][s].iat[i])})
        r_dd = _rank_dict({s: float(panel["dd52w"][s].iat[i]) for s in vs if pd.notna(panel["dd52w"][s].iat[i])})
        r_lv = _rank_dict({s: -float(panel["dvol21"][s].iat[i]) for s in vs if pd.notna(panel["dvol21"][s].iat[i])})

        ov = [s for s in off_syms if s in vs]
        br = sum(1 for s in ov if bool(panel["above200"][s].iat[i])) / max(1, len(ov))
        if spy_state and qqq_state and br >= 0.50:
            reg, ob, db, cf = "BULL", 0.80, 0.20, 0.0
        elif (not spy_state and not qqq_state) or br < 0.25:
            reg, ob, db, cf = "BEAR", 0.15, 0.65, 0.20
        else:
            reg, ob, db, cf = "NEUTRAL", 0.45, 0.45, 0.10
        if prev_reg and reg != prev_reg:
            regime_switches += 1
        prev_reg = reg

        scale = 1.0
        if cur_dd >= 0.15:
            frac = min(1.0, (cur_dd - 0.15) / 0.10)
            scale = 1.0 - frac * 0.60

        os_ = []
        for s in ov:
            if s in stopped_today or not bool(panel["above200"][s].iat[i]):
                continue
            if panel["mom60"][s].iat[i] <= 0 or panel["rs60"][s].iat[i] <= 0:
                continue
            al = 1.0 if bool(panel["bull_aligned"][s].iat[i]) else (0.5 if bool(panel["above50"][s].iat[i]) else 0.0)
            sc = 40 * r_ram.get(s, 0) + 25 * r_rs.get(s, 0) + 18 * r_m20.get(s, 0) + 7 * r_dd.get(s, 0) + 10 * al + (5.0 if shares.get(s, 0) > 0 else 0.0)
            os_.append((sc, s))
        os_.sort(reverse=True)
        po, scnt = [], {}
        for _, s in os_:
            sec = meta[s]["sector"]
            if scnt.get(sec, 0) >= 2:
                continue
            po.append(s)
            scnt[sec] = scnt.get(sec, 0) + 1
            if len(po) >= 3:
                break

        ds_ = []
        for s in def_syms:
            if s in stopped_today or s not in vs or not bool(panel["above200"][s].iat[i]):
                continue
            al = 1.0 if bool(panel["bull_aligned"][s].iat[i]) else (0.5 if bool(panel["above50"][s].iat[i]) else 0.0)
            sc = 35 * r_ram.get(s, 0) + 25 * r_lv.get(s, 0) + 20 * r_rs.get(s, 0) + 10 * r_dd.get(s, 0) + 10 * al + (5.0 if shares.get(s, 0) > 0 else 0.0)
            ds_.append((sc, s))
        ds_.sort(reverse=True)
        pd_ = [s for _, s in ds_[:defense_slots]]

        tw: dict[str, float] = {}
        if po:
            for s in po:
                tw[s] = min(0.35, (ob / len(po)) * max(0.35, float(panel["dvol_cap"][s].iat[i]))) * scale
        if pd_:
            for s in pd_:
                tw[s] = min(0.35, (db / len(pd_)) * max(0.60, float(panel["dvol_cap"][s].iat[i]))) * scale
        mt = max(0.0, 1.0 - cf)
        s_tw = sum(tw.values())
        if s_tw > mt and s_tw > 0:
            tw = {k: v * mt / s_tw for k, v in tw.items()}
        pending_tw = tw

    nav_series = pd.Series(dict(nav_s))
    m = _calc_metrics(nav_series, trades=trades, turnover=turnover)
    m["regime_switches"] = regime_switches
    m["stop_hits"] = stop_hits
    m["halted_triggered"] = halted
    m["rolling_12m"] = _calc_rolling_12m(nav_series)
    return m


def main() -> None:
    cfg = load_screener_config()
    data = fetch_long_history(cfg, offline_only=True)
    panel = precompute_panel(data)
    cal = panel["dates"]
    atr_df = pd.DataFrame({s: _compute_atr(df, 14).reindex(cal) for s, df in data.items()})
    meta = {x["symbol"].upper(): x for x in cfg["universe"]}

    exps = [
        ("Baseline_v2.1 (15bp)",           dict(cost_rate=0.0015, regime_band=0.0,   defense_slots=2, trail_atr_mult=None)),
        ("E6_Stress_30bp (2x成本)",         dict(cost_rate=0.0030, regime_band=0.0,   defense_slots=2, trail_atr_mult=None)),
        ("E6_Stress_50bp (3.3x)",          dict(cost_rate=0.0050, regime_band=0.0,   defense_slots=2, trail_atr_mult=None)),
        ("ExpA_RegimeBand_1.5%",           dict(cost_rate=0.0015, regime_band=0.015, defense_slots=2, trail_atr_mult=None)),
        ("ExpB_Defense_3Slots",            dict(cost_rate=0.0015, regime_band=0.0,   defense_slots=3, trail_atr_mult=None)),
        ("ExpC_TrailStop_2.5ATR",          dict(cost_rate=0.0015, regime_band=0.0,   defense_slots=2, trail_atr_mult=2.5)),
        ("ExpC_TrailStop_3.0ATR",          dict(cost_rate=0.0015, regime_band=0.0,   defense_slots=2, trail_atr_mult=3.0)),
        ("Combined_v2.2.0 (ExpA+ExpB)",    dict(cost_rate=0.0015, regime_band=0.015, defense_slots=3, trail_atr_mult=None)),
        ("Combined_v2.2.0 + Stop18%",      dict(cost_rate=0.0015, regime_band=0.015, defense_slots=3, catastrophic_stop_pct=0.18)),
        ("LiveAligned_v2.2.0 + Stop18%",   dict(cost_rate=0.0015, regime_band=0.015, defense_slots=3, catastrophic_stop_pct=0.18, use_live_cadence=True, rebalance_tol=0.02, dd_halt=0.30)),
    ]

    out: dict[str, Any] = {}
    # Benchmarks (SPY / QQQ) on exact same calendar window for apples-to-apples rolling 12m comparison
    start_ts = pd.Timestamp("2021-01-04")
    for bsym in ("SPY", "QQQ"):
        s_nav = panel["close"][bsym].loc[start_ts:].dropna()
        bm = _calc_metrics(s_nav / s_nav.iloc[0] * 100_000.0, trades=1, turnover=0.0)
        bm["rolling_12m"] = _calc_rolling_12m(s_nav / s_nav.iloc[0] * 100_000.0)
        out[f"Benchmark_{bsym}"] = bm

    print(f"{'实验名称':<30} {'年化CAGR':>8} {'最大回撤':>8} {'夏普':>6} {'卡玛':>6} {'2022熊':>7} {'12m胜率':>7} {'切换':>4} {'止损':>4}")
    print("-" * 92)
    for name, kw in exps:
        m = run_exp(panel, atr_df, meta, **kw)
        out[name] = m
        y22 = f"{m['yearly_pct'].get('2022', 0):+.1f}%"
        wr = f"{m.get('rolling_12m', {}).get('win_rate_pct', 0):.1f}%"
        print(f"{name:<30} {m['cagr_pct']:>+7.1f}% {m['max_dd_pct']:>7.1f}% {m['sharpe']:>6.2f} {m['calmar']:>6.2f} {y22:>7} {wr:>7} {m['regime_switches']:>4} {m['stop_hits']:>4}")

    (Path(__file__).resolve().parent / "v22_experiments.json").write_text(
        json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8"
    )


if __name__ == "__main__":
    main()
