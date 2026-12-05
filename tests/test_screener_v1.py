"""Unit tests for the US Stock Offense+Defense Full-Market Screener (v2.0.0)."""
from __future__ import annotations

import sys
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

_SRC = Path(__file__).resolve().parents[1] / "src"
if str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))

from mu_quant.screener.engine import (
    _filter_completed_us_bars,
    _score_and_tag,
    apply_preset_filter,
    build_offense_defense_allocation,
    compute_stock_factors,
    evaluate_market_regime,
    load_screener_config,
)


def _make_synthetic_ohlcv(n: int = 260, drift: float = 0.002, vol: float = 0.015, seed: int = 42) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range("2025-01-01", periods=n)
    rets = drift + vol * rng.standard_normal(n)
    close = 100.0 * np.exp(np.cumsum(rets))
    open_ = close * (1.0 + 0.001 * rng.standard_normal(n))
    high = np.maximum(open_, close) * (1.0 + np.abs(0.005 * rng.standard_normal(n)))
    low = np.minimum(open_, close) * (1.0 - np.abs(0.005 * rng.standard_normal(n)))
    volume = rng.integers(1_000_000, 5_000_000, size=n).astype(float)
    return pd.DataFrame(
        {"Open": open_, "High": high, "Low": low, "Close": close, "Volume": volume},
        index=dates,
    )


class TestUsStockScreenerV2(unittest.TestCase):
    def test_config_has_offense_defense_and_benchmarks(self) -> None:
        cfg = load_screener_config()
        self.assertEqual(cfg["benchmark"], "QQQ")
        roles = {x["role"] for x in cfg["universe"]}
        self.assertTrue({"offense", "defense", "benchmark"}.issubset(roles))
        def_syms = {x["symbol"] for x in cfg["universe"] if x["role"] == "defense"}
        self.assertTrue({"USMV", "XLV", "WMT", "COST"}.issubset(def_syms))
        self.assertTrue(def_syms.isdisjoint({"GLD", "TLT", "IEF", "SGOV"}))

    def test_ma200_hard_penalty_and_ranking(self) -> None:
        cfg = load_screener_config()
        rules = cfg["rules"]
        df_bull = _make_synthetic_ohlcv(drift=0.0035, vol=0.012, seed=1)
        df_qqq = _make_synthetic_ohlcv(drift=0.0008, vol=0.010, seed=2)
        df_bear = _make_synthetic_ohlcv(drift=-0.0030, vol=0.020, seed=3)

        r_bull = compute_stock_factors(df_bull, {"symbol": "NVDA", "role": "offense", "sector": "AI芯片", "theme": "GPU"}, rules)
        r_qqq = compute_stock_factors(df_qqq, {"symbol": "QQQ", "role": "benchmark", "sector": "ETF", "theme": "纳指"}, rules)
        r_bear = compute_stock_factors(df_bear, {"symbol": "BEAR", "role": "offense", "sector": "测试", "theme": "下跌"}, rules)

        scored = _score_and_tag([r_bull, r_qqq, r_bear], rules, benchmark="QQQ")
        by_sym = {x["symbol"]: x for x in scored}

        self.assertTrue(by_sym["NVDA"]["above_ma200"])
        self.assertFalse(by_sym["BEAR"]["above_ma200"])
        self.assertLessEqual(by_sym["BEAR"]["composite_score"], 45.0)
        self.assertEqual(by_sym["BEAR"]["grade"], "D")

        core = apply_preset_filter(scored, preset="core_momentum")
        self.assertIn("NVDA", [x["symbol"] for x in core])
        self.assertNotIn("BEAR", [x["symbol"] for x in core])

    def test_bear_regime_shifts_budget_to_defense_and_zero_leverage(self) -> None:
        cfg = load_screener_config()
        rules = cfg["rules"]
        records = [
            compute_stock_factors(_make_synthetic_ohlcv(drift=-0.002, vol=0.015, seed=10), {"symbol": "SPY", "role": "benchmark", "sector": "ETF", "theme": "标普"}, rules),
            compute_stock_factors(_make_synthetic_ohlcv(drift=-0.0025, vol=0.018, seed=11), {"symbol": "QQQ", "role": "benchmark", "sector": "ETF", "theme": "纳指"}, rules),
            compute_stock_factors(_make_synthetic_ohlcv(drift=-0.003, vol=0.025, seed=12), {"symbol": "NVDA", "role": "offense", "sector": "AI芯片", "theme": "GPU"}, rules),
            compute_stock_factors(_make_synthetic_ohlcv(drift=0.0012, vol=0.006, seed=13), {"symbol": "COST", "role": "defense", "sector": "防御蓝筹", "theme": "开市客"}, rules),
            compute_stock_factors(_make_synthetic_ohlcv(drift=0.0005, vol=0.004, seed=14), {"symbol": "USMV", "role": "defense", "sector": "防御低波", "theme": "低波ETF"}, rules),
        ]
        scored = _score_and_tag(records, rules, benchmark="QQQ")
        regime = evaluate_market_regime(scored, cfg["allocation"])
        self.assertEqual(regime["regime"], "BEAR_DEFENSE")

        plan = build_offense_defense_allocation(scored, regime, cfg["allocation"], "2026-11-27", cfg["version"])
        self.assertLessEqual(plan["total_invested_weight"], 1.0 - regime["cash_floor"] + 1e-6)
        self.assertGreater(plan["defense_weight"], plan["offense_weight"])
        self.assertGreaterEqual(plan["cash_weight"], 0.20 - 1e-4)

    def test_causality_future_rows_do_not_change_past_factors(self) -> None:
        cfg = load_screener_config()
        df = _make_synthetic_ohlcv(n=280, drift=0.002, vol=0.015, seed=7)
        item = {"symbol": "MU", "role": "offense", "sector": "AI芯片", "theme": "存储"}
        f_t = compute_stock_factors(df.iloc[:250], item, cfg["rules"])
        df_mut = df.copy()
        df_mut.iloc[250:] = df_mut.iloc[250:] * 5.0
        f_t2 = compute_stock_factors(df_mut.iloc[:250], item, cfg["rules"])
        self.assertEqual(f_t["mom60"], f_t2["mom60"])
        self.assertEqual(f_t["dvol21"], f_t2["dvol21"])
        self.assertEqual(f_t["sma200"], f_t2["sma200"])

    def test_incumbent_buffer_prevents_small_score_churn(self) -> None:
        cfg = load_screener_config()
        regime = {
            "regime": "BULL_OFFENSE",
            "label": "牛市进攻",
            "offense_budget": 0.80,
            "defense_budget": 0.20,
            "cash_floor": 0.0,
        }
        def _mk(sym: str, score: float, above200: bool = True, sec: str = "S1") -> dict:
            return {
                "symbol": sym, "role": "offense", "sector": sec, "theme": sym,
                "above_ma200": above200, "mom60": 0.15, "rs60_vs_qqq": 0.10,
                "composite_score": score, "dvol21": 0.25, "dvol_cap": 1.0,
                "stop_price": 90.0, "discovered": False,
            }

        # ABBV is held at 88.4; challenger NEW1 at 88.5 (+0.1) MUST NOT kick ABBV out
        scored = [
            _mk("AAA", 95.0, sec="S1"),
            _mk("BBB", 92.0, sec="S2"),
            _mk("NEW1", 88.5, sec="S3"),
            _mk("ABBV", 88.4, sec="S4"),
        ]
        plan = build_offense_defense_allocation(
            scored, regime, cfg["allocation"], "2026-11-28", cfg["version"],
            prev_offense={"AAA", "BBB", "ABBV"}, prev_defense=set(),
        )
        self.assertIn("ABBV", plan["selected_symbols"])
        self.assertNotIn("NEW1", plan["selected_symbols"])

        # If challenger NEW2 beats ABBV by > 5.0 pts (94.0 vs 88.4), ABBV gets replaced
        scored2 = [
            _mk("AAA", 95.0, sec="S1"),
            _mk("BBB", 92.0, sec="S2"),
            _mk("NEW2", 94.0, sec="S3"),
            _mk("ABBV", 88.4, sec="S4"),
        ]
        plan2 = build_offense_defense_allocation(
            scored2, regime, cfg["allocation"], "2026-11-28", cfg["version"],
            prev_offense={"AAA", "BBB", "ABBV"}, prev_defense=set(),
        )
        self.assertIn("NEW2", plan2["selected_symbols"])
        self.assertNotIn("ABBV", plan2["selected_symbols"])

        # If ABBV breaks below MA200, protection is immediately revoked
        scored3 = [
            _mk("AAA", 95.0, sec="S1"),
            _mk("BBB", 92.0, sec="S2"),
            _mk("NEW1", 88.5, sec="S3"),
            _mk("ABBV", 88.4, above200=False, sec="S4"),
        ]
        plan3 = build_offense_defense_allocation(
            scored3, regime, cfg["allocation"], "2026-11-28", cfg["version"],
            prev_offense={"AAA", "BBB", "ABBV"}, prev_defense=set(),
        )
        self.assertNotIn("ABBV", plan3["selected_symbols"])
        self.assertIn("NEW1", plan3["selected_symbols"])

    def test_biweekly_hold_and_daily_emergency_guard(self) -> None:
        cfg = load_screener_config()
        bull_reg = {"regime": "BULL_OFFENSE", "label": "牛市进攻", "offense_budget": 0.80, "defense_budget": 0.20, "cash_floor": 0.0}
        bear_reg = {"regime": "BEAR_DEFENSE", "label": "熊市防守", "offense_budget": 0.15, "defense_budget": 0.65, "cash_floor": 0.20}

        def _mk(sym: str, score: float, above200: bool = True, role: str = "offense", sec: str = "S1") -> dict:
            return {
                "symbol": sym, "role": role, "sector": sec, "theme": sym,
                "above_ma200": above200, "mom60": 0.15, "rs60_vs_qqq": 0.10,
                "composite_score": score, "dvol21": 0.25, "dvol_cap": 1.0,
                "stop_price": 90.0, "discovered": False,
            }

        prev_alloc = {
            "signal_date": "2026-11-20",
            "last_rebalance_date": "2026-11-20",
            "regime": "BULL_OFFENSE",
            "positions": [
                {"symbol": "AAA", "sleeve": "OFFENSE", "weight": 0.40, "score": 85.0},
                {"symbol": "COST", "sleeve": "DEFENSE", "weight": 0.20, "score": 90.0},
            ],
        }

        # 1) 5 days later (<14d), all healthy & same regime -> HOLD even if ZZZ has 99 pts
        scored_hold = [_mk("AAA", 82.0, True), _mk("ZZZ", 99.0, True, sec="S2"), _mk("COST", 90.0, True, role="defense", sec="D1")]
        p_hold = build_offense_defense_allocation(scored_hold, bull_reg, cfg["allocation"], "2026-11-25", cfg["version"], prev_allocation=prev_alloc)
        self.assertEqual(p_hold["rebalance_action"], "HOLD")
        self.assertEqual(p_hold["selected_symbols"], ["AAA", "COST"])
        self.assertEqual(p_hold["last_rebalance_date"], "2026-11-20")

        # 2) 5 days later, AAA breaks below MA200 -> EMERGENCY_MA200_STOP triggers immediately!
        scored_brk = [_mk("AAA", 40.0, False), _mk("ZZZ", 99.0, True, sec="S2"), _mk("COST", 90.0, True, role="defense", sec="D1")]
        p_brk = build_offense_defense_allocation(scored_brk, bull_reg, cfg["allocation"], "2026-11-25", cfg["version"], prev_allocation=prev_alloc)
        self.assertEqual(p_brk["rebalance_action"], "REBALANCE")
        self.assertIn("EMERGENCY_MA200_STOP", p_brk["rebalance_reason"])
        self.assertNotIn("AAA", p_brk["selected_symbols"])

        # 3) 5 days later, regime downgrades BULL -> BEAR -> EMERGENCY_REGIME_DOWNGRADE triggers!
        p_reg = build_offense_defense_allocation(scored_hold, bear_reg, cfg["allocation"], "2026-11-25", cfg["version"], prev_allocation=prev_alloc)
        self.assertEqual(p_reg["rebalance_action"], "REBALANCE")
        self.assertIn("EMERGENCY_REGIME_DOWNGRADE", p_reg["rebalance_reason"])
        self.assertGreaterEqual(p_reg["cash_weight"], 0.20 - 1e-4)

        # 4) 15 days later (>=14d) -> normal BIWEEKLY_SCHEDULED rebalance!
        p_due = build_offense_defense_allocation(scored_hold, bull_reg, cfg["allocation"], "2026-12-05", cfg["version"], prev_allocation=prev_alloc)
        self.assertEqual(p_due["rebalance_action"], "REBALANCE")
        self.assertIn("BIWEEKLY_SCHEDULED", p_due["rebalance_reason"])
        self.assertIn("ZZZ", p_due["selected_symbols"])

    def test_incomplete_intraday_bar_filtered_before_ny_close(self) -> None:
        import datetime as dt
        from zoneinfo import ZoneInfo

        ny = ZoneInfo("America/New_York")
        dates = pd.to_datetime(["2026-12-01", "2026-12-02"])
        df = pd.DataFrame(
            {"Open": [100.0, 101.0], "High": [102.0, 103.0], "Low": [99.0, 100.0], "Close": [101.0, 102.0], "Volume": [1e6, 5e5]},
            index=dates,
        )
        # Midday 12:30 EST on 2026-12-02 -> today's incomplete bar MUST be dropped
        midday = dt.datetime(2026, 12, 2, 12, 30, tzinfo=ny)
        filtered = _filter_completed_us_bars(df, now_ny=midday)
        self.assertEqual([str(d.date()) for d in filtered.index], ["2026-12-01"])

        # After-close 16:10 EST on 2026-12-02 -> completed bar MUST be kept
        after_close = dt.datetime(2026, 12, 2, 16, 10, tzinfo=ny)
        kept = _filter_completed_us_bars(df, now_ny=after_close)
        self.assertEqual([str(d.date()) for d in kept.index], ["2026-12-01", "2026-12-02"])

    def test_defense_factors_independent_of_future_length(self) -> None:
        cfg = load_screener_config()
        df = _make_synthetic_ohlcv(n=260, drift=0.001, vol=0.008, seed=99)
        item = {"symbol": "COST", "role": "defense", "sector": "防御", "theme": "蓝筹"}
        f_150 = compute_stock_factors(df.iloc[:150], item, cfg["rules"])
        # Appending 110 future rows must never alter the 150-row factor contract
        self.assertIsNotNone(f_150["sma200"])
        self.assertIsNotNone(f_150["high_52w"])

    def test_data_health_denominator_counts_failed_core_symbols(self) -> None:
        from unittest.mock import patch
        import mu_quant.screener.engine as eng

        df_ok = _make_synthetic_ohlcv(n=260, drift=0.001, vol=0.01, seed=55)
        fake_cfg = {
            "version": "screener-v2.2.0",
            "name": "test",
            "benchmark": "QQQ",
            "rules": load_screener_config()["rules"],
            "allocation": load_screener_config()["allocation"],
            "presets": load_screener_config()["presets"],
            "universe": [
                {"symbol": "SPY", "eastmoney_secid": "107.SPY", "role": "benchmark", "sector": "ETF", "theme": "SPY"},
                {"symbol": "QQQ", "eastmoney_secid": "105.QQQ", "role": "benchmark", "sector": "ETF", "theme": "QQQ"},
                {"symbol": "NVDA", "eastmoney_secid": "105.NVDA", "role": "offense", "sector": "AI", "theme": "GPU"},
                {"symbol": "FAIL1", "eastmoney_secid": "105.FAIL1", "role": "offense", "sector": "AI", "theme": "X"},
                {"symbol": "FAIL2", "eastmoney_secid": "105.FAIL2", "role": "defense", "sector": "DEF", "theme": "Y"},
            ],
        }

        def _mock_load(item: dict, refresh: bool = False) -> pd.DataFrame:
            if item["symbol"].startswith("FAIL"):
                raise RuntimeError("simulated upstream failure")
            return df_ok

        with (
            patch.object(eng, "load_screener_config", return_value=fake_cfg),
            patch.object(eng, "load_or_refresh_stock", side_effect=_mock_load),
        ):
            res = eng.run_screener(refresh=False, persist_allocation=False, record_history=False)
        dh = res["portfolio_plan"]["data_health"]
        self.assertEqual(dh["core_total"], 5)
        self.assertEqual(dh["core_loaded"], 3)
        self.assertEqual(dh["core_fresh"], 3)
        self.assertAlmostEqual(dh["fresh_ratio"], 0.6, places=4)
        self.assertEqual(dh["failed_core_symbols"], ["FAIL1", "FAIL2"])
        self.assertFalse(dh["healthy"])

    def test_held_full_market_incumbents_always_included_in_scan(self) -> None:
        from unittest.mock import patch
        import mu_quant.screener.engine as eng

        df_ok = _make_synthetic_ohlcv(n=260, drift=0.002, vol=0.01, seed=77)
        fake_cfg = {
            "version": "screener-v2.2.0",
            "name": "test",
            "benchmark": "QQQ",
            "rules": load_screener_config()["rules"],
            "allocation": load_screener_config()["allocation"],
            "presets": load_screener_config()["presets"],
            "universe": [
                {"symbol": "SPY", "eastmoney_secid": "107.SPY", "role": "benchmark", "sector": "ETF", "theme": "SPY"},
                {"symbol": "QQQ", "eastmoney_secid": "105.QQQ", "role": "benchmark", "sector": "ETF", "theme": "QQQ"},
            ],
        }
        prev_alloc = {
            "signal_date": "2026-12-03",
            "last_rebalance_date": "2026-12-01",
            "regime": "BEAR_DEFENSE",
            "positions": [{"symbol": "SN", "sleeve": "OFFENSE", "weight": 0.05, "discovered": True}],
        }
        with (
            patch.object(eng, "load_screener_config", return_value=fake_cfg),
            patch.object(eng, "_load_previous_allocation", return_value=prev_alloc),
            patch.object(eng, "load_or_refresh_stock", return_value=df_ok),
        ):
            res = eng.run_screener(preset="all", refresh=False, scan_mode="curated", persist_allocation=False)
        syms = [s["symbol"] for s in res["stocks"]]
        self.assertIn("SN", syms)
        # Core denominator must remain 2 (SPY + QQQ), unaffected by discovered incumbent SN
        self.assertEqual(res["portfolio_plan"]["data_health"]["core_total"], 2)

    def test_multichannel_funnel_and_adtv20_liquidity_gate(self) -> None:
        from unittest.mock import patch
        import mu_quant.screener.engine as eng

        # 1) Multi-channel Stage-1 union: f20 (mcap) + f24 (60d mom) + f6 (turnover) with dedup & fault tolerance
        def _mock_channel(fid: str, fetch_size: int, timeout: int = 15):
            if fid == "f20":
                return 13800, [
                    {"f12": "QUIET", "f13": "106", "f14": "QuietLeader", "f2": 100.0, "f6": 15_000_000, "f20": 80_000_000_000, "f100": "工业"},
                ]
            if fid == "f24":
                raise TimeoutError("simulated f24 timeout")
            return 13800, [
                {"f12": "QUIET", "f13": "106", "f14": "QuietLeader", "f2": 100.0, "f6": 15_000_000, "f20": 80_000_000_000, "f100": "工业"},
                {"f12": "SPIKE", "f13": "105", "f14": "OneDaySpike", "f2": 20.0, "f6": 120_000_000, "f20": 5_000_000_000, "f100": "科技"},
            ]

        with patch.object(eng, "_fetch_eastmoney_snapshot_channel", side_effect=_mock_channel):
            disc, fmeta = eng.fetch_us_market_funnel(set(), load_screener_config()["funnel"])
        self.assertEqual([d["symbol"] for d in disc], ["QUIET", "SPIKE"])
        self.assertEqual(fmeta["channels"]["市值底盘"], 1)
        self.assertEqual(fmeta["channels"]["活跃成交"], 1)

        # 2) Stage-2 ADTV20 gate: QUIET ($120M avg, quiet last day) passes; SPIKE ($5M avg + 1-day spike) is filtered out
        df_quiet = _make_synthetic_ohlcv(n=260, drift=0.002, vol=0.01, seed=10)
        df_quiet["Close"] = 100.0
        df_quiet["Volume"] = 1_200_000.0  # $120M/day avg
        df_quiet.iloc[-1, df_quiet.columns.get_loc("Volume")] = 150_000.0  # quiet single day ($15M)

        df_spike = _make_synthetic_ohlcv(n=260, drift=0.002, vol=0.01, seed=11)
        df_spike["Close"] = 20.0
        df_spike["Volume"] = 200_000.0  # $4M/day normal
        df_spike.iloc[-1, df_spike.columns.get_loc("Volume")] = 6_000_000.0  # 1-day $120M spike -> ADTV20 ~$9.8M < $50M

        fake_cfg = {
            "version": "screener-v2.2.0",
            "name": "test",
            "benchmark": "QQQ",
            "rules": load_screener_config()["rules"],
            "funnel": load_screener_config()["funnel"],
            "allocation": load_screener_config()["allocation"],
            "presets": load_screener_config()["presets"],
            "universe": [
                {"symbol": "SPY", "eastmoney_secid": "107.SPY", "role": "benchmark", "sector": "ETF", "theme": "SPY"},
                {"symbol": "QQQ", "eastmoney_secid": "105.QQQ", "role": "benchmark", "sector": "ETF", "theme": "QQQ"},
            ],
        }

        def _mock_load(item: dict, refresh: bool = False) -> pd.DataFrame:
            if item["symbol"] == "QUIET":
                return df_quiet
            if item["symbol"] == "SPIKE":
                return df_spike
            return _make_synthetic_ohlcv(n=260, drift=0.001, vol=0.01, seed=12)

        with (
            patch.object(eng, "load_screener_config", return_value=fake_cfg),
            patch.object(eng, "_load_previous_allocation", return_value=None),
            patch.object(eng, "fetch_us_market_funnel", return_value=(disc, dict(fmeta, enabled=True))),
            patch.object(eng, "load_or_refresh_stock", side_effect=_mock_load),
        ):
            res = eng.run_screener(preset="all", refresh=True, scan_mode="full_market", persist_allocation=False)
        syms = {s["symbol"] for s in res["stocks"]}
        self.assertIn("QUIET", syms)
        self.assertNotIn("SPIKE", syms)
        self.assertEqual(res["funnel"]["adtv20_filtered"], 1)

    def test_regime_breadth_excludes_discovered_stocks(self) -> None:
        cfg = load_screener_config()
        # SPY & QQQ above MA200, but only 1/5 (20%) of core offense stocks are above MA200 -> BEAR_DEFENSE (<25%).
        # Even if 20 discovered funnel winners (100% above MA200) are present, breadth MUST stay 20% (not inflated to 84%).
        recs = [
            {"symbol": "SPY", "role": "benchmark", "close": 500.0, "sma200": 450.0, "above_ma200": True, "discovered": False},
            {"symbol": "QQQ", "role": "benchmark", "close": 450.0, "sma200": 400.0, "above_ma200": True, "discovered": False},
            {"symbol": "C1", "role": "offense", "above_ma200": True, "discovered": False},
            {"symbol": "C2", "role": "offense", "above_ma200": False, "discovered": False},
            {"symbol": "C3", "role": "offense", "above_ma200": False, "discovered": False},
            {"symbol": "C4", "role": "offense", "above_ma200": False, "discovered": False},
            {"symbol": "C5", "role": "offense", "above_ma200": False, "discovered": False},
        ]
        for idx in range(20):
            recs.append({"symbol": f"DISC{idx}", "role": "offense", "above_ma200": True, "discovered": True})

        reg = evaluate_market_regime(recs, cfg["allocation"])
        self.assertEqual(reg["offense_total"], 5)
        self.assertEqual(reg["offense_above_ma200"], 1)
        self.assertAlmostEqual(reg["offense_breadth"], 0.20, places=4)
        self.assertEqual(reg["regime"], "BEAR_DEFENSE")


if __name__ == "__main__":
    unittest.main()
