"""Unit & Safety Tests for Screener-Linked Alpaca Paper Trading Executor (Zero Leverage, Paper API Only)."""
from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from mu_quant.rotation.alpaca_paper import ALPACA_PAPER_BASE, load_screener_allocation


class TestScreenerAlpacaExecutor(unittest.TestCase):
    def test_01_alpaca_paper_hard_safety_lock(self) -> None:
        self.assertEqual(ALPACA_PAPER_BASE, "https://paper-api.alpaca.markets")
        self.assertNotIn("https://api.alpaca.markets", ALPACA_PAPER_BASE)

    def test_02_live_screener_allocation_zero_leverage_and_cap(self) -> None:
        alloc = load_screener_allocation()
        tw = alloc["target_weights"]
        self.assertGreater(len(tw), 0)
        self.assertLessEqual(sum(tw.values()), 1.0 + 1e-9)
        for sym, w in tw.items():
            self.assertRegex(sym, r"^[A-Z]{1,5}$")
            self.assertGreater(w, 0.0)
            self.assertLessEqual(w, 0.40 + 1e-9, f"{sym} exceeded 40% single-stock cap")

    def test_03_enforces_single_cap_normalization_and_ticker_sanitization(self) -> None:
        fake = {
            "version": "test-v1",
            "target_weights": {
                "COST": 0.60,
                "WMT": 0.60,
                "AAPL": 0.50,
                "BTC-USDT": 0.30,
                "BAD.TICKER": 0.20,
                "ZERO": 0.0,
            },
        }
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "alloc.json"
            p.write_text(json.dumps(fake), encoding="utf-8")
            alloc = load_screener_allocation(p)
        tw = alloc["target_weights"]
        self.assertEqual(set(tw.keys()), {"COST", "WMT", "AAPL"})
        self.assertLessEqual(sum(tw.values()), 1.0 + 1e-4)
        for w in tw.values():
            self.assertLessEqual(w, 0.40 + 1e-9)

    def test_04_portfolio_view_returns_paper_only_ledger(self) -> None:
        from mu_quant.rotation.alpaca_paper import load_alpaca_portfolio_view
        view = load_alpaca_portfolio_view(try_live=False)
        self.assertTrue(view["ok"])
        self.assertTrue(view["paper_only"])
        self.assertIsInstance(view["orders"], list)
        self.assertIsInstance(view["equity_curve"], list)

    def test_05_execution_risk_guard_drawdown_brake_and_trailing_stop(self) -> None:
        from mu_quant.rotation.alpaca_paper import apply_execution_risk_guard

        tw = {"COST": 0.35, "AAPL": 0.25}
        alloc = {"positions": [{"symbol": "COST", "stop_price": 920.0}, {"symbol": "AAPL", "stop_price": 330.0}]}
        pos_map = {
            "COST": {"current_price": 1000.0, "avg_entry_price": 980.0},
            "AAPL": {"current_price": 350.0, "avg_entry_price": 340.0},
        }
        # 1) Normal equity (DD = 5% < 15%) -> scale 1.0, no stop hit
        tw1, g1, st1 = apply_execution_risk_guard(tw, pos_map, 95_000.0, alloc, {"peak_equity": 100_000.0, "trailing_stops": {}})
        self.assertEqual(g1["brake_status"], "NORMAL")
        self.assertEqual(g1["brake_scale"], 1.0)
        self.assertEqual(tw1, tw)
        self.assertAlmostEqual(st1["trailing_stops"]["COST"]["stop_price"], 820.0, places=1)

        # 2) Account DD = -20% (halfway between -15% and -25%) -> smooth 0.70x scale
        tw2, g2, _ = apply_execution_risk_guard(tw, pos_map, 80_000.0, alloc, st1)
        self.assertEqual(g2["brake_status"], "SOFT_BRAKE")
        self.assertAlmostEqual(g2["brake_scale"], 0.70, places=2)
        self.assertAlmostEqual(tw2["COST"], 0.35 * 0.70, places=3)

        # 3) Normal -10% pullback (350 -> 315) does NOT whipsaw; -20% crash (350 -> 280) triggers catastrophic stop!
        pos_pullback = {"COST": {"current_price": 1000.0, "avg_entry_price": 980.0}, "AAPL": {"current_price": 315.0, "avg_entry_price": 340.0}}
        tw_pb, g_pb, _ = apply_execution_risk_guard(tw, pos_pullback, 95_000.0, alloc, st1)
        self.assertIn("AAPL", tw_pb)
        self.assertEqual(g_pb["stopped_symbols"], [])

        pos_crash = {"COST": {"current_price": 1000.0, "avg_entry_price": 980.0}, "AAPL": {"current_price": 280.0, "avg_entry_price": 340.0}}
        tw3, g3, _ = apply_execution_risk_guard(tw, pos_crash, 95_000.0, alloc, st1)
        self.assertNotIn("AAPL", tw3)
        self.assertIn("COST", tw3)
        self.assertEqual([x["symbol"] for x in g3["stopped_symbols"]], ["AAPL"])

    def test_06_non_fractionable_whole_share_fallback(self) -> None:
        from unittest.mock import patch
        from mu_quant.rotation import alpaca_paper as ap

        calls: list[tuple[str, str, dict | None]] = []

        def fake_req(method: str, path: str, payload: dict | None = None):
            calls.append((method, path, payload))
            if path == "/v2/assets/RARE":
                return 200, {"tradable": True, "fractionable": False}
            if path == "/v2/assets/FALL":
                return 200, {"tradable": True, "fractionable": True}
            if path == "/v2/orders" and payload and "notional" in payload:
                return 422, {"message": "asset FALL is not fractionable"}
            if path == "/v2/orders" and payload and "qty" in payload:
                return 200, {"id": "ord-whole-1", "status": "accepted", "qty": payload["qty"]}
            return 500, {"message": "unexpected"}

        with patch.object(ap, "_alpaca_request", side_effect=fake_req), patch.object(ap, "_estimate_ref_price", return_value=200.0):
            # 1) Asset explicitly marked non-fractionable -> directly buys whole shares with 1% buffer: floor(1000 / 202) = 4
            ok1, _, resp1, eff1, mode1 = ap.submit_market_order_safe(
                symbol="RARE", side="buy", notional_usd=1000.0, client_order_id="cid-rare"
            )
            self.assertTrue(ok1)
            self.assertEqual(mode1, "whole_qty")
            self.assertEqual(resp1["qty"], "4")
            self.assertAlmostEqual(eff1, 800.0, places=2)

            # 2) Notional order rejected with "not fractionable" -> auto-fallback to whole shares
            ok2, _, resp2, eff2, mode2 = ap.submit_market_order_safe(
                symbol="FALL", side="buy", notional_usd=1000.0, client_order_id="cid-fall"
            )
            self.assertTrue(ok2)
            self.assertEqual(mode2, "whole_qty_fallback")
            self.assertEqual(resp2["qty"], "4")
            self.assertAlmostEqual(eff2, 800.0, places=2)


if __name__ == "__main__":
    unittest.main()
