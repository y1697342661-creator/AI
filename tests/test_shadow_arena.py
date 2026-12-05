"""Unit tests for the Three-Strategy Forward Shadow Paper Trading Arena."""
from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

_SRC = Path(__file__).resolve().parents[1] / "src"
if str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))

import mu_quant.screener.shadow_arena as sa


def _fake_feats(sig_date: str, px_mult: float = 1.0, bull: bool = True) -> dict:
    def _row(sym: str, role: str, sec: str, px: float, m60: float, dv21: float, dv60: float) -> dict:
        ma200 = px * (0.85 if bull else 1.15)
        return {
            "symbol": sym, "role": role, "sector": sec, "date": sig_date,
            "open": px * 0.995, "close": px, "sma20": px * 0.98, "sma50": px * 0.95, "sma200": ma200,
            "above_ma200": px > ma200, "above_ma50": px > px * 0.95, "bull_aligned": bull,
            "mom20": 0.05, "mom60": m60, "rs60": m60 - 0.05, "dvol21": dv21, "dvol60": dv60, "dd52w": -0.02,
        }

    return {
        "SPY": _row("SPY", "benchmark", "ETF", 500.0 * px_mult, 0.06, 0.12, 0.14),
        "QQQ": _row("QQQ", "benchmark", "ETF", 450.0 * px_mult, 0.05, 0.15, 0.18),
        "NVDA": _row("NVDA", "offense", "AI", 120.0 * px_mult, 0.35, 0.25, 0.45),
        "MSFT": _row("MSFT", "offense", "云", 400.0 * px_mult, 0.20, 0.15, 0.18),
        "AAPL": _row("AAPL", "offense", "云", 200.0 * px_mult, 0.18, 0.14, 0.16),
        "COST": _row("COST", "defense", "防御", 900.0 * px_mult, 0.15, 0.10, 0.12),
        "WMT": _row("WMT", "defense", "防御", 100.0 * px_mult, 0.12, 0.11, 0.13),
        "LLY": _row("LLY", "defense", "防御", 800.0 * px_mult, 0.16, 0.14, 0.16),
    }


class TestShadowArena(unittest.TestCase):
    def test_three_strategies_step_fill_and_idempotency(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            with (
                patch.object(sa, "ARENA_STATE_FILE", tmp / "state.json"),
                patch.object(sa, "ARENA_EQUITY_FILE", tmp / "eq.csv"),
                patch.object(sa, "ARENA_TRADES_FILE", tmp / "trades.csv"),
            ):
                # Day 1: Generates T-close signals -> queues pending orders for T+1 Open (zero same-day fill)
                with patch.object(sa, "_compute_snapshot_features", return_value=("2026-12-04", _fake_feats("2026-12-04", 1.0, bull=True))):
                    r1 = sa.step_arena(refresh=False)
                self.assertTrue(r1["ok"])
                self.assertFalse(r1["skipped"])
                self.assertEqual(r1["trades_executed"], 0)
                # Route 1B must queue QQQ core weight in BULL_OFFENSE; v2.2 & Route 2 must NOT
                self.assertIn("QQQ", r1["state"]["accounts"]["route1b_core_sat"]["pending_tw"])
                self.assertNotIn("QQQ", r1["state"]["accounts"]["v22_biweekly"]["pending_tw"])
                self.assertNotIn("QQQ", r1["state"]["accounts"]["route2_monthly_mdv"]["pending_tw"])

                # Same-day duplicate run -> idempotent no-op
                with patch.object(sa, "_compute_snapshot_features", return_value=("2026-12-04", _fake_feats("2026-12-04", 1.0, bull=True))):
                    r1_dup = sa.step_arena(refresh=False)
                self.assertTrue(r1_dup["skipped"])

                # Day 2: Fills Day 1 pending orders at Day 2 Open with 15bp cost & strictly zero leverage
                with patch.object(sa, "_compute_snapshot_features", return_value=("2026-12-07", _fake_feats("2026-12-07", 1.02, bull=True))):
                    r2 = sa.step_arena(refresh=False)
                self.assertTrue(r2["ok"])
                self.assertGreater(r2["trades_executed"], 0)
                for sid, acct in r2["state"]["accounts"].items():
                    self.assertGreaterEqual(acct["cash"], -0.01, f"{sid} negative cash")
                    self.assertGreater(len(acct["shares"]), 0, f"{sid} should hold positions")
                    self.assertEqual(acct["last_action"], "HOLD")


if __name__ == "__main__":
    unittest.main()
