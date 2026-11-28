"""Simulated Order-Resilience & Exception-Closure Tests for Alpaca Paper Executor.

Covers 5 critical execution failure/recovery scenarios via an in-memory mock Alpaca REST broker:
1. Duplicate trigger / idempotent retry (full exit + buy both carry client_order_id -> zero duplicate orders)
2. Partial fill timeout on sell order -> hard-blocks downstream buy orders
3. Sell order rejected by broker -> hard-blocks downstream buy orders
4. Network timeout during sell submission or settlement query -> hard-blocks downstream buy orders
5. Process crash & restart mid-rebalance -> recovers via client_order_id lookup, reconciles broker cash, completes remaining buys once
"""
from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path
from typing import Any
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from mu_quant.rotation import alpaca_paper as ap


class _MockAlpacaBroker:
    """Stateful in-memory Alpaca Paper REST simulator for end-to-end exception testing."""

    def __init__(
        self,
        *,
        cash: float = 20_000.0,
        positions: dict[str, dict[str, Any]] | None = None,
        sell_behavior: str = "fill",  # fill | partial_stuck | reject | network_timeout | query_timeout
        crash_on_buy_index: int | None = None,
    ) -> None:
        self.cash = cash
        self.positions = dict(positions or {})
        self.sell_behavior = sell_behavior
        self.crash_on_buy_index = crash_on_buy_index
        self.orders_by_id: dict[str, dict[str, Any]] = {}
        self.orders_by_cid: dict[str, dict[str, Any]] = {}
        self.post_order_calls: list[dict[str, Any]] = []
        self._seq = 0
        self._buy_post_count = 0

    def _equity(self) -> float:
        return self.cash + sum(float(p["market_value"]) for p in self.positions.values())

    def handle(self, method: str, path: str, payload: dict[str, Any] | None = None) -> tuple[int, Any]:
        m = method.upper()
        if m == "GET" and path == "/v2/clock":
            return 200, {"is_open": True, "next_open": "2026-11-30T09:30:00-05:00", "next_close": "2026-11-30T16:00:00-05:00"}

        if m == "GET" and path == "/v2/account":
            eq = self._equity()
            return 200, {
                "account_number": "PA-MOCK",
                "status": "ACTIVE",
                "equity": f"{eq:.2f}",
                "last_equity": f"{eq:.2f}",
                "cash": f"{self.cash:.2f}",
            }

        if m == "GET" and path == "/v2/positions":
            return 200, list(self.positions.values())

        if m == "DELETE" and path == "/v2/orders":
            return 200, []

        if m == "GET" and path.startswith("/v2/orders?status=open"):
            return 200, []

        if m == "GET" and path.startswith("/v2/assets/"):
            return 200, {"tradable": True, "fractionable": True}

        if m == "GET" and path.startswith("/v2/orders:by_client_order_id?client_order_id="):
            cid = path.split("client_order_id=", 1)[1]
            if cid in self.orders_by_cid:
                return 200, self.orders_by_cid[cid]
            return 404, {"message": "order not found"}

        if m == "GET" and path.startswith("/v2/orders/"):
            oid = path.split("/v2/orders/", 1)[1]
            if self.sell_behavior == "query_timeout":
                return 0, {"message": "network_error: timed out"}
            if oid in self.orders_by_id:
                return 200, self.orders_by_id[oid]
            return 404, {"message": "order not found"}

        if m == "POST" and path == "/v2/orders" and payload:
            self.post_order_calls.append(dict(payload))
            cid = str(payload.get("client_order_id") or "")
            if cid in self.orders_by_cid:
                return 422, {"message": f"duplicate client_order_id {cid}"}

            sym = str(payload["symbol"]).upper()
            side = str(payload["side"]).lower()

            if side == "sell":
                if self.sell_behavior == "network_timeout":
                    return 0, {"message": "network_error: read timeout"}
                if self.sell_behavior == "reject":
                    return 422, {"message": f"sell rejected for {sym}"}
                self._seq += 1
                oid = f"ord-{self._seq}"
                status = "partially_filled" if self.sell_behavior == "partial_stuck" else "filled"
                ord_obj = {"id": oid, "client_order_id": cid, "symbol": sym, "side": "sell", "status": status}
                self.orders_by_id[oid] = ord_obj
                if cid:
                    self.orders_by_cid[cid] = ord_obj
                if status == "filled" and sym in self.positions:
                    self.cash += float(self.positions[sym]["market_value"])
                    del self.positions[sym]
                return 201, ord_obj

            if side == "buy":
                self._buy_post_count += 1
                if self.crash_on_buy_index is not None and self._buy_post_count == self.crash_on_buy_index:
                    raise RuntimeError("Simulated process crash mid-buy loop")
                notional = float(payload.get("notional") or 0.0)
                if notional > self.cash + 1e-6:
                    return 403, {"message": "insufficient buying power / cash"}
                self._seq += 1
                oid = f"ord-{self._seq}"
                ord_obj = {"id": oid, "client_order_id": cid, "symbol": sym, "side": "buy", "status": "filled", "notional": f"{notional:.2f}"}
                self.orders_by_id[oid] = ord_obj
                if cid:
                    self.orders_by_cid[cid] = ord_obj
                self.cash -= notional
                self.positions[sym] = {
                    "symbol": sym,
                    "qty": f"{notional / 100.0:.4f}",
                    "avg_entry_price": "100.0",
                    "current_price": "100.0",
                    "cost_basis": f"{notional:.2f}",
                    "market_value": f"{notional:.2f}",
                    "unrealized_pl": "0.0",
                    "unrealized_plpc": "0.0",
                    "change_today": "0.0",
                }
                return 201, ord_obj

        return 500, {"message": f"unhandled {m} {path}"}


def _base_alloc() -> dict[str, Any]:
    return {
        "version": "screener-v2.2.0",
        "signal_date": "2026-11-30",
        "regime": "BULL_OFFENSE",
        "target_weights": {"NVDA": 0.30, "COST": 0.30},
        "positions": [
            {"symbol": "NVDA", "stop_price": 100.0},
            {"symbol": "COST", "stop_price": 800.0},
        ],
    }


def _old_holding() -> dict[str, dict[str, Any]]:
    return {
        "OLD": {
            "symbol": "OLD",
            "qty": "500",
            "avg_entry_price": "160.0",
            "current_price": "160.0",
            "cost_basis": "80000.0",
            "market_value": "80000.0",
            "unrealized_pl": "0.0",
            "unrealized_plpc": "0.0",
            "change_today": "0.0",
        }
    }


class TestOrderResilienceClosure(unittest.TestCase):
    def _run_with_broker(self, broker: _MockAlpacaBroker, tmp: Path) -> dict[str, Any]:
        with (
            patch.object(ap, "_alpaca_request", side_effect=broker.handle),
            patch.object(ap, "ALPACA_ORDERS_LOG", tmp / "orders.csv"),
            patch.object(ap, "ALPACA_SNAPSHOT_FILE", tmp / "snap.json"),
            patch.object(ap, "ALPACA_EQUITY_CURVE_FILE", tmp / "eq.csv"),
            patch.object(ap, "ALPACA_RISK_STATE_FILE", tmp / "risk.json"),
            patch.object(ap.time, "sleep", return_value=None),
        ):
            return ap.sync_screener_alpaca_paper(alloc=_base_alloc(), dry_run=False)

    def test_01_duplicate_trigger_is_idempotent_with_full_exit_cid(self) -> None:
        broker = _MockAlpacaBroker(cash=20_000.0, positions=_old_holding(), sell_behavior="fill")
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            r1 = self._run_with_broker(broker, tmp)
            self.assertTrue(r1["ok"])
            self.assertTrue(r1["sells_verified"])
            self.assertFalse(r1["buys_blocked"])
            # Full exit carried client_order_id
            self.assertIn("scr-2026-11-30-OLD-X-0", broker.orders_by_cid)
            first_post_count = len(broker.post_order_calls)
            self.assertEqual(first_post_count, 3)  # 1 full exit + 2 buys

            # Second duplicate run on same signal_date must submit ZERO extra POST /v2/orders
            r2 = self._run_with_broker(broker, tmp)
            self.assertTrue(r2["ok"])
            self.assertEqual(len(broker.post_order_calls), first_post_count)

    def test_02_partial_fill_timeout_blocks_downstream_buys(self) -> None:
        broker = _MockAlpacaBroker(cash=20_000.0, positions=_old_holding(), sell_behavior="partial_stuck")
        # Fast timeout via monkeypatch on wait_for_orders_settled default
        orig_wait = ap.wait_for_orders_settled
        with tempfile.TemporaryDirectory() as td, patch.object(
            ap, "wait_for_orders_settled", side_effect=lambda oids, **kw: orig_wait(oids, timeout_sec=0.01, poll_interval=0.0)
        ):
            res = self._run_with_broker(broker, Path(td))
            self.assertFalse(res["ok"])
            self.assertFalse(res["sells_verified"])
            self.assertTrue(res["buys_blocked"])
            self.assertIn("sell_settlement_timeout", res["buys_blocked_reason"])
            self.assertEqual(len([c for c in broker.post_order_calls if c["side"] == "buy"]), 0)

    def test_03_sell_rejected_blocks_downstream_buys(self) -> None:
        broker = _MockAlpacaBroker(cash=20_000.0, positions=_old_holding(), sell_behavior="reject")
        with tempfile.TemporaryDirectory() as td:
            res = self._run_with_broker(broker, Path(td))
            self.assertFalse(res["ok"])
            self.assertFalse(res["sells_verified"])
            self.assertTrue(res["buys_blocked"])
            self.assertIn("sell_submit_failed", res["buys_blocked_reason"])
            self.assertEqual(len([c for c in broker.post_order_calls if c["side"] == "buy"]), 0)

    def test_04_network_timeout_blocks_downstream_buys(self) -> None:
        for mode in ("network_timeout", "query_timeout"):
            broker = _MockAlpacaBroker(cash=20_000.0, positions=_old_holding(), sell_behavior=mode)
            with tempfile.TemporaryDirectory() as td:
                res = self._run_with_broker(broker, Path(td))
                self.assertFalse(res["ok"], f"mode={mode}")
                self.assertFalse(res["sells_verified"], f"mode={mode}")
                self.assertTrue(res["buys_blocked"], f"mode={mode}")
                self.assertEqual(len([c for c in broker.post_order_calls if c["side"] == "buy"]), 0, f"mode={mode}")

    def test_05_process_crash_and_restart_recovers_cleanly_without_duplicates(self) -> None:
        # Crash right on the 2nd buy order after sell + 1st buy succeeded
        broker = _MockAlpacaBroker(cash=20_000.0, positions=_old_holding(), sell_behavior="fill", crash_on_buy_index=2)
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            with self.assertRaises(RuntimeError):
                self._run_with_broker(broker, tmp)
            # Sell succeeded + 1st buy succeeded; 2nd buy crashed before broker accepted
            self.assertIn("NVDA", broker.positions)
            self.assertNotIn("COST", broker.positions)

            # Restart process (clear crash fault)
            broker.crash_on_buy_index = None
            res2 = self._run_with_broker(broker, tmp)
            self.assertTrue(res2["ok"])
            self.assertIn("NVDA", broker.positions)
            self.assertIn("COST", broker.positions)
            # Total distinct broker orders created: exactly 1 sell + 2 buys = 3
            self.assertEqual(len(broker.orders_by_id), 3)

    def test_06_drawdown_30pct_halts_new_buys_until_manual_reset(self) -> None:
        # Equity dropped to $69,000 (-31% from $100,000 peak) -> allows risk-off sell, hard-blocks new buys
        broker = _MockAlpacaBroker(cash=19_000.0, positions={
            "OLD": {
                "symbol": "OLD", "qty": "500", "avg_entry_price": "100.0", "current_price": "100.0",
                "cost_basis": "50000.0", "market_value": "50000.0", "unrealized_pl": "0.0",
                "unrealized_plpc": "0.0", "change_today": "0.0",
            }
        }, sell_behavior="fill")
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            res = self._run_with_broker(broker, tmp)
            self.assertFalse(res["ok"])
            self.assertTrue(res["risk_guard"]["halted"])
            self.assertEqual(res["risk_guard"]["brake_status"], "HALTED_30PCT")
            self.assertTrue(res["buys_blocked"])
            # Risk-off sell went through, zero buy orders placed
            self.assertEqual(len([c for c in broker.post_order_calls if c["side"] == "sell"]), 1)
            self.assertEqual(len([c for c in broker.post_order_calls if c["side"] == "buy"]), 0)

            # Even if cash recovers to $80k (-20%), latch stays halted until manual reset
            broker.cash = 80_000.0
            res2 = self._run_with_broker(broker, tmp)
            self.assertTrue(res2["risk_guard"]["halted"])
            self.assertTrue(res2["buys_blocked"])
            self.assertEqual(len([c for c in broker.post_order_calls if c["side"] == "buy"]), 0)

    def test_07_stale_or_incomplete_allocation_blocks_execution(self) -> None:
        broker = _MockAlpacaBroker(cash=100_000.0, positions={}, sell_behavior="fill")
        stale_alloc = _base_alloc()
        stale_alloc["signal_date"] = "2020-01-01"

        incomplete_alloc = _base_alloc()
        incomplete_alloc["data_health"] = {
            "core_total": 44, "core_fresh": 30, "fresh_ratio": 0.68,
            "benchmarks_fresh": False, "healthy": False,
        }

        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            for bad_alloc in (stale_alloc, incomplete_alloc):
                with (
                    patch.object(ap, "_alpaca_request", side_effect=broker.handle),
                    patch.object(ap, "ALPACA_ORDERS_LOG", tmp / "orders.csv"),
                    patch.object(ap, "ALPACA_SNAPSHOT_FILE", tmp / "snap.json"),
                    patch.object(ap, "ALPACA_EQUITY_CURVE_FILE", tmp / "eq.csv"),
                    patch.object(ap, "ALPACA_RISK_STATE_FILE", tmp / "risk.json"),
                ):
                    res = ap.sync_screener_alpaca_paper(alloc=bad_alloc, dry_run=False)
                self.assertFalse(res["ok"])
                self.assertTrue(res["skipped"])
                self.assertIn("Data freshness guard", res["reason"])
            self.assertEqual(len(broker.post_order_calls), 0)


if __name__ == "__main__":
    unittest.main()
