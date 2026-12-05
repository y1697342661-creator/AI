"""Alpaca Paper Trading (SIMULATED ONLY) Auto-Sync for US Stock Full-Market Screener.

HARD SAFETY INVARIANTS (cannot be bypassed):
1. HARDCODED endpoint `https://paper-api.alpaca.markets` (live `api.alpaca.markets` is unreachable by design).
2. Clean US stock ticker validation (`^[A-Z]{1,5}$`), single-stock hard cap `<= 40%`, total weight `<= 100%`.
3. Zero leverage: sizes strictly off `equity` (NEVER `buying_power`), sells exited positions first, buys with cash only.
4. Supports GitHub Secret `ALPACA_PAPER` / `AMEREICA` (JSON `{"apiKey":"...","secretKey":"..."}`), env vars, or local gitignored
   `configs/alpaca_paper_secrets.local.json`.
5. Pure Python stdlib (zero extra dependencies).
"""
from __future__ import annotations

import datetime as dt
import json
import math
import os
import re
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

import pandas as pd

_NY_TZ = ZoneInfo("America/New_York")


def _utc_now_iso() -> str:
    return dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds")


def _ny_today() -> dt.date:
    return dt.datetime.now(_NY_TZ).date()

_SRC = Path(__file__).resolve().parents[2]
if str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))

from mu_quant.config import CONFIGS_DIR, ROOT
from mu_quant.logs.logger import get_logger

log = get_logger("mu_quant.alpaca_paper")

# HARDCODED PAPER TRADING ENDPOINT ONLY — NEVER LIVE
ALPACA_PAPER_BASE = "https://paper-api.alpaca.markets"
SECRETS_FILE = CONFIGS_DIR / "alpaca_paper_secrets.local.json"
ALPACA_DATA_DIR = ROOT / "data" / "rotation"
ALPACA_ORDERS_LOG = ALPACA_DATA_DIR / "alpaca_paper_orders.csv"
ALPACA_SNAPSHOT_FILE = ALPACA_DATA_DIR / "alpaca_account_snapshot.json"
ALPACA_EQUITY_CURVE_FILE = ALPACA_DATA_DIR / "alpaca_equity_curve.csv"
ALPACA_RISK_STATE_FILE = ALPACA_DATA_DIR / "alpaca_risk_state.json"
SCREENER_ALLOC_FILE = ROOT / "data" / "screener" / "latest_allocation.json"
ALPACA_DATA_DIR.mkdir(parents=True, exist_ok=True)
INITIAL_PAPER_EQUITY = 100_000.0
_US_TICKER_RE = re.compile(r"^[A-Z]{1,5}$")


def _load_alpaca_paper_secrets() -> dict[str, Any]:
    # 1) Single JSON secret (GitHub Secret `ALPACA_PAPER` or `AMEREICA`)
    raw_json = (os.environ.get("ALPACA_PAPER_JSON") or "").strip()
    if raw_json:
        try:
            obj = json.loads(raw_json)
            k = str(obj.get("apiKey") or obj.get("api_key") or obj.get("APCA_API_KEY_ID") or "").strip()
            s = str(obj.get("secretKey") or obj.get("secret_key") or obj.get("APCA_API_SECRET_KEY") or "").strip()
            if k and s:
                return {"apiKey": k, "secretKey": s, "paper_only": True, "source": "env_json"}
        except Exception:
            pass

    # 2) Separate env vars
    env_k = (os.environ.get("ALPACA_PAPER_API_KEY") or os.environ.get("APCA_API_KEY_ID") or "").strip()
    env_s = (os.environ.get("ALPACA_PAPER_SECRET_KEY") or os.environ.get("APCA_API_SECRET_KEY") or "").strip()
    if env_k and env_s:
        return {"apiKey": env_k, "secretKey": env_s, "paper_only": True, "source": "env"}

    # 3) Local gitignored file
    if not SECRETS_FILE.exists():
        raise FileNotFoundError(f"Missing Alpaca paper secrets: {SECRETS_FILE} (and no ALPACA_PAPER env vars set)")
    sec = json.loads(SECRETS_FILE.read_text(encoding="utf-8-sig"))
    if sec.get("paper_only") is not True:
        raise RuntimeError("Safety block: alpaca_paper_secrets.local.json MUST set paper_only=true.")
    for field in ("apiKey", "secretKey"):
        if not sec.get(field):
            raise ValueError(f"Missing required field '{field}' in {SECRETS_FILE}")
    return sec


def _alpaca_request(method: str, path: str, payload: dict[str, Any] | None = None) -> tuple[int, Any]:
    sec = _load_alpaca_paper_secrets()
    assert ALPACA_PAPER_BASE.startswith("https://paper-api.alpaca.markets"), "Safety block: Paper API ONLY"
    url = ALPACA_PAPER_BASE + path
    body = json.dumps(payload).encode("utf-8") if payload is not None else None
    headers = {
        "APCA-API-KEY-ID": sec["apiKey"],
        "APCA-API-SECRET-KEY": sec["secretKey"],
        "Accept": "application/json",
        "User-Agent": "us-screener-alpaca-paper/2.0",
    }
    if body is not None:
        headers["Content-Type"] = "application/json"
    req = urllib.request.Request(url, data=body, headers=headers, method=method.upper())
    try:
        with urllib.request.urlopen(req, timeout=20) as resp:
            raw = resp.read().decode("utf-8", errors="replace")
            return resp.status, (json.loads(raw) if raw.strip() else {})
    except urllib.error.HTTPError as e:
        raw = e.read().decode("utf-8", errors="replace")
        try:
            parsed = json.loads(raw)
        except Exception:
            parsed = {"message": raw}
        return e.code, parsed
    except (urllib.error.URLError, TimeoutError, OSError) as e:
        return 0, {"message": f"network_error: {e}"}


def get_alpaca_paper_account() -> dict[str, Any]:
    code, acc = _alpaca_request("GET", "/v2/account")
    if code != 200:
        return {"ok": False, "status": code, "error": acc}
    code_p, pos = _alpaca_request("GET", "/v2/positions")
    positions = pos if code_p == 200 and isinstance(pos, list) else []

    equity = float(acc.get("equity") or 0.0)
    raw_last_eq = float(acc.get("last_equity") or 0.0)
    last_equity = raw_last_eq if raw_last_eq > 0 else equity
    cash = float(acc.get("cash") or 0.0)
    daily_pl = equity - last_equity
    daily_plpc = (daily_pl / last_equity) if last_equity > 0 else 0.0
    total_return_usd = equity - INITIAL_PAPER_EQUITY
    total_return_pct = (total_return_usd / INITIAL_PAPER_EQUITY) if INITIAL_PAPER_EQUITY > 0 else 0.0

    pos_list: list[dict[str, Any]] = []
    for p in positions:
        mv = float(p.get("market_value") or 0.0)
        pos_list.append({
            "symbol": str(p.get("symbol") or "").upper(),
            "qty": float(p.get("qty") or 0.0),
            "avg_entry_price": float(p.get("avg_entry_price") or 0.0),
            "current_price": float(p.get("current_price") or 0.0),
            "cost_basis": float(p.get("cost_basis") or 0.0),
            "market_value": mv,
            "weight": round(mv / equity, 4) if equity > 0 else 0.0,
            "unrealized_pl": float(p.get("unrealized_pl") or 0.0),
            "unrealized_plpc": float(p.get("unrealized_plpc") or 0.0),
            "change_today": float(p.get("change_today") or 0.0),
        })
    pos_list.sort(key=lambda x: x["market_value"], reverse=True)

    return {
        "ok": True,
        "paper_only": True,
        "synced_at": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"),
        "account_number": acc.get("account_number"),
        "status": acc.get("status"),
        "initial_equity": INITIAL_PAPER_EQUITY,
        "equity": round(equity, 2),
        "last_equity": round(last_equity, 2),
        "cash": round(cash, 2),
        "invested_value": round(sum(x["market_value"] for x in pos_list), 2),
        "daily_pl": round(daily_pl, 2),
        "daily_plpc": round(daily_plpc, 6),
        "total_return_usd": round(total_return_usd, 2),
        "total_return_pct": round(total_return_pct, 6),
        "positions": pos_list,
    }


def get_alpaca_open_orders() -> list[dict[str, Any]]:
    code, rows = _alpaca_request("GET", "/v2/orders?status=open&limit=50")
    if code != 200 or not isinstance(rows, list):
        return []
    out: list[dict[str, Any]] = []
    for o in rows:
        out.append({
            "id": str(o.get("id") or ""),
            "symbol": str(o.get("symbol") or "").upper(),
            "side": str(o.get("side") or "").upper(),
            "notional": float(o["notional"]) if o.get("notional") not in (None, "") else None,
            "qty": float(o["qty"]) if o.get("qty") not in (None, "") else None,
            "status": str(o.get("status") or ""),
            "submitted_at": str(o.get("submitted_at") or ""),
        })
    return out


def save_alpaca_account_snapshot(
    acct: dict[str, Any],
    open_orders: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Persist latest Alpaca Paper account snapshot & update daily equity curve CSV."""
    snap = dict(acct)
    snap["open_orders"] = open_orders if open_orders is not None else []
    ALPACA_SNAPSHOT_FILE.write_text(json.dumps(snap, ensure_ascii=False, indent=2), encoding="utf-8")

    today_str = _ny_today().isoformat()
    row = {
        "date": today_str,
        "synced_at": snap.get("synced_at", _utc_now_iso()),
        "equity": snap.get("equity", INITIAL_PAPER_EQUITY),
        "cash": snap.get("cash", INITIAL_PAPER_EQUITY),
        "invested_value": snap.get("invested_value", 0.0),
        "total_return_pct": snap.get("total_return_pct", 0.0),
        "daily_pl": snap.get("daily_pl", 0.0),
        "positions_count": len(snap.get("positions", [])),
    }
    if ALPACA_EQUITY_CURVE_FILE.exists():
        df = pd.read_csv(ALPACA_EQUITY_CURVE_FILE, encoding="utf-8-sig")
        df = df[df["date"].astype(str) != today_str]
        df = pd.concat([df, pd.DataFrame([row])], ignore_index=True)
    else:
        df = pd.DataFrame([row])
    df.sort_values("date").to_csv(ALPACA_EQUITY_CURVE_FILE, index=False, encoding="utf-8-sig")
    return snap


def load_alpaca_portfolio_view(try_live: bool = False) -> dict[str, Any]:
    """Unified dashboard read model: live Alpaca Paper API (if keys exist & requested) or latest cloud snapshot + ledger."""
    live_error: str | None = None
    source = "cloud_snapshot"
    snapshot: dict[str, Any] | None = None

    if try_live:
        try:
            acct = get_alpaca_paper_account()
            if acct.get("ok"):
                open_orders = get_alpaca_open_orders()
                snapshot = save_alpaca_account_snapshot(acct, open_orders)
                source = "live_alpaca_paper"
            else:
                live_error = str(acct.get("error") or "Alpaca API error")
        except Exception as exc:  # noqa: BLE001
            live_error = str(exc)

    if snapshot is None and ALPACA_SNAPSHOT_FILE.exists():
        try:
            snapshot = json.loads(ALPACA_SNAPSHOT_FILE.read_text(encoding="utf-8-sig"))
        except Exception:
            snapshot = None

    equity_curve: list[dict[str, Any]] = []
    if ALPACA_EQUITY_CURVE_FILE.exists():
        try:
            equity_curve = pd.read_csv(ALPACA_EQUITY_CURVE_FILE, encoding="utf-8-sig").to_dict(orient="records")
        except Exception:
            equity_curve = []

    orders: list[dict[str, Any]] = []
    orders_total = 0
    if ALPACA_ORDERS_LOG.exists():
        try:
            df_all_ord = pd.read_csv(ALPACA_ORDERS_LOG, encoding="utf-8-sig")
            orders_total = int(len(df_all_ord))
            orders = df_all_ord.tail(500).iloc[::-1].to_dict(orient="records")
        except Exception:
            orders = []

    if snapshot is None:
        source = "orders_ledger_only"

    latest_alloc: dict[str, Any] | None = None
    try:
        latest_alloc = load_screener_allocation()
    except Exception:
        latest_alloc = None

    return {
        "ok": True,
        "paper_only": True,
        "source": source,
        "live_error": live_error,
        "initial_equity": INITIAL_PAPER_EQUITY,
        "snapshot": snapshot,
        "equity_curve": equity_curve,
        "orders": orders,
        "orders_total": orders_total,
        "latest_allocation": latest_alloc,
    }


def load_screener_allocation(path: Path = SCREENER_ALLOC_FILE) -> dict[str, Any]:
    """Load latest offense+defense dynamic allocation produced by the US Stock Screener."""
    if not path.exists():
        raise FileNotFoundError(f"Missing screener allocation file: {path}")
    alloc = json.loads(path.read_text(encoding="utf-8-sig"))
    raw_tw = alloc.get("target_weights") or {}
    clean_tw: dict[str, float] = {}
    for sym, w in raw_tw.items():
        s = str(sym).strip().upper()
        wf = float(w or 0.0)
        if not _US_TICKER_RE.match(s) or wf <= 0.0:
            continue
        # Hard single-stock safety cap 40%
        clean_tw[s] = min(wf, 0.40)
    total_w = sum(clean_tw.values())
    if total_w > 1.0:
        clean_tw = {s: round(w / total_w, 4) for s, w in clean_tw.items()}
    alloc["target_weights"] = clean_tw
    return alloc


def _load_risk_state() -> dict[str, Any]:
    """Load persisted risk state. Fail-closed if an existing state file is corrupted/unreadable."""
    if not ALPACA_RISK_STATE_FILE.exists():
        return {"peak_equity": INITIAL_PAPER_EQUITY, "trailing_stops": {}}
    try:
        data = json.loads(ALPACA_RISK_STATE_FILE.read_text(encoding="utf-8-sig"))
        if isinstance(data, dict):
            data.setdefault("peak_equity", INITIAL_PAPER_EQUITY)
            data.setdefault("trailing_stops", {})
            return data
        raise ValueError("risk_state JSON root is not an object")
    except Exception as exc:
        log.error("FAIL-CLOSED: corrupted/unreadable risk state file %s (%s)", ALPACA_RISK_STATE_FILE, exc)
        return {
            "peak_equity": INITIAL_PAPER_EQUITY,
            "trailing_stops": {},
            "halted": True,
            "halt_reason": f"risk_state_corrupted_fail_closed({exc})",
            "state_corrupted": True,
        }


def _save_risk_state(state: dict[str, Any]) -> bool:
    """Atomically persist risk state with .bak backup; returns False on I/O failure so caller fails closed."""
    try:
        payload = json.dumps(state, ensure_ascii=False, indent=2)
        if ALPACA_RISK_STATE_FILE.exists():
            bak_path = ALPACA_RISK_STATE_FILE.with_suffix(".json.bak")
            try:
                bak_path.write_bytes(ALPACA_RISK_STATE_FILE.read_bytes())
            except Exception:
                pass
        tmp_path = ALPACA_RISK_STATE_FILE.with_suffix(".json.tmp")
        tmp_path.write_text(payload, encoding="utf-8")
        os.replace(tmp_path, ALPACA_RISK_STATE_FILE)
        return True
    except Exception:
        log.exception("FAIL-CLOSED: failed to persist alpaca_risk_state.json")
        return False


def apply_execution_risk_guard(
    target_weights: dict[str, float],
    pos_map: dict[str, dict[str, Any]],
    equity: float,
    alloc: dict[str, Any],
    risk_state: dict[str, Any] | None = None,
    *,
    dd_start: float = 0.15,
    dd_full: float = 0.25,
    dd_halt: float = 0.30,
    dd_min_scale: float = 0.40,
    catastrophic_stop_pct: float = 0.18,
) -> tuple[dict[str, float], dict[str, Any], dict[str, Any]]:
    """Execution-layer risk protection (independent of Screener brain):
    1. Account-level smooth linear drawdown brake (-15% start -> -25% full 0.40x scale).
    2. Hard review circuit breaker at -30% drawdown: latches `halted=True` in alpaca_risk_state.json,
       blocking all new buy orders until manually reviewed and reset (`"halted": false`).
    3. Position-level catastrophic ratchet-up trailing stop (-18% from post-entry high; avoids noisy 2.5x ATR whipsaw
       while still protecting against single-stock black-swan crashes).
    """
    state = dict(risk_state) if risk_state is not None else _load_risk_state()
    peak_eq = max(float(state.get("peak_equity") or INITIAL_PAPER_EQUITY), float(equity), INITIAL_PAPER_EQUITY)
    state["peak_equity"] = round(peak_eq, 2)
    cur_dd = max(0.0, 1.0 - (equity / peak_eq)) if peak_eq > 0 else 0.0

    # 1) Hard -30% circuit breaker (latched until manual reset) + smooth -15%/-25% drawdown brake
    halted = bool(state.get("halted", False))
    halt_reason = str(state.get("halt_reason") or "")
    if cur_dd >= dd_halt and not halted:
        halted = True
        halt_reason = (
            f"Account drawdown -{cur_dd*100:.2f}% reached/exceeded -{dd_halt*100:.1f}% risk boundary; "
            "new buy orders halted pending manual review."
        )
        state["halted"] = True
        state["halted_at"] = _utc_now_iso()
        state["halt_reason"] = halt_reason

    if halted:
        brake_scale = dd_min_scale
        brake_status = "HALTED_30PCT"
    elif cur_dd <= dd_start:
        brake_scale = 1.0
        brake_status = "NORMAL"
    else:
        frac = min(1.0, (cur_dd - dd_start) / max(1e-6, dd_full - dd_start))
        brake_scale = round(1.0 - frac * (1.0 - dd_min_scale), 4)
        brake_status = "FULL_BRAKE" if frac >= 1.0 else "SOFT_BRAKE"

    # 2) Ratchet-up trailing stop per currently held position
    prev_stops: dict[str, Any] = dict(state.get("trailing_stops") or {})
    new_stops: dict[str, Any] = {}
    stopped_symbols: list[dict[str, Any]] = []
    adjusted_tw = {k: float(v) for k, v in target_weights.items()}

    for sym, pos in pos_map.items():
        cur_px = float(pos.get("current_price") or 0.0)
        entry_px = float(pos.get("avg_entry_price") or cur_px)
        if cur_px <= 0:
            continue
        rec = prev_stops.get(sym) or {}
        high_px = max(float(rec.get("high_price") or entry_px), entry_px, cur_px)
        prev_stop = float(rec.get("stop_price") or 0.0)

        # Catastrophic -18% trailing stop from post-entry high (avoids tight 2.5x ATR whipsaw confirmed by backtest)
        cand_stop = max(prev_stop, high_px * (1.0 - catastrophic_stop_pct))

        if cur_px < cand_stop:
            stopped_symbols.append({
                "symbol": sym,
                "current_price": round(cur_px, 2),
                "trailing_stop": round(cand_stop, 2),
                "high_price": round(high_px, 2),
            })
            adjusted_tw.pop(sym, None)
        else:
            new_stops[sym] = {
                "high_price": round(high_px, 3),
                "stop_price": round(cand_stop, 3),
                "updated_at": _utc_now_iso(),
            }

    state["trailing_stops"] = new_stops

    # Apply drawdown brake scaling to remaining target weights
    if brake_scale < 1.0:
        adjusted_tw = {s: round(w * brake_scale, 4) for s, w in adjusted_tw.items() if w * brake_scale > 0.005}

    guard_summary = {
        "peak_equity": round(peak_eq, 2),
        "current_drawdown_pct": round(cur_dd * 100.0, 2),
        "brake_status": brake_status,
        "brake_scale": brake_scale,
        "dd_start_pct": round(dd_start * 100.0, 1),
        "dd_full_pct": round(dd_full * 100.0, 1),
        "dd_halt_pct": round(dd_halt * 100.0, 1),
        "halted": halted,
        "halt_reason": halt_reason,
        "stopped_symbols": stopped_symbols,
        "active_trailing_stops": new_stops,
    }
    return adjusted_tw, guard_summary, state


def check_allocation_freshness(
    alloc: dict[str, Any],
    *,
    max_age_calendar_days: int = 5,
    min_fresh_ratio: float = 0.85,
    today: dt.date | None = None,
) -> tuple[bool, str]:
    """Fail-closed validation that `latest_allocation.json` has a valid signal_date and healthy core data_health."""
    if not isinstance(alloc, dict):
        return False, "invalid_allocation_object"

    sig_str = str(alloc.get("signal_date") or "").strip()[:10]
    if not sig_str:
        return False, "missing_signal_date"
    try:
        sig_d = dt.date.fromisoformat(sig_str)
        ref_d = today or _ny_today()
        age_days = (ref_d - sig_d).days
        if age_days > max_age_calendar_days:
            return False, f"stale_signal_date({sig_str}, age={age_days}d > {max_age_calendar_days}d)"
        if age_days < -1:
            return False, f"future_signal_date({sig_str}, ref={ref_d})"
    except ValueError:
        return False, f"invalid_signal_date({sig_str})"

    dh = alloc.get("data_health")
    if not isinstance(dh, dict):
        return False, "missing_data_health"
    if dh.get("benchmarks_fresh") is not True:
        return False, "benchmarks_not_fresh(SPY/QQQ lagging)"
    if int(dh.get("core_total") or 0) <= 0:
        return False, "empty_core_total"
    fr = float(dh.get("fresh_ratio", 0.0))
    if fr < min_fresh_ratio:
        return False, f"incomplete_core_data(fresh_ratio={fr:.2%} < {min_fresh_ratio:.0%})"
    if dh.get("healthy") is not True:
        return False, "data_health_flagged_unhealthy"

    return True, "ok"


def get_alpaca_clock() -> dict[str, Any]:
    code, clk = _alpaca_request("GET", "/v2/clock")
    if code != 200 or not isinstance(clk, dict):
        return {"ok": False, "is_open": False, "raw": clk}
    return {
        "ok": True,
        "is_open": bool(clk.get("is_open", False)),
        "next_open": clk.get("next_open"),
        "next_close": clk.get("next_close"),
    }


def get_alpaca_asset_info(symbol: str) -> dict[str, Any]:
    """Fetch Alpaca asset metadata (including `tradable` and `fractionable`)."""
    code, data = _alpaca_request("GET", f"/v2/assets/{symbol.upper()}")
    if code == 200 and isinstance(data, dict):
        return {
            "ok": True,
            "tradable": bool(data.get("tradable", True)),
            "fractionable": bool(data.get("fractionable", True)),
        }
    return {"ok": False, "tradable": True, "fractionable": True}


def _estimate_ref_price(symbol: str, pos_map: dict[str, dict[str, Any]] | None = None) -> float | None:
    """Get a reliable latest reference price for whole-share fallback sizing."""
    sym = symbol.upper()
    if pos_map and sym in pos_map:
        px = float(pos_map[sym].get("current_price") or 0.0)
        if px > 0:
            return px
    # Fallback to local screener raw CSV last Close (zero extra broker dependency)
    csv_path = ROOT / "data" / "screener" / "raw" / f"{sym}.csv"
    if csv_path.exists():
        try:
            df = pd.read_csv(csv_path)
            if not df.empty and "Close" in df.columns:
                px = float(df["Close"].iloc[-1])
                if px > 0:
                    return px
        except Exception:
            pass
    return None


def get_alpaca_order_by_client_id(client_order_id: str) -> dict[str, Any] | None:
    """Lookup an existing order by broker client_order_id for idempotent retry / crash recovery."""
    cid = str(client_order_id or "").strip()[:48]
    if not cid:
        return None
    code, data = _alpaca_request("GET", f"/v2/orders:by_client_order_id?client_order_id={cid}")
    if code == 200 and isinstance(data, dict) and data.get("id"):
        return data
    return None


def get_alpaca_order_by_id(order_id: str) -> tuple[int, Any]:
    """Fetch latest broker order status by Alpaca order ID."""
    return _alpaca_request("GET", f"/v2/orders/{order_id}")


def wait_for_orders_settled(
    order_ids: list[str],
    *,
    timeout_sec: float = 30.0,
    poll_interval: float = 1.0,
) -> tuple[bool, list[dict[str, Any]], str]:
    """Wait until all submitted sell orders are confirmed `filled` at the broker.

    Returns (all_filled, final_statuses, reason).
    Any rejected / canceled / expired / partially_filled-at-timeout / network error returns all_filled=False
    so downstream buy orders are strictly blocked.
    """
    clean_ids = [oid for oid in order_ids if oid]
    if not clean_ids:
        return True, [], "no_orders"

    _FAIL_TERMINAL = {"rejected", "canceled", "expired", "suspended"}
    deadline = time.time() + timeout_sec
    latest: dict[str, dict[str, Any]] = {}

    while True:
        pending: list[str] = []
        for oid in clean_ids:
            if oid in latest and str(latest[oid].get("status", "")).lower() == "filled":
                continue
            code, data = get_alpaca_order_by_id(oid)
            if code != 200 or not isinstance(data, dict):
                return False, list(latest.values()), f"order_query_failed({oid}, code={code})"
            latest[oid] = data
            st = str(data.get("status", "")).lower()
            if st in _FAIL_TERMINAL:
                return False, list(latest.values()), f"sell_order_{st}({data.get('symbol', oid)})"
            if st != "filled":
                pending.append(oid)

        if not pending:
            return True, list(latest.values()), "all_filled"
        if time.time() >= deadline:
            pending_desc = ",".join(
                f"{latest[oid].get('symbol', oid)}:{latest[oid].get('status', 'unknown')}"
                for oid in pending
            )
            return False, list(latest.values()), f"sell_settlement_timeout({pending_desc})"
        time.sleep(poll_interval)


def _find_reusable_order(client_order_id: str) -> dict[str, Any] | None:
    """Return an existing non-failed broker order matching client_order_id (or its -W whole-share variant)."""
    _DEAD = {"rejected", "canceled", "expired"}
    for cand in (client_order_id[:48], f"{client_order_id[:46]}-W"):
        existing = get_alpaca_order_by_client_id(cand)
        if existing and str(existing.get("status", "")).lower() not in _DEAD:
            return existing
    return None


def submit_full_exit_order_safe(
    *,
    symbol: str,
    qty: float,
    est_usd: float,
    client_order_id: str,
) -> tuple[bool, int, Any, float, str]:
    """Submit a full-position liquidation sell order WITH broker-level idempotent `client_order_id`."""
    sym = symbol.upper()
    existing = _find_reusable_order(client_order_id)
    if existing is not None:
        log.info("Idempotent reuse for full exit %s (cid=%s, status=%s)", sym, client_order_id, existing.get("status"))
        return True, 200, existing, round(est_usd, 2), "idempotent_reused"

    qty_str = f"{qty:.9f}".rstrip("0").rstrip(".")
    code, resp = _alpaca_request("POST", "/v2/orders", {
        "symbol": sym,
        "qty": qty_str,
        "side": "sell",
        "type": "market",
        "time_in_force": "day",
        "client_order_id": client_order_id[:48],
    })
    if code in (200, 201):
        return True, code, resp, round(est_usd, 2), "full_exit_qty"
    return False, code, resp, round(est_usd, 2), "full_exit_qty"


def submit_market_order_safe(
    *,
    symbol: str,
    side: str,
    notional_usd: float,
    client_order_id: str,
    pos_map: dict[str, dict[str, Any]] | None = None,
) -> tuple[bool, int, Any, float, str]:
    """Submit a market order with idempotent pre-check and automatic whole-share fallback for non-fractionable stocks.

    Returns: (ok, http_code, resp, effective_usd, order_mode)
      order_mode in {"idempotent_reused", "notional", "whole_qty", "whole_qty_fallback", "skipped_untradable", "skipped_below_1_share"}
    """
    sym = symbol.upper()
    side_l = side.lower()

    existing = _find_reusable_order(client_order_id)
    if existing is not None:
        log.info("Idempotent reuse for %s %s (cid=%s, status=%s)", side_l.upper(), sym, client_order_id, existing.get("status"))
        return True, 200, existing, round(notional_usd, 2), "idempotent_reused"

    asset = get_alpaca_asset_info(sym)
    if asset["ok"] and not asset["tradable"]:
        return False, 422, {"message": f"{sym} is not tradable on Alpaca"}, 0.0, "skipped_untradable"

    def _place_whole_qty(mode_label: str) -> tuple[bool, int, Any, float, str]:
        ref_px = _estimate_ref_price(sym, pos_map)
        if not ref_px or ref_px <= 0:
            return False, 422, {"message": f"{sym} non-fractionable and no reference price available"}, 0.0, "skipped_below_1_share"
        if side_l == "buy":
            # 1% price buffer ensures whole-share market buy never exceeds available cash / zero leverage
            qty = int(math.floor(notional_usd / (ref_px * 1.01)))
        else:
            avail_qty = float((pos_map or {}).get(sym, {}).get("qty") or 0.0)
            qty = min(int(math.floor(notional_usd / ref_px)), int(math.floor(avail_qty)))
        if qty < 1:
            return True, 200, {"status": f"skipped_below_1_share (need ~${ref_px:.2f})"}, 0.0, "skipped_below_1_share"
        w_cid = f"{client_order_id[:46]}-W"
        code, resp = _alpaca_request("POST", "/v2/orders", {
            "symbol": sym,
            "qty": str(qty),
            "side": side_l,
            "type": "market",
            "time_in_force": "day",
            "client_order_id": w_cid,
        })
        return code in (200, 201), code, resp, round(qty * ref_px, 2), mode_label

    # 1) If Alpaca explicitly reports non-fractionable, go straight to whole shares
    if asset["ok"] and not asset["fractionable"]:
        return _place_whole_qty("whole_qty")

    # 2) Otherwise submit notional fractional order first
    code, resp = _alpaca_request("POST", "/v2/orders", {
        "symbol": sym,
        "notional": f"{notional_usd:.2f}",
        "side": side_l,
        "type": "market",
        "time_in_force": "day",
        "client_order_id": client_order_id[:48],
    })
    if code in (200, 201):
        return True, code, resp, round(notional_usd, 2), "notional"

    # 3) If broker rejects due to fractional/notional restriction, auto-fallback to whole shares
    msg = str(resp.get("message", resp) if isinstance(resp, dict) else resp).lower()
    if "fraction" in msg or "notional" in msg:
        log.warning("Notional order rejected for %s (%s); falling back to whole shares.", sym, msg)
        return _place_whole_qty("whole_qty_fallback")

    return False, code, resp, round(notional_usd, 2), "notional"


def cancel_all_open_orders_and_wait(timeout_sec: float = 10.0) -> list[dict[str, Any]]:
    """Cancel all open Alpaca Paper orders and wait until no active open orders remain."""
    _alpaca_request("DELETE", "/v2/orders")
    deadline = time.time() + timeout_sec
    _TERMINAL = {"canceled", "pending_cancel", "expired", "filled", "rejected", "replaced"}

    def _active() -> list[dict[str, Any]]:
        return [o for o in get_alpaca_open_orders() if str(o.get("status", "")).lower() not in _TERMINAL]

    remaining = _active()
    while remaining and time.time() < deadline:
        for o in remaining:
            if o.get("id"):
                _alpaca_request("DELETE", f"/v2/orders/{o['id']}")
        time.sleep(0.8)
        remaining = _active()
    return remaining


def sync_screener_alpaca_paper(
    alloc: dict[str, Any] | None = None,
    *,
    rebalance_tol: float = 0.02,
    min_order_usd: float = 15.0,
    dry_run: bool = False,
    allow_when_closed: bool = False,
) -> dict[str, Any]:
    """Sync Alpaca Paper Trading (`paper-api.alpaca.markets` ONLY) directly to the Screener's `latest_allocation.json`.

    - Blocks order submission when US market is closed (unless allow_when_closed=True) to prevent weekend stacking.
    - Cancels stale pending orders and waits for confirmation before placing fresh orders.
    - Applies execution-layer risk guard (-15/-25 smooth drawdown brake + ratchet-up Trailing ATR Stop).
    - Exits exited positions first, buys with cash only (zero leverage).
    """
    if alloc is None:
        alloc = load_screener_allocation()
    target_weights: dict[str, float] = dict(alloc.get("target_weights") or {})
    ver = str(alloc.get("version") or "screener-v2.1.0")

    # Block stale or incomplete market data before touching broker orders
    if not dry_run:
        fresh_ok, fresh_reason = check_allocation_freshness(alloc)
        if not fresh_ok:
            log.warning("Refusing rebalance due to stale/incomplete allocation data: %s", fresh_reason)
            return {
                "ok": False,
                "paper_only": True,
                "skipped": True,
                "reason": f"Data freshness guard blocked execution: {fresh_reason}",
            }

    # Block weekend / after-hours order stacking unless explicitly overridden
    if not dry_run and not allow_when_closed:
        clk = get_alpaca_clock()
        if clk.get("ok") and not clk.get("is_open"):
            # Still refresh snapshot & cancel any stale duplicate orders cleanly? No, just refuse new orders!
            return {
                "ok": True,
                "paper_only": True,
                "skipped": True,
                "reason": f"US market is currently CLOSED (next open: {clk.get('next_open')}). Refusing to queue orders outside market hours.",
            }

    acct = get_alpaca_paper_account()
    if not acct.get("ok"):
        return {"ok": False, "paper_only": True, "error": acct.get("error")}

    equity = float(acct["equity"])
    cash = float(acct["cash"])
    pos_map = {
        str(p["symbol"]).upper(): p
        for p in acct["positions"]
        if _US_TICKER_RE.match(str(p.get("symbol", "")).upper())
    }

    # Apply execution-layer risk guard (Mid_-15/-25 smooth drawdown brake + ratchet-up Trailing ATR Stop)
    target_weights, risk_guard, new_risk_state = apply_execution_risk_guard(
        target_weights, pos_map, equity, alloc
    )
    risk_state_saved = True
    if not dry_run:
        # Never overwrite a corrupted risk state file automatically; require explicit manual recovery
        if new_risk_state.get("state_corrupted"):
            risk_state_saved = False
        else:
            risk_state_saved = _save_risk_state(new_risk_state)

    all_syms = sorted(set(pos_map.keys()) | set(target_weights.keys()))
    cur_weights = {s: (pos_map[s]["market_value"] / equity if (s in pos_map and equity > 0) else 0.0) for s in all_syms}

    if not dry_run:
        leftover = cancel_all_open_orders_and_wait(timeout_sec=8.0)
        if leftover:
            return {
                "ok": False,
                "paper_only": True,
                "error": f"Aborting rebalance: {len(leftover)} stale open orders did not cancel in time.",
                "leftover_orders": leftover,
            }

    actions_planned: list[dict[str, Any]] = []
    orders_executed: list[dict[str, Any]] = []
    sell_order_ids: list[str] = []
    sell_submit_failed: list[str] = []
    signal_date_tag = str(alloc.get("signal_date", "na"))

    # 1) SELLS & FULL EXITS first (all carry broker-level idempotent client_order_id)
    for sym in all_syms:
        tw = float(target_weights.get(sym, 0.0))
        cw = float(cur_weights.get(sym, 0.0))
        cur_val = pos_map[sym]["market_value"] if sym in pos_map else 0.0
        if cur_val < min_order_usd:
            continue
        is_full_exit = (tw == 0.0)
        is_trim = (cw - tw >= rebalance_tol and (cw - tw) * equity >= min_order_usd)
        if is_full_exit or is_trim:
            sell_usd = cur_val if is_full_exit else (cw - tw) * equity
            actions_planned.append({
                "symbol": sym,
                "side": "sell",
                "prev_w": round(cw, 4),
                "target_w": round(tw, 4),
                "est_usd": round(sell_usd, 2),
                "full_exit": is_full_exit,
            })
            if not dry_run:
                if is_full_exit:
                    client_oid = f"scr-{signal_date_tag}-{sym}-X-0"
                    qty_val = float(pos_map[sym].get("qty") or 0.0)
                    ok, code, resp, eff_usd, _mode = submit_full_exit_order_safe(
                        symbol=sym,
                        qty=qty_val,
                        est_usd=sell_usd,
                        client_order_id=client_oid,
                    )
                else:
                    client_oid = f"scr-{signal_date_tag}-{sym}-S-{int(round(tw*10000))}"
                    ok, code, resp, eff_usd, _mode = submit_market_order_safe(
                        symbol=sym,
                        side="sell",
                        notional_usd=sell_usd,
                        client_order_id=client_oid,
                        pos_map=pos_map,
                    )
                ord_id = str(resp.get("id", "")) if isinstance(resp, dict) else ""
                status_txt = str(resp.get("status", resp.get("message", ""))) if isinstance(resp, dict) else str(resp)
                if ok and ord_id:
                    sell_order_ids.append(ord_id)
                elif not ok:
                    sell_submit_failed.append(f"{sym}:{status_txt}")
                orders_executed.append({
                    "recorded_at": _utc_now_iso(),
                    "paper_only": True,
                    "version": ver,
                    "symbol": sym,
                    "side": "SELL",
                    "prev_weight": round(cw, 4),
                    "target_weight": round(tw, 4),
                    "notional_usd": round(eff_usd, 2),
                    "ok": ok,
                    "ord_id": ord_id,
                    "status": status_txt,
                })

    # 1.5) HARD GATE: Verify all sell orders settled (`filled`) and reconcile real broker cash/equity before ANY buy!
    sells_verified = True
    buys_blocked = False
    buys_blocked_reason = ""
    if risk_guard.get("halted"):
        buys_blocked = True
        buys_blocked_reason = risk_guard.get("halt_reason") or "account_drawdown_halt_30pct_manual_review_required"
    elif not risk_state_saved:
        buys_blocked = True
        buys_blocked_reason = "risk_state_persist_failed_fail_closed"
    if not dry_run and (sell_order_ids or sell_submit_failed):
        if sell_submit_failed:
            sells_verified = False
            buys_blocked = True
            buys_blocked_reason = f"sell_submit_failed({'; '.join(sell_submit_failed)})"
        else:
            settled_ok, _settled_rows, settle_reason = wait_for_orders_settled(
                sell_order_ids, timeout_sec=30.0, poll_interval=1.0
            )
            if not settled_ok:
                sells_verified = False
                buys_blocked = True
                buys_blocked_reason = settle_reason
            else:
                # Reconcile real post-sell cash & equity from broker (NEVER guess cash += eff_usd * 0.998)
                refreshed = get_alpaca_paper_account()
                if not refreshed.get("ok"):
                    sells_verified = False
                    buys_blocked = True
                    buys_blocked_reason = f"post_sell_account_reconcile_failed({refreshed.get('error')})"
                else:
                    equity = float(refreshed["equity"])
                    cash = float(refreshed["cash"])
                    pos_map = {
                        str(p["symbol"]).upper(): p
                        for p in refreshed["positions"]
                        if _US_TICKER_RE.match(str(p.get("symbol", "")).upper())
                    }
                    cur_weights = {
                        s: (pos_map[s]["market_value"] / equity if (s in pos_map and equity > 0) else 0.0)
                        for s in all_syms
                    }

    # 2) BUYS second (strictly reconciled cash only, zero leverage; blocked if sells unverified)
    buy_candidates = sorted(target_weights.keys(), key=lambda s: target_weights[s], reverse=True)
    if not buys_blocked:
        for sym in buy_candidates:
            tw = float(target_weights[sym])
            cw = float(cur_weights.get(sym, 0.0))
            if tw - cw >= rebalance_tol:
                want_usd = (tw - cw) * equity
                spend_usd = min(want_usd, max(0.0, cash * 0.99))
                if spend_usd >= min_order_usd:
                    actions_planned.append({
                        "symbol": sym,
                        "side": "buy",
                        "prev_w": round(cw, 4),
                        "target_w": round(tw, 4),
                        "est_usd": round(spend_usd, 2),
                        "full_exit": False,
                    })
                    if not dry_run:
                        client_oid = f"scr-{signal_date_tag}-{sym}-B-{int(round(tw*10000))}"
                        ok, code, resp, eff_usd, mode = submit_market_order_safe(
                            symbol=sym,
                            side="buy",
                            notional_usd=spend_usd,
                            client_order_id=client_oid,
                            pos_map=pos_map,
                        )
                        ord_id = str(resp.get("id", "")) if isinstance(resp, dict) else ""
                        status_txt = str(resp.get("status", resp.get("message", ""))) if isinstance(resp, dict) else str(resp)
                        if ok and eff_usd > 0 and mode != "idempotent_reused":
                            cash = max(0.0, cash - eff_usd)
                        orders_executed.append({
                            "recorded_at": _utc_now_iso(),
                            "paper_only": True,
                            "version": ver,
                            "symbol": sym,
                            "side": "BUY",
                            "prev_weight": round(cw, 4),
                            "target_weight": round(tw, 4),
                            "notional_usd": round(eff_usd, 2),
                            "ok": ok,
                            "ord_id": ord_id,
                            "status": status_txt,
                        })
    else:
        log.warning("Blocking downstream buy orders because sell settlement/reconciliation failed: %s", buys_blocked_reason)

    if orders_executed:
        df_ord = pd.read_csv(ALPACA_ORDERS_LOG, encoding="utf-8-sig") if ALPACA_ORDERS_LOG.exists() else pd.DataFrame()
        df_combined = pd.concat([df_ord, pd.DataFrame(orders_executed)], ignore_index=True)
        # Auto-archive older calendar years when active ledger exceeds 2,000 rows (keeps active CSV tiny & fast)
        if len(df_combined) > 2000 and "recorded_at" in df_combined.columns:
            cur_year = str(_ny_today().year)
            years = df_combined["recorded_at"].astype(str).str.slice(0, 4)
            old_mask = years != cur_year
            if old_mask.any():
                arch_dir = ALPACA_DATA_DIR / "archive"
                arch_dir.mkdir(parents=True, exist_ok=True)
                for yr, grp in df_combined[old_mask].groupby(years[old_mask]):
                    if len(str(yr)) == 4 and str(yr).isdigit():
                        arch_file = arch_dir / f"alpaca_paper_orders_{yr}.csv"
                        prev_arch = pd.read_csv(arch_file, encoding="utf-8-sig") if arch_file.exists() else pd.DataFrame()
                        pd.concat([prev_arch, grp], ignore_index=True).to_csv(arch_file, index=False, encoding="utf-8-sig")
                df_combined = df_combined[~old_mask].reset_index(drop=True)
        df_combined.to_csv(ALPACA_ORDERS_LOG, index=False, encoding="utf-8-sig")

    # 3) Always refresh & persist latest account snapshot + equity curve for local dashboard
    try:
        latest_acct = get_alpaca_paper_account()
        if latest_acct.get("ok"):
            save_alpaca_account_snapshot(latest_acct, get_alpaca_open_orders())
    except Exception:  # noqa: BLE001
        log.exception("Failed to persist Alpaca account snapshot")

    all_ok = (not buys_blocked) and (all(o["ok"] for o in orders_executed) if orders_executed else True)
    return {
        "ok": all_ok,
        "paper_only": True,
        "source": "screener_latest_allocation",
        "regime": alloc.get("regime"),
        "signal_date": alloc.get("signal_date"),
        "dry_run": dry_run,
        "account_number": acct.get("account_number"),
        "equity_usd": round(equity, 2),
        "cash_usd": round(cash, 2),
        "cur_weights": {k: round(v, 4) for k, v in cur_weights.items()},
        "target_weights": {k: round(v, 4) for k, v in target_weights.items()},
        "risk_guard": risk_guard,
        "sells_verified": sells_verified,
        "buys_blocked": buys_blocked,
        "buys_blocked_reason": buys_blocked_reason,
        "actions_planned": actions_planned,
        "orders_executed": orders_executed,
    }
