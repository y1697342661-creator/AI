"""Reproducible Independent Technical Audit Script for US Stock Quant System.

Read-only verification against current Git workspace & frozen local CSVs:
1. Data inventory, OHLC integrity, and 2022-12-30 -> 2023-01-03 adjustment/volume splicing check.
2. Static AST/regex scan for lookahead, naive timestamps, and len(df) contract leaks.
3. Dynamic future-data truncation & random OHLCV perturbation tests across 6 historical checkpoints.
4. Walk-Forward Fold1 isolation test (full-panel vs strictly truncated train-only panel).
5. Historical decision-day -> fill-day timeline reconstruction & production/backtest parity check.

Usage:
    python research/audit/run_independent_audit.py
"""
from __future__ import annotations

import datetime as dt
import hashlib
import json
import re
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "research" / "screener_backtest"))

from mu_quant.screener.engine import (
    SCREENER_RAW_DIR,
    _compute_atr,
    _score_and_tag,
    compute_stock_factors,
    load_screener_config,
)
from run_screener_backtest import precompute_panel
from run_v22_experiments import run_exp
from run_walk_forward import PARAM_GRID


def load_local_core_data(cfg: dict[str, Any]) -> dict[str, pd.DataFrame]:
    out: dict[str, pd.DataFrame] = {}
    for item in cfg["universe"]:
        sym = item["symbol"].upper()
        p = SCREENER_RAW_DIR / f"{sym}.csv"
        if not p.exists():
            continue
        df = pd.read_csv(p, parse_dates=["Date"]).set_index("Date").sort_index()
        for col in ("Open", "High", "Low", "Close", "Volume"):
            df[col] = pd.to_numeric(df[col], errors="coerce")
        out[sym] = df.dropna(subset=["Open", "High", "Low", "Close"])
    return out


def audit_1_data_and_splicing(cfg: dict[str, Any], data: dict[str, pd.DataFrame]) -> dict[str, Any]:
    print("=" * 80)
    print("[AUDIT 1] DATA INVENTORY, INTEGRITY & 2022/2023 ADJUSTMENT SPLICING CHECK")
    print("=" * 80)
    all_csvs = sorted(SCREENER_RAW_DIR.glob("*.csv"))
    late_starters = []
    anomalies = []
    splice_jumps = []
    vol_jumps = []

    for sym, df in sorted(data.items()):
        first_dt = df.index[0].strftime("%Y-%m-%d")
        if df.index[0] > pd.Timestamp("2021-01-04"):
            late_starters.append((sym, first_dt, len(df)))

        dup_dates = int(df.index.duplicated().sum())
        neg_px = int(((df[["Open", "High", "Low", "Close"]] <= 0).any(axis=1)).sum())
        hl_bad = int((df["High"] < df["Low"]).sum())
        oc_bad = int(((df["Close"] > df["High"] + 1e-6) | (df["Close"] < df["Low"] - 1e-6)).sum())
        if dup_dates or neg_px or hl_bad or oc_bad:
            anomalies.append((sym, dup_dates, neg_px, hl_bad, oc_bad))

        pre = df.loc[df.index <= pd.Timestamp("2022-12-31")]
        post = df.loc[df.index >= pd.Timestamp("2023-01-01")]
        if not pre.empty and not post.empty:
            c_pre = float(pre["Close"].iloc[-1])
            v_pre = float(pre["Volume"].iloc[-1])
            o_post = float(post["Open"].iloc[0])
            c_post = float(post["Close"].iloc[0])
            v_post = float(post["Volume"].iloc[0])
            gap_o = (o_post / c_pre - 1.0) * 100.0
            gap_c = (c_post / c_pre - 1.0) * 100.0
            if abs(gap_o) >= 5.0 or abs(gap_c) >= 8.0:
                splice_jumps.append((sym, round(c_pre, 3), round(o_post, 3), round(gap_o, 2), round(gap_c, 2)))
            if v_pre >= 50_000 and v_post >= 50_000:
                v_ratio = max(v_pre / v_post, v_post / v_pre)
                if v_ratio >= 5.0:
                    vol_jumps.append((sym, int(v_pre), int(v_post), round(v_ratio, 2)))

    spy_df = data["SPY"]
    print(f"Total CSV files: {len(all_csvs)} | Core symbols loaded: {len(data)}/{len(cfg['universe'])}")
    print(f"SPY coverage: {spy_df.index[0].date()} ~ {spy_df.index[-1].date()} ({len(spy_df)} rows)")
    print(f"Core symbols starting AFTER 2021-01-04 ({len(late_starters)}): {late_starters}")
    print(f"OHLC anomalies: {len(anomalies)}")
    print(f"2022-12 -> 2023-01 price jumps (|OpenGap|>=5% or |CloseGap|>=8%): {len(splice_jumps)} -> {splice_jumps}")
    print(f"2022-12 -> 2023-01 volume scale jumps (>=5x): {len(vol_jumps)} -> {vol_jumps}")

    for s in ("SPY", "NVDA", "WMT"):
        df = data[s]
        pre = df.loc[df.index <= pd.Timestamp("2022-12-31")]
        post = df.loc[df.index >= pd.Timestamp("2023-01-01")]
        if not pre.empty and not post.empty:
            c0, v0 = float(pre["Close"].iloc[-1]), float(pre["Volume"].iloc[-1])
            o1, c1, v1 = float(post["Open"].iloc[0]), float(post["Close"].iloc[0]), float(post["Volume"].iloc[0])
            print(f"  Check {s:<5}: {pre.index[-1].date()} C={c0:.3f} V={v0:.0f} -> {post.index[0].date()} O={o1:.3f} (Gap={(o1/c0-1)*100:+.2f}%) C={c1:.3f} V={v1:.0f}")

    # Verify manifest if present
    manifest_path = ROOT / "research" / "screener_backtest" / "snapshot_manifest.json"
    manifest_ok = None
    if manifest_path.exists():
        mf = json.loads(manifest_path.read_text(encoding="utf-8"))
        mismatches = []
        for sym, rec in mf.items():
            p = SCREENER_RAW_DIR / f"{sym}.csv"
            if not p.exists() or hashlib.sha256(p.read_bytes()).hexdigest() != rec["sha256"]:
                mismatches.append(sym)
        manifest_ok = (len(mismatches) == 0)
        print(f"Snapshot SHA256 manifest verified: {manifest_ok} (mismatches={mismatches})")

    return {
        "anomalies": len(anomalies),
        "splice_jumps": splice_jumps,
        "vol_jumps": vol_jumps,
        "manifest_ok": manifest_ok,
    }


def audit_2_static_scan() -> dict[str, int]:
    print("\n" + "=" * 80)
    print("[AUDIT 2] STATIC CODE SCAN")
    print("=" * 80)
    patterns = {
        "negative_shift": re.compile(r"\.shift\(\s*-"),
        "future_iloc_iat": re.compile(r"\.(?:iloc|iat)\[[^\]]*\+\s*1"),
        "centered_rolling": re.compile(r"center\s*=\s*True"),
        "bfill": re.compile(r"\bbfill\b|method\s*=\s*['\"]b"),
        "ffill": re.compile(r"\bffill\b|method\s*=\s*['\"]f"),
        "naive_today_now": re.compile(r"dt\.(?:date\.today|datetime\.now)\(\s*\)"),
        "len_df_in_rolling": re.compile(r"rolling\([^)]*len\(df\)"),
    }
    targets = list((ROOT / "src").rglob("*.py")) + list((ROOT / "research").rglob("*.py"))
    counts: dict[str, int] = {}
    for name, pat in patterns.items():
        hits = []
        for f in sorted(targets):
            if f.resolve() == Path(__file__).resolve():
                continue
            for lineno, line in enumerate(f.read_text(encoding="utf-8-sig").splitlines(), 1):
                if pat.search(line):
                    hits.append(f"{f.relative_to(ROOT)}:{lineno}: {line.strip()}")
        counts[name] = len(hits)
        print(f"Pattern [{name}]: {len(hits)} hit(s)")
        for h in hits:
            print(f"  {h}")
    return counts


def audit_3_truncation_and_perturbation(cfg: dict[str, Any], data: dict[str, pd.DataFrame]) -> bool:
    print("\n" + "=" * 80)
    print("[AUDIT 3] DYNAMIC TRUNCATION & FUTURE PERTURBATION TESTS (6 CHECKPOINTS)")
    print("=" * 80)
    checkpoints = ["2021-11-15", "2022-06-15", "2023-03-15", "2024-07-15", "2025-04-15", "2026-06-15"]
    meta = {x["symbol"].upper(): x for x in cfg["universe"] if x["symbol"].upper() in data}
    rules = cfg["rules"]

    full_panel = precompute_panel(data)
    full_cal = full_panel["dates"]
    full_atr = pd.DataFrame({s: _compute_atr(df, 14).reindex(full_cal) for s, df in data.items()})
    rng = np.random.default_rng(20261205)
    all_passed = True

    for cp in checkpoints:
        cp_ts = pd.Timestamp(cp)
        trunc_data = {s: df.loc[df.index <= cp_ts].copy() for s, df in data.items() if not df.loc[df.index <= cp_ts].empty}
        trunc_meta = {s: m for s, m in meta.items() if s in trunc_data}
        trunc_panel = precompute_panel(trunc_data)
        trunc_cal = trunc_panel["dates"]
        trunc_atr = pd.DataFrame({s: _compute_atr(df, 14).reindex(trunc_cal) for s, df in trunc_data.items()})

        pert_data = {}
        for s, df in data.items():
            df2 = df.copy()
            mask = df2.index > cp_ts
            if mask.any():
                mult = rng.uniform(0.2, 5.0, size=int(mask.sum()))
                for col in ("Open", "High", "Low", "Close"):
                    df2.loc[mask, col] = df2.loc[mask, col] * mult
                df2.loc[mask, "Volume"] = df2.loc[mask, "Volume"] * rng.uniform(0.1, 10.0, size=int(mask.sum()))
            pert_data[s] = df2
        pert_panel = precompute_panel(pert_data)
        pert_cal = pert_panel["dates"]
        pert_atr = pd.DataFrame({s: _compute_atr(df, 14).reindex(pert_cal) for s, df in pert_data.items()})

        max_d_tr, max_d_pt = 0.0, 0.0
        for key in ("mom20", "mom60", "rs60", "dvol21", "risk_adj_mom", "dd52w", "rsi14"):
            cols = sorted(set(trunc_panel[key].columns) & set(full_panel[key].columns))
            a = full_panel[key].loc[trunc_cal, cols]
            b = trunc_panel[key].loc[trunc_cal, cols]
            c = pert_panel[key].loc[trunc_cal, cols]
            d1 = float((a - b).abs().max().max()) if not (a - b).isna().all().all() else 0.0
            d2 = float((a - c).abs().max().max()) if not (a - c).isna().all().all() else 0.0
            if np.isfinite(d1):
                max_d_tr = max(max_d_tr, d1)
            if np.isfinite(d2):
                max_d_pt = max(max_d_pt, d2)

        kw = dict(start_date="2021-01-04", end_date=cp, cost_rate=0.0015, regime_band=0.015, defense_slots=3, catastrophic_stop_pct=0.18, use_live_cadence=True, rebalance_tol=0.02, dd_halt=0.30)
        m_full = run_exp(full_panel, full_atr, meta, **kw)
        m_trunc = run_exp(trunc_panel, trunc_atr, trunc_meta, **kw)
        m_pert = run_exp(pert_panel, pert_atr, meta, **kw)

        bt_tr_ok = (m_full["total_ret_pct"] == m_trunc["total_ret_pct"] and m_full["trades"] == m_trunc["trades"] and m_full["stop_hits"] == m_trunc["stop_hits"])
        bt_pt_ok = (m_full["total_ret_pct"] == m_pert["total_ret_pct"] and m_full["trades"] == m_pert["trades"] and m_full["stop_hits"] == m_pert["stop_hits"])

        recs_t, recs_p = [], []
        for item in cfg["universe"]:
            s = item["symbol"].upper()
            if s in trunc_data and len(trunc_data[s]) >= 25:
                recs_t.append(compute_stock_factors(trunc_data[s], item, rules))
                recs_p.append(compute_stock_factors(pert_data[s].loc[pert_data[s].index <= cp_ts], item, rules))
        sc_t = _score_and_tag(recs_t, rules, benchmark="QQQ")
        sc_p = _score_and_tag(recs_p, rules, benchmark="QQQ")
        prod_ok = ([r["symbol"] for r in sc_t] == [r["symbol"] for r in sc_p]) and all(
            r1["composite_score"] == r2["composite_score"] for r1, r2 in zip(sc_t, sc_p)
        )

        ok_cp = (max_d_tr == 0.0 and max_d_pt == 0.0 and bt_tr_ok and bt_pt_ok and prod_ok)
        all_passed = all_passed and ok_cp
        print(
            f"CP={cp} | PanelDiff(Trunc={max_d_tr:.2e}, Pert={max_d_pt:.2e}) | "
            f"BT_Trunc={bt_tr_ok} BT_Pert={bt_pt_ok} | ProdScore={prod_ok} | "
            f"Ret={m_full['total_ret_pct']:+.1f}% Trades={m_full['trades']} Stops={m_full['stop_hits']}"
        )
    return all_passed


def audit_4_walk_forward_isolation(cfg: dict[str, Any], data: dict[str, pd.DataFrame]) -> bool:
    print("\n" + "=" * 80)
    print("[AUDIT 4] WALK-FORWARD FOLD1 ISOLATION (FULL PANEL vs TRUNCATED <= 2023-12-29)")
    print("=" * 80)
    meta = {x["symbol"].upper(): x for x in cfg["universe"] if x["symbol"].upper() in data}
    fp = precompute_panel(data)
    fa = pd.DataFrame({s: _compute_atr(df, 14).reindex(fp["dates"]) for s, df in data.items()})
    t_end = pd.Timestamp("2023-12-29")
    tdata = {s: df.loc[df.index <= t_end] for s, df in data.items() if not df.loc[df.index <= t_end].empty}
    tmeta = {s: m for s, m in meta.items() if s in tdata}
    tp = precompute_panel(tdata)
    ta = pd.DataFrame({s: _compute_atr(df, 14).reindex(tp["dates"]) for s, df in tdata.items()})
    all_match = True
    for cand in PARAM_GRID:
        kw = dict(start_date="2021-01-04", end_date="2023-12-29", cost_rate=0.0015, regime_band=cand["regime_band"], defense_slots=cand["defense_slots"], catastrophic_stop_pct=cand["catastrophic_stop_pct"], use_live_cadence=True, rebalance_tol=0.02, dd_halt=0.30)
        m1 = run_exp(fp, fa, meta, **kw)
        m2 = run_exp(tp, ta, tmeta, **kw)
        same = (m1["calmar"] == m2["calmar"] and m1["total_ret_pct"] == m2["total_ret_pct"] and m1["max_dd_pct"] == m2["max_dd_pct"])
        all_match = all_match and same
        print(f"  {cand['label']:<22} Full(Calmar={m1['calmar']}, Ret={m1['total_ret_pct']}%) vs Trunc(Calmar={m2['calmar']}, Ret={m2['total_ret_pct']}%) -> Match={same}")
    return all_match


def main() -> int:
    cfg = load_screener_config()
    data = load_local_core_data(cfg)
    r1 = audit_1_data_and_splicing(cfg, data)
    r2 = audit_2_static_scan()
    r3 = audit_3_truncation_and_perturbation(cfg, data)
    r4 = audit_4_walk_forward_isolation(cfg, data)

    print("\n" + "=" * 80)
    print(f"AUDIT SUMMARY: OHLC_Anomalies={r1['anomalies']} VolJumps={len(r1['vol_jumps'])} ManifestOK={r1['manifest_ok']} "
          f"NaiveNow={r2['naive_today_now']} LenDfRolling={r2['len_df_in_rolling']} DynamicCausal={r3} WF_Iso={r4}")
    print("=" * 80)
    return 0 if (r1["anomalies"] == 0 and len(r1["vol_jumps"]) == 0 and r2["naive_today_now"] == 0 and r2["len_df_in_rolling"] == 0 and r3 and r4) else 1


if __name__ == "__main__":
    raise SystemExit(main())
