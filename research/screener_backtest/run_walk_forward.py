"""Strict Expanding-Window Walk-Forward Out-of-Sample (OOS) Validation Pipeline.

Rules:
1. For each fold, candidate parameter combinations are evaluated ONLY on the training window (<= train_end).
2. The single best parameter set (by Calmar ratio with MaxDD > -35% guardrail) is frozen and evaluated blind on the
   strictly unseen next-year OOS window (test_start ~ test_end). Test data NEVER participates in parameter selection.
3. Evaluates BOTH:
   - Pool A: Full 44-asset core pool (explicitly tagged with survivorship bias).
   - Pool B: Mature Large-Cap Control Pool (strictly pre-2021 listed mega-cap equities & sector ETFs; strips out
     post-2021 IPOs and hyper-growth small/mid-cap 2024 outliers to isolate pure strategy-skeleton OOS alpha).
"""
from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from mu_quant.screener.engine import _compute_atr, load_screener_config
from run_screener_backtest import _calc_metrics, fetch_long_history, precompute_panel
from run_v22_experiments import run_exp

FOLDS = [
    {"name": "Fold1_OOS_2024", "train_start": "2021-01-04", "train_end": "2023-12-29", "test_start": "2024-01-02", "test_end": "2024-12-31"},
    {"name": "Fold2_OOS_2025", "train_start": "2021-01-04", "train_end": "2024-12-31", "test_start": "2025-01-02", "test_end": "2025-12-31"},
    {"name": "Fold3_OOS_2026YTD", "train_start": "2021-01-04", "train_end": "2025-12-31", "test_start": "2026-01-02", "test_end": None},
]

# Small, clean, pre-registered candidate grid (zero post-hoc cherry-picking)
PARAM_GRID = [
    {"label": "band0.0_def2_nostop",  "regime_band": 0.000, "defense_slots": 2, "catastrophic_stop_pct": None},
    {"label": "band1.5_def2_nostop",  "regime_band": 0.015, "defense_slots": 2, "catastrophic_stop_pct": None},
    {"label": "band1.5_def3_nostop",  "regime_band": 0.015, "defense_slots": 3, "catastrophic_stop_pct": None},
    {"label": "band1.5_def3_stop18",  "regime_band": 0.015, "defense_slots": 3, "catastrophic_stop_pct": 0.18},
    {"label": "band1.5_def3_stop22",  "regime_band": 0.015, "defense_slots": 3, "catastrophic_stop_pct": 0.22},
]

# Symbols excluded in Pool B (post-2021 IPOs + 2024 extreme small/mid-cap theme winners)
POOL_B_EXCLUDE = {
    "ARM", "GEV", "OKLO", "PLTR", "APP", "RKLB", "ASTS", "MSTR",
    "HOOD", "COIN", "SOFI", "NU", "VST", "CEG",
}


def _eval_pool(pool_name: str, data: dict[str, pd.DataFrame], meta: dict[str, dict[str, Any]]) -> dict[str, Any]:
    panel = precompute_panel(data)
    cal = panel["dates"]
    atr_df = pd.DataFrame({s: _compute_atr(df, 14).reindex(cal) for s, df in data.items()})

    folds_out: list[dict[str, Any]] = []
    oos_yearly_rets: list[float] = []
    spy_yearly_rets: list[float] = []
    qqq_yearly_rets: list[float] = []

    print(f"\n================ {pool_name} ({len(meta)} symbols) ================")
    for fold in FOLDS:
        best_cfg = None
        best_train = None
        best_score = -1e9
        for cand in PARAM_GRID:
            m_tr = run_exp(
                panel, atr_df, meta,
                start_date=fold["train_start"],
                end_date=fold["train_end"],
                cost_rate=0.0015,
                regime_band=cand["regime_band"],
                defense_slots=cand["defense_slots"],
                catastrophic_stop_pct=cand["catastrophic_stop_pct"],
                use_live_cadence=True,
                rebalance_tol=0.02,
                dd_halt=0.30,
            )
            # Selection objective strictly on training window: Calmar (penalize MaxDD < -35%)
            sc = m_tr["calmar"] - (2.0 if m_tr["max_dd_pct"] < -35.0 else 0.0)
            if sc > best_score:
                best_score = sc
                best_cfg = cand
                best_train = m_tr

        assert best_cfg is not None and best_train is not None
        # Blind OOS evaluation on strictly unseen test window
        m_oos = run_exp(
            panel, atr_df, meta,
            start_date=fold["test_start"],
            end_date=fold["test_end"],
            cost_rate=0.0015,
            regime_band=best_cfg["regime_band"],
            defense_slots=best_cfg["defense_slots"],
            catastrophic_stop_pct=best_cfg["catastrophic_stop_pct"],
            use_live_cadence=True,
            rebalance_tol=0.02,
            dd_halt=0.30,
        )
        # Benchmark on exact same OOS dates
        t_start = pd.Timestamp(fold["test_start"])
        t_end = pd.Timestamp(fold["test_end"]) if fold["test_end"] else cal[-1]
        spy_s = panel["close"]["SPY"].loc[t_start:t_end].dropna()
        qqq_s = panel["close"]["QQQ"].loc[t_start:t_end].dropna()
        spy_ret = round((spy_s.iloc[-1] / spy_s.iloc[0] - 1.0) * 100.0, 1)
        qqq_ret = round((qqq_s.iloc[-1] / qqq_s.iloc[0] - 1.0) * 100.0, 1)

        oos_yearly_rets.append(m_oos["total_ret_pct"])
        spy_yearly_rets.append(spy_ret)
        qqq_yearly_rets.append(qqq_ret)

        folds_out.append({
            "fold": fold["name"],
            "train_window": f"{fold['train_start']} ~ {fold['train_end']}",
            "test_window": f"{fold['test_start']} ~ {fold['test_end'] or str(cal[-1].date())}",
            "selected_on_train": best_cfg["label"],
            "train_cagr_pct": best_train["cagr_pct"],
            "train_max_dd_pct": best_train["max_dd_pct"],
            "train_calmar": best_train["calmar"],
            "oos_ret_pct": m_oos["total_ret_pct"],
            "oos_max_dd_pct": m_oos["max_dd_pct"],
            "oos_sharpe": m_oos["sharpe"],
            "oos_trades": m_oos["trades"],
            "oos_spy_ret_pct": spy_ret,
            "oos_qqq_ret_pct": qqq_ret,
        })
        print(
            f"{fold['name']:<18} | TrainBest={best_cfg['label']:<20} (TrCalmar={best_train['calmar']:.2f}) | "
            f"OOS Ret={m_oos['total_ret_pct']:>+6.1f}% DD={m_oos['max_dd_pct']:>6.1f}% Sh={m_oos['sharpe']:>5.2f} | "
            f"SPY={spy_ret:>+5.1f}% QQQ={qqq_ret:>+5.1f}%"
        )

    # Compounded 3-fold OOS cumulative return (2024 ~ 2026 YTD)
    comp_oos = 1.0
    comp_spy = 1.0
    comp_qqq = 1.0
    for r, rs, rq in zip(oos_yearly_rets, spy_yearly_rets, qqq_yearly_rets):
        comp_oos *= (1.0 + r / 100.0)
        comp_spy *= (1.0 + rs / 100.0)
        comp_qqq *= (1.0 + rq / 100.0)

    summary = {
        "pool": pool_name,
        "symbols_count": len(meta),
        "oos_compounded_ret_pct": round((comp_oos - 1.0) * 100.0, 1),
        "spy_compounded_ret_pct": round((comp_spy - 1.0) * 100.0, 1),
        "qqq_compounded_ret_pct": round((comp_qqq - 1.0) * 100.0, 1),
        "worst_fold_dd_pct": min(f["oos_max_dd_pct"] for f in folds_out),
        "folds": folds_out,
    }
    print(
        f"-> Compounded OOS (2024-2026YTD): Strategy={summary['oos_compounded_ret_pct']:+.1f}% | "
        f"SPY={summary['spy_compounded_ret_pct']:+.1f}% | QQQ={summary['qqq_compounded_ret_pct']:+.1f}% | "
        f"WorstFoldDD={summary['worst_fold_dd_pct']:.1f}%"
    )
    return summary


def main() -> None:
    cfg = load_screener_config()
    full_data = fetch_long_history(cfg, offline_only=True)
    meta_a = {x["symbol"].upper(): x for x in cfg["universe"] if x["symbol"].upper() in full_data}
    meta_b = {s: m for s, m in meta_a.items() if s not in POOL_B_EXCLUDE}
    data_b = {s: full_data[s] for s in meta_b}

    out = {
        "methodology": "Expanding-window Walk-Forward (strict train-only selection by Calmar -> blind next-year OOS test, LiveAligned 14-calendar-day cadence + daily MA200/regime emergency exit, 15bp/side cost)",
        "pool_A_core44": _eval_pool("Pool_A_Core44 (含静态池幸存者偏差)", full_data, meta_a),
        "pool_B_mature_largecap": _eval_pool("Pool_B_MatureLargeCap (剔除后期IPO与2024极端小盘)", data_b, meta_b),
    }
    out_path = Path(__file__).resolve().parent / "walk_forward_results.json"
    out_path.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\nSaved Walk-Forward results -> {out_path}")


if __name__ == "__main__":
    main()
