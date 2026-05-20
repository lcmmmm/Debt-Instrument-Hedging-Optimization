from __future__ import annotations

import copy
import sys
import time
import warnings
from typing import Dict, List, Tuple, Optional

import pandas as pd
from tqdm import tqdm
from openpyxl.styles import Font, PatternFill

from setting_loader import load_settings, Settings
from data_loader import load_market_data, MarketData
from backtester import (
    run_backtest,
    BacktestResult,
    build_hedge_detail_df,
    _calc_perf_metrics,
    _build_rolling_windows,
)
from optimizer import (
    optimize_hedge_ratios,
    HedgeOptResult,
    WFWindowResult,
    _slice_market_data,
)
from result_writer import write_backtest_results, write_hedge_detail
from plotter import plot_backtest_overview
from fixed_ratio_hedge import update_fullyhedge_sheets


warnings.filterwarnings("ignore", message="pkg_resources is deprecated")
warnings.simplefilter(action="ignore", category=FutureWarning)
warnings.simplefilter(action="ignore", category=UserWarning)

FONT_ARIAL_11 = Font(name="Arial", size=11)
FONT_ARIAL_11_BOLD = Font(name="Arial", size=11, bold=True, color="FFFFFF")
HEADER_FILL = PatternFill(start_color="00B050", end_color="00B050", fill_type="solid")
BASELINE_HEADER_FILL = PatternFill(start_color="808080", end_color="808080", fill_type="solid")


def _compute_base_ratios(settings: Settings) -> Dict[str, float]:
    configs = settings.hedge_configs

    others_cfg = configs.get("OTHERS")
    if others_cfg is not None and others_cfg.initial_ratio is not None:
        others_ratio = float(others_cfg.initial_ratio)
    else:
        others_ratio = 0.0

    base: Dict[str, float] = {}
    for inst, cfg in configs.items():
        if cfg.initial_ratio is not None:
            base[inst] = float(cfg.initial_ratio)
        else:
            base[inst] = others_ratio

    return base


def _build_fixed_scenarios(settings: Settings) -> Dict[str, Dict[str, float]]:
    base = _compute_base_ratios(settings)
    fully_hedge = {inst: 1.0 for inst in base.keys()}

    scenarios: Dict[str, Dict[str, float]] = {}
    scenarios["Base"] = base
    scenarios["FullyHedge"] = fully_hedge
    scenarios["Base+20%"] = {k: v * 1.2 for k, v in base.items()}
    scenarios["Base+50%"] = {k: v * 1.5 for k, v in base.items()}
    scenarios["Base-20%"] = {k: v * 0.8 for k, v in base.items()}

    return scenarios


def _infer_global_first_test_date(settings: Settings, bt: BacktestResult) -> pd.Timestamp:
    dates = pd.DatetimeIndex(bt.net_pnl.index).sort_values()
    if len(dates) == 0:
        raise ValueError("bt.net_pnl 為空，無法推導 global_first_test_date。")

    tw = getattr(settings, "train_window", None)
    try:
        tw_i = int(tw) if tw is not None else None
    except Exception:
        tw_i = None

    if tw_i is not None and tw_i > 0 and tw_i < len(dates):
        return pd.Timestamp(dates[tw_i])

    return pd.Timestamp(dates[0])


def _apply_hedge_detail_to_backtest(bt: BacktestResult, hedge_detail_df: pd.DataFrame) -> None:
    if hedge_detail_df is None or hedge_detail_df.empty:
        return

    if "Date" not in hedge_detail_df.columns or "Hedge PnL" not in hedge_detail_df.columns:
        raise ValueError("hedge_detail_df 缺少必要欄位：Date / Hedge PnL")

    hp = hedge_detail_df.groupby("Date")["Hedge PnL"].sum()
    hp.index = pd.to_datetime(hp.index)
    hp = hp.sort_index()

    dates = pd.DatetimeIndex(bt.net_pnl.index)
    hp = hp.reindex(dates).fillna(0.0).astype(float)

    bt.hedge_pnl = hp
    eln = bt.eln_pnl.reindex(dates).fillna(0.0).astype(float)
    bt.net_pnl = (eln + hp).astype(float)

    n_trades = int(getattr(bt, "n_trades", 0) or 0)
    bt.overall_metrics = _calc_perf_metrics(bt.net_pnl, n_trades=n_trades)

    bt.overall_pnl = bt.overall_metrics.total_pnl
    bt.overall_sharpe = bt.overall_metrics.ann_sharpe
    bt.overall_max_dd = bt.overall_metrics.max_drawdown
    bt.hit_ratio = bt.overall_metrics.hit_ratio
    bt.volatility = bt.overall_metrics.volatility

    bt.train_metrics = bt.overall_metrics
    bt.test_metrics = bt.overall_metrics


def _has_walkforward(settings: Settings) -> bool:
    return (
        settings.train_window is not None
        and settings.test_window is not None
        and settings.train_window > 0
        and settings.test_window > 0
        and settings.backtest_start is not None
        and settings.backtest_end is not None
    )


def _build_baseline_walkforward_like_optimize(
    settings: Settings,
    md: MarketData,
) -> Tuple[BacktestResult, Optional[List[WFWindowResult]]]:
    """
    建 raw walk-forward windows 給 summary 用：
    - 每個 window 建 train_backtest / test_backtest
    - final_bt 只串接所有 test_backtest（僅供需要時使用）
    - 剩餘日期作為最後一個 train-only window，僅顯示在 Train Summary
    """
    if not _has_walkforward(settings):
        bt = run_backtest(settings, md)
        return bt, None

    price_df = md.price.copy()
    if not isinstance(price_df.index, pd.DatetimeIndex):
        price_df.index = pd.to_datetime(price_df.index)
    price_df = price_df.sort_index()

    full_dates = price_df.index
    bt_start = pd.to_datetime(settings.backtest_start) if settings.backtest_start is not None else full_dates[0]
    bt_end = pd.to_datetime(settings.backtest_end) if settings.backtest_end is not None else full_dates[-1]
    mask = (full_dates >= bt_start) & (full_dates <= bt_end)
    dates = full_dates[mask]

    if dates.empty:
        raise ValueError("在設定的 backtest_start / backtest_end 區間沒有任何價格資料。")

    train_days = int(settings.train_window)
    test_days = int(settings.test_window)

    try:
        windows_idx = _build_rolling_windows(dates, train_days, test_days)
    except ValueError:
        windows_idx = []

    if not windows_idx:
        bt = run_backtest(settings, md)
        return bt, None

    base_ratios = _compute_base_ratios(settings)

    wf_windows: List[WFWindowResult] = []
    all_net_pnl: List[pd.Series] = []
    all_eln_pnl: List[pd.Series] = []
    all_hedge_pnl: List[pd.Series] = []
    all_ratio_df: List[pd.DataFrame] = []
    all_adj_df: List[pd.DataFrame] = []
    total_trades = 0
    # last_test_end_idx = -1

    for win_id, (tr_s, tr_e, te_s, te_e) in enumerate(windows_idx, start=1):
        tr_dates = dates[tr_s: tr_e + 1]
        te_dates = dates[te_s: te_e + 1]

        tr_start, tr_end = tr_dates[0], tr_dates[-1]
        te_start, te_end = te_dates[0], te_dates[-1]

        md_train = _slice_market_data(md, tr_start, tr_end)
        train_settings = copy.deepcopy(settings)
        train_settings.backtest_start = tr_start
        train_settings.backtest_end = tr_end
        bt_train = run_backtest(train_settings, md_train)

        md_test = _slice_market_data(md, te_start, te_end)
        test_settings = copy.deepcopy(settings)
        test_settings.backtest_start = te_start
        test_settings.backtest_end = te_end
        bt_test = run_backtest(test_settings, md_test)

        wf_windows.append(
            WFWindowResult(
                window_index=win_id,
                train_start=tr_start,
                train_end=tr_end,
                test_start=te_start,
                test_end=te_end,
                best_ratios=copy.deepcopy(base_ratios),
                best_rule_params={},
                train_backtest=bt_train,
                test_backtest=bt_test,
                is_train_only_tail=False,
            )
        )

        all_net_pnl.append(bt_test.net_pnl)
        all_eln_pnl.append(bt_test.eln_pnl)
        all_hedge_pnl.append(bt_test.hedge_pnl)
        all_ratio_df.append(bt_test.ratio_df)
        all_adj_df.append(bt_test.adj_df)
        total_trades += int(bt_test.overall_metrics.n_trades)

    #     last_test_end_idx = te_e

    # tail_start_idx = last_test_end_idx + 1
    # tail_dates = dates[tail_start_idx:] if tail_start_idx < len(dates) else pd.DatetimeIndex([])

    # if len(tail_dates) > 0:
    #     tail_train_start = tail_dates[0]
    #     tail_train_end = tail_dates[-1]

    #     md_train_tail = _slice_market_data(md, tail_train_start, tail_train_end)
    #     train_settings_tail = copy.deepcopy(settings)
    #     train_settings_tail.backtest_start = tail_train_start
    #     train_settings_tail.backtest_end = tail_train_end
    #     bt_train_tail = run_backtest(train_settings_tail, md_train_tail)

    #     wf_windows.append(
    #         WFWindowResult(
    #             window_index=len(wf_windows) + 1,
    #             train_start=tail_train_start,
    #             train_end=tail_train_end,
    #             test_start=None,
    #             test_end=None,
    #             best_ratios=copy.deepcopy(base_ratios),
    #             best_rule_params={},
    #             train_backtest=bt_train_tail,
    #             test_backtest=None,
    #             is_train_only_tail=True,
    #         )
    #     )

    net_all = pd.concat(all_net_pnl).sort_index()
    eln_all = pd.concat(all_eln_pnl).sort_index()
    hedge_all = pd.concat(all_hedge_pnl).sort_index()
    ratio_all = pd.concat(all_ratio_df).sort_index()
    adj_all = pd.concat(all_adj_df).sort_index()

    net_all.index = pd.to_datetime(net_all.index)
    eln_all.index = pd.to_datetime(eln_all.index)
    hedge_all.index = pd.to_datetime(hedge_all.index)
    ratio_all.index = pd.to_datetime(ratio_all.index)
    adj_all.index = pd.to_datetime(adj_all.index)

    ratio_all = ratio_all[~ratio_all.index.duplicated(keep="last")]
    adj_all = adj_all[~adj_all.index.duplicated(keep="last")]

    overall_metrics = _calc_perf_metrics(net_all, n_trades=total_trades)

    template_bt = next(
        (w.test_backtest for w in wf_windows if w.test_backtest is not None),
        wf_windows[0].train_backtest,
    )
    final_bt = copy.deepcopy(template_bt)
    final_bt.net_pnl = net_all
    final_bt.eln_pnl = eln_all
    final_bt.hedge_pnl = hedge_all
    final_bt.ratio_df = ratio_all
    final_bt.adj_df = adj_all

    final_bt.backtest_start = pd.Timestamp(net_all.index[0])
    final_bt.backtest_end = pd.Timestamp(net_all.index[-1])

    final_bt.overall_metrics = overall_metrics
    final_bt.overall_pnl = overall_metrics.total_pnl
    final_bt.overall_sharpe = overall_metrics.ann_sharpe
    final_bt.overall_max_dd = overall_metrics.max_drawdown
    final_bt.n_trades = overall_metrics.n_trades
    final_bt.hit_ratio = overall_metrics.hit_ratio
    final_bt.volatility = overall_metrics.volatility
    final_bt.train_metrics = overall_metrics
    final_bt.test_metrics = overall_metrics

    return final_bt, wf_windows

def _build_hedge_detail_from_wf_windows(
    md: MarketData,
    wf_windows: Optional[List[WFWindowResult]],
    fallback_bt: BacktestResult,
    fallback_settings: Settings,
) -> Optional[pd.DataFrame]:
    hedge_detail_df = None

    try:
        if wf_windows:
            all_test_dates_list = []
            ratio_df_list = []

            for wf in wf_windows:
                if wf is None or wf.test_backtest is None:
                    continue

                test_dates = wf.test_backtest.net_pnl.index
                if test_dates is None or len(test_dates) == 0:
                    continue

                all_test_dates_list.append(pd.DatetimeIndex(test_dates))
                ratio_df_list.append(wf.test_backtest.ratio_df)

            if all_test_dates_list and ratio_df_list:
                all_test_dates = pd.DatetimeIndex(
                    sorted(set(pd.concat([pd.Series(d) for d in all_test_dates_list]).tolist()))
                )

                combined_ratio_df = pd.concat(ratio_df_list, axis=0).sort_index()
                combined_ratio_df = combined_ratio_df[~combined_ratio_df.index.duplicated(keep="last")]

                global_first_test_date = pd.Timestamp(wf_windows[0].test_start)

                hedge_detail_df = build_hedge_detail_df(
                    md,
                    combined_ratio_df,
                    all_test_dates,
                    global_first_test_date=global_first_test_date,
                )
        else:
            global_first_test_date = _infer_global_first_test_date(fallback_settings, fallback_bt)
            hedge_detail_df = build_hedge_detail_df(
                md,
                fallback_bt.ratio_df,
                pd.DatetimeIndex(fallback_bt.net_pnl.index),
                global_first_test_date=global_first_test_date,
            )
    except Exception as e:
        print("[WARN] 無法建立 Hedge Detail：", e)

    return hedge_detail_df

def _align_hedge_detail_daily_total_to_backtest(
    hedge_detail_df: pd.DataFrame,
    bt: BacktestResult,
    adjustment_instrument: str = "ADJUSTMENT",
) -> pd.DataFrame:
    """
    讓 Hedge Detail 每日 Hedge PnL 總和，和 bt.hedge_pnl 完全一致。
    做法：
    - 保留原本 build_hedge_detail_df 產生的各 instrument 明細
    - 每天若有差額，就補一筆 ADJUSTMENT 行
    """
    if hedge_detail_df is None or hedge_detail_df.empty:
        return hedge_detail_df

    out = hedge_detail_df.copy()
    out["Date"] = pd.to_datetime(out["Date"])

    detail_daily = out.groupby("Date")["Hedge PnL"].sum().sort_index()
    bt_daily = pd.Series(bt.hedge_pnl).copy()
    bt_daily.index = pd.to_datetime(bt_daily.index)
    bt_daily = bt_daily.sort_index().astype(float)

    all_dates = bt_daily.index.union(detail_daily.index).sort_values()
    detail_daily = detail_daily.reindex(all_dates).fillna(0.0)
    bt_daily = bt_daily.reindex(all_dates).fillna(0.0)

    diff = bt_daily - detail_daily

    extra_rows = []
    for dt, d in diff.items():
        if abs(float(d)) <= 1e-8:
            continue
        extra_rows.append(
            {
                "Date": pd.Timestamp(dt),
                "Instrument": adjustment_instrument,
                "Hedge PnL": float(d),
            }
        )

    if extra_rows:
        extra_df = pd.DataFrame(extra_rows)

        # 補齊其他欄位，避免 write_hedge_detail 時欄位不齊
        for c in out.columns:
            if c not in extra_df.columns:
                extra_df[c] = ""

        extra_df = extra_df[out.columns]
        out = pd.concat([out, extra_df], ignore_index=True)

    out = out.sort_values(["Date", "Instrument"]).reset_index(drop=True)
    return out


def main(excel_path: str = "ELN_backtest.xlsx") -> None:
    t0 = time.time()
    print("[INFO] 正在載入資料...")

    from indicator_loader import load_indicator_rule_system

    settings: Settings = load_settings(excel_path)
    settings.indicator_rule_system = load_indicator_rule_system(excel_path)

    # print(f"[DEBUG][MAIN] raw optimization_method = {repr(settings.optimization_method)}")

    md: MarketData = load_market_data(excel_path, settings)

    fixed_scenarios = _build_fixed_scenarios(settings)
    scenario_results: Dict[str, BacktestResult] = {}

    for name, ratios in tqdm(fixed_scenarios.items(), desc="Fixed Ratio", ncols=80):
        if name == "FullyHedge":
            continue

        if name == "Base":
            bt = run_backtest(settings, md)
        else:
            bt = run_backtest(settings, md, hedge_ratios_override=ratios)

        scenario_results[name] = bt

    print("[INFO] 開始執行最佳化...")

    opt_result: HedgeOptResult = optimize_hedge_ratios(settings, md)
    final_bt: BacktestResult = opt_result.best_backtest

    print("[INFO] 最佳化執行結束。")

    # ------------------------------------------------------------
    # Optimized
    # ------------------------------------------------------------
    opt_hedge_detail_df = _build_hedge_detail_from_wf_windows(
        md=md,
        wf_windows=opt_result.wf_windows,
        fallback_bt=final_bt,
        fallback_settings=settings,
    )

    if opt_hedge_detail_df is not None:
        _apply_hedge_detail_to_backtest(final_bt, opt_hedge_detail_df)

        if opt_result.wf_windows:
            for wf in opt_result.wf_windows:
                if wf is None or wf.test_backtest is None:
                    continue

                te_dates = wf.test_backtest.net_pnl.index
                if te_dates is None or len(te_dates) == 0:
                    continue

                sub = opt_hedge_detail_df[
                    (opt_hedge_detail_df["Date"] >= te_dates.min()) &
                    (opt_hedge_detail_df["Date"] <= te_dates.max())
                ].copy()

                _apply_hedge_detail_to_backtest(wf.test_backtest, sub)

    opt_start = pd.to_datetime(final_bt.net_pnl.index.min())
    opt_end = pd.to_datetime(final_bt.net_pnl.index.max())

    bt_fully_for_plot = update_fullyhedge_sheets(
        excel_path,
        align_start=opt_start,
        align_end=opt_end,
        return_bt=True,
    )

    # ------------------------------------------------------------
    # Baseline raw full-path version
    # ------------------------------------------------------------
    print("[INFO] 正在更新 Results (Baseline) 及 Hedge Detail (Baseline) 工作表...")

    baseline_sheet_name = "Results (Baseline)"
    baseline_hd_sheet_name = "Hedge Detail (Baseline)"

    baseline_bt, baseline_wf_windows = _build_baseline_walkforward_like_optimize(settings, md)

    baseline_hedge_detail_df = _build_hedge_detail_from_wf_windows(
        md=md,
        wf_windows=baseline_wf_windows,
        fallback_bt=baseline_bt,
        fallback_settings=settings,
    )

    if baseline_hedge_detail_df is not None:
        _apply_hedge_detail_to_backtest(baseline_bt, baseline_hedge_detail_df)

        if baseline_wf_windows:
            for wf in baseline_wf_windows:
                if wf is None or wf.test_backtest is None:
                    continue

                te_dates = wf.test_backtest.net_pnl.index
                if te_dates is None or len(te_dates) == 0:
                    continue

                sub = baseline_hedge_detail_df[
                    (baseline_hedge_detail_df["Date"] >= te_dates.min()) &
                    (baseline_hedge_detail_df["Date"] <= te_dates.max())
                ].copy()

                _apply_hedge_detail_to_backtest(wf.test_backtest, sub)

    scenario_results["Base"] = baseline_bt

    import result_writer as _rw

    _prev_header_fill = getattr(_rw, "HEADER_FILL", None)
    try:
        _rw.HEADER_FILL = BASELINE_HEADER_FILL

        write_backtest_results(
            excel_path,
            baseline_bt,
            wf_windows=baseline_wf_windows,
            results_sheet_name=baseline_sheet_name,
        )
    finally:
        if _prev_header_fill is not None:
            _rw.HEADER_FILL = _prev_header_fill

    write_hedge_detail(
        excel_path,
        baseline_hedge_detail_df,
        sheet_name=baseline_hd_sheet_name,
        header_fill=BASELINE_HEADER_FILL,
    )

    print("[INFO] 正在繪製圖表...")

    label_map = {
        "Base": "Baseline",
        "Base+20%": "Fixed +20%",
        "Base+50%": "Fixed +50%",
        "Base-20%": "Fixed -20%",
    }

    results_for_plot: Dict[str, BacktestResult] = {}
    for name, bt_res in scenario_results.items():
        label = label_map.get(name, name)
        results_for_plot[label] = bt_res

    results_for_plot["Fully Hedge"] = bt_fully_for_plot
    results_for_plot["Optimized"] = final_bt

    plot_backtest_overview(results_for_plot, out_path="ELN_backtest_overview.png")

    print("[INFO] 正在寫入 Excel...")

    write_backtest_results(
        excel_path,
        final_bt,
        wf_windows=opt_result.wf_windows,
    )

    if opt_hedge_detail_df is not None:
        write_hedge_detail(excel_path, opt_hedge_detail_df, sheet_name="Hedge Detail (Opt)")

    elapsed = time.time() - t0
    print(f"[INFO] 完成，執行時間：{elapsed:.1f} 秒。")


if __name__ == "__main__":
    if len(sys.argv) > 1:
        main(sys.argv[1])
    else:
        main()