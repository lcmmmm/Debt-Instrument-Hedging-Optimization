# plotter.py
from __future__ import annotations

from typing import Dict

import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter
from matplotlib.dates import MonthLocator, DateFormatter
import pandas as pd

from backtester import BacktestResult


def _money_formatter(x, pos):
    x = float(x)
    if abs(x) >= 1_000_000:
        return f"{x / 1_000_000:.0f}M"
    elif abs(x) >= 1_000:
        return f"{x / 1_000:.0f}K"
    else:
        return f"{x:.0f}"


def _perf_from_net_pnl(res: BacktestResult) -> dict:
    net = res.net_pnl
    net = pd.Series(net).copy()
    net.index = pd.to_datetime(net.index)
    net = net.sort_index().astype(float)

    if net.empty:
        return {
            "ann_sharpe": 0.0,
            "max_drawdown": 0.0,
            "hit_ratio": 0.0,
            "volatility": 0.0,
            "mean_daily_pnl": 0.0,
        }

    daily_mean = float(net.mean())
    daily_std = float(net.std(ddof=0))

    if daily_std == 0.0:
        ann_sharpe = 0.0
        volatility = 0.0
    else:
        ann_sharpe = (daily_mean / daily_std) * (252 ** 0.5)
        volatility = daily_std * (252 ** 0.5)

    cum = net.cumsum()
    dd = cum - cum.cummax()
    max_dd = float(dd.min())

    hit_ratio = float((net > 0.0).mean())
    mean_daily_pnl = float(net.mean())

    return {
        "ann_sharpe": float(ann_sharpe),
        "max_drawdown": float(max_dd),
        "hit_ratio": float(hit_ratio),
        "volatility": float(volatility),
        "mean_daily_pnl": float(mean_daily_pnl),
    }


def plot_backtest_overview(
    results_for_plot: Dict[str, BacktestResult],
    out_path: str = "ELN_backtest_overview.png",
) -> None:

    if not results_for_plot:
        raise ValueError("results_for_plot 為空，無法繪圖。")

    # 名稱標準化
    NAME_MAP = {
        "Baseline": "Baseline",
        "FullyHedge": "Fully Hedge",
        "Fully Hedge": "Fully Hedge",
        "Baseline+20%": "Baseline +20%",
        "Baseline+50%": "Baseline +50%",
        "Baseline-20%": "Baseline -20%",
        "Fixed+20%": "Baseline +20%",
        "Fixed+50%": "Baseline +50%",
        "Fixed-20%": "Baseline -20%",
        "Fixed +20%": "Baseline +20%",
        "Fixed +50%": "Baseline +50%",
        "Fixed -20%": "Baseline -20%",
        "Optimized": "Optimized",
    }

    COLOR_MAP = {
        "Baseline": "black",
        "Fully Hedge": "blue",
        "Baseline +20%": "orange",
        "Baseline +50%": "purple",
        "Baseline -20%": "gray",
        "Optimized": "red",
    }

    SKIP_NORMALIZED = {
        "baseline+20%",
        "baseline+50%",
        "baseline-20%",
        "fixed+20%",
        "fixed+50%",
        "fixed-20%",
    }

    plot_indices = []
    for raw_label, res in results_for_plot.items():
        norm_label = raw_label.replace(" ", "").lower()
        if norm_label in SKIP_NORMALIZED:
            continue
        idx = pd.to_datetime(pd.Series(res.net_pnl).index)
        if len(idx) > 0:
            plot_indices.append(pd.DatetimeIndex(idx))

    all_dates = plot_indices[0]
    for idx in plot_indices[1:]:
        all_dates = all_dates.union(idx)

    dates = all_dates.sort_values()

    if "Baseline" in results_for_plot:
        eln_source_res = results_for_plot["Baseline"]
    else:
        eln_source_res = next(iter(results_for_plot.values()))

    fig = plt.figure(figsize=(16, 9))

    ax_net = fig.add_subplot(2, 2, 1)   # 左上：Net PnL
    ax_eln = fig.add_subplot(2, 2, 2)   # 右上：ELN only
    ax_hedge = fig.add_subplot(2, 2, 3) # 左下：Hedge PnL
    ax_table = fig.add_subplot(2, 2, 4) # 右下：表格

    x_locator = MonthLocator(interval=2)
    x_formatter = DateFormatter("%Y-%m")

    for ax in (ax_net, ax_eln, ax_hedge):
        ax.xaxis.set_major_locator(x_locator)
        ax.xaxis.set_major_formatter(x_formatter)
        ax.tick_params(axis="x")

    # 左上：Net PnL Over Time
    for raw_label, res in results_for_plot.items():
        norm_label = raw_label.replace(" ", "").lower()
        if norm_label in SKIP_NORMALIZED:
            continue

        label = NAME_MAP.get(raw_label, raw_label)

        net_daily = pd.Series(res.net_pnl).copy()
        net_daily.index = pd.to_datetime(net_daily.index)
        net_daily = net_daily.sort_index().reindex(dates).fillna(0.0)
        net_cum = net_daily.cumsum()

        color = COLOR_MAP.get(label, None)
        ax_net.plot(dates, net_cum, label=label, color=color)

    ax_net.set_title("Net PnL Over Time", fontweight="bold")
    ax_net.set_xlabel("Date")
    ax_net.set_ylabel("Cumulative Net PnL ($)")
    ax_net.yaxis.set_major_formatter(FuncFormatter(_money_formatter))
    ax_net.legend(
        loc="lower left",
        framealpha=0.8,
        fontsize=8,
        handlelength=1.2,
        markerscale=0.8,
        borderpad=0.3,
    )
    ax_net.grid(True, linestyle="--", alpha=0.3)

    # 右上：ELN PnL Over Time
    eln_daily = pd.Series(eln_source_res.eln_pnl).copy()
    eln_daily.index = pd.to_datetime(eln_daily.index)
    eln_daily = eln_daily.sort_index().reindex(dates).fillna(0.0)
    eln_cum = eln_daily.cumsum().reindex(dates).ffill()

    ax_eln.plot(dates, eln_cum, color="green")
    ax_eln.set_title("ELN PnL Over Time", fontweight="bold")
    ax_eln.set_xlabel("Date")
    ax_eln.set_ylabel("Cumulative ELN PnL ($)")
    ax_eln.yaxis.set_major_formatter(FuncFormatter(_money_formatter))
    ax_eln.grid(True, linestyle="--", alpha=0.3)

    # 左下：Hedge PnL Over Time
    for raw_label, res in results_for_plot.items():
        norm_label = raw_label.replace(" ", "").lower()
        if norm_label in SKIP_NORMALIZED:
            continue

        label = NAME_MAP.get(raw_label, raw_label)

        hedge_daily = pd.Series(res.hedge_pnl).copy()
        hedge_daily.index = pd.to_datetime(hedge_daily.index)
        hedge_daily = hedge_daily.sort_index().reindex(dates).fillna(0.0)
        hedge_cum = hedge_daily.cumsum().reindex(dates).ffill()

        color = COLOR_MAP.get(label, None)
        ax_hedge.plot(dates, hedge_cum, label=label, color=color)


    ax_hedge.set_title("Hedge PnL Over Time", fontweight="bold")
    ax_hedge.set_xlabel("Date")
    ax_hedge.set_ylabel("Cumulative Hedge PnL ($)")
    ax_hedge.yaxis.set_major_formatter(FuncFormatter(_money_formatter))
    ax_hedge.legend(
        loc="lower left",
        framealpha=0.8,
        fontsize=8,
        handlelength=1.2,
        markerscale=0.8,
        borderpad=0.3,
    )
    ax_hedge.grid(True, linestyle="--", alpha=0.3)

    # 右下：Strategy Summary 表格
    strategy_names = []
    table_data = []

    for raw_label, res in results_for_plot.items():
        norm_label = raw_label.replace(" ", "").lower()
        if norm_label in SKIP_NORMALIZED:
            continue

        label = NAME_MAP.get(raw_label, raw_label)

        net_s = pd.Series(res.net_pnl).copy()
        net_s.index = pd.to_datetime(net_s.index)
        net_s = net_s.sort_index().astype(float)

        eln_s = pd.Series(res.eln_pnl).copy()
        eln_s.index = pd.to_datetime(eln_s.index)
        eln_s = eln_s.sort_index().astype(float)

        hedge_s = pd.Series(res.hedge_pnl).copy()
        hedge_s.index = pd.to_datetime(hedge_s.index)
        hedge_s = hedge_s.sort_index().astype(float)

        eln_total = float(eln_s.sum())
        net_total = float(net_s.sum())
        hedge_total = float(hedge_s.sum())

        perf = _perf_from_net_pnl(
            BacktestResult(
                backtest_start=pd.to_datetime(net_s.index.min()) if len(net_s) > 0 else pd.Timestamp("1970-01-01"),
                backtest_end=pd.to_datetime(net_s.index.max()) if len(net_s) > 0 else pd.Timestamp("1970-01-01"),
                eln_pnl=eln_s,
                hedge_pnl=hedge_s,
                net_pnl=net_s,
                ratio_df=res.ratio_df,
                adj_df=res.adj_df,
                window_summaries=res.window_summaries,
                train_metrics=res.train_metrics,
                test_metrics=res.test_metrics,
                overall_metrics=res.overall_metrics,
                overall_pnl=res.overall_pnl,
                overall_sharpe=res.overall_sharpe,
                overall_max_dd=res.overall_max_dd,
                n_trades=res.n_trades,
                hit_ratio=res.hit_ratio,
                volatility=res.volatility,
            )
        )
        
        strategy_names.append(label)
        table_data.append(
            [
                f"{net_total:,.0f}",
                f"{hedge_total:,.0f}",
                f"{eln_total:,.0f}",
                f"{perf['ann_sharpe']:.2f}",
                f"{perf['max_drawdown']:,.0f}",
                f"{perf['hit_ratio']:.2%}",
                f"{perf['volatility']:,.0f}",
                f"{perf['mean_daily_pnl']:,.0f}",
            ]
        )

    col_labels = [
        "Strategy",
        "Net PnL",
        "Hedge PnL",
        "ELN PnL",
        "Sharpe",
        "Max DD",
        "Hit Ratio",
        "Volatility",
        "MDPL", 
    ]

    ax_table.axis("off")
    table = ax_table.table(
        cellText=[[strategy_names[i]] + row for i, row in enumerate(table_data)],
        colLabels=col_labels,
        loc="center",
        cellLoc="center",
    )

    table.auto_set_font_size(False)
    table.set_fontsize(9)
    table.scale(1.15, 1.8)

    for (row, col), cell in table.get_celld().items():
        if row == 0:
            cell.set_fontsize(10)
            cell.set_text_props(weight="bold")

    ax_table.set_title("Strategy Summary", pad=10, fontsize=12, fontweight="bold")

    fig.suptitle("ELN Hedging Backtest Results", fontsize=16, fontweight="bold")
    fig.tight_layout(rect=[0, 0.02, 1, 0.96])

    # fig = plt.figure(figsize=(18, 9))
    fig.savefig(out_path, dpi=150)
    plt.close(fig)