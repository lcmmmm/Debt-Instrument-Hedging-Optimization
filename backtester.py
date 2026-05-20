from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Tuple, Optional

import numpy as np
import pandas as pd

from setting_loader import Settings
from data_loader import MarketData
from rule_engine import build_effective_ratio_df
# print("[DEBUG] backtester loaded from:", __file__)

DEBUG_RULES = False
DEBUG_RULES_TOP_N = 10

DEBUG_PRINT_ENABLED_RULES = False
DEBUG_PRINT_ENABLED_RULES_MAX = 50


@dataclass
class PerfMetrics:
    start_date: pd.Timestamp
    end_date: pd.Timestamp
    total_pnl: float
    ann_sharpe: float
    max_drawdown: float
    n_trades: int
    hit_ratio: float
    volatility: float


@dataclass
class WindowSummary:
    window_id: int
    side: str
    train_start: pd.Timestamp
    train_end: pd.Timestamp
    test_start: pd.Timestamp
    test_end: pd.Timestamp
    total_pnl: float
    ann_sharpe: float
    max_drawdown: float
    n_trades: int
    hit_ratio: float


@dataclass
class BacktestResult:
    backtest_start: pd.Timestamp
    backtest_end: pd.Timestamp
    eln_pnl: pd.Series
    hedge_pnl: pd.Series
    net_pnl: pd.Series
    ratio_df: pd.DataFrame
    adj_df: pd.DataFrame
    window_summaries: List[WindowSummary]
    train_metrics: PerfMetrics
    test_metrics: PerfMetrics
    overall_metrics: PerfMetrics
    overall_pnl: float
    overall_sharpe: float
    overall_max_dd: float
    n_trades: int
    hit_ratio: float
    volatility: float


def build_hedge_detail_df(
    md: MarketData,
    ratio_df: pd.DataFrame,
    dates: pd.DatetimeIndex,
    *,
    global_first_test_date: pd.Timestamp,
    prev_window_last_date: Optional[pd.Timestamp] = None,
) -> pd.DataFrame:

    price_all = md.price.copy()
    delta_all = md.delta.copy()

    if not isinstance(price_all.index, pd.DatetimeIndex):
        price_all.index = pd.to_datetime(price_all.index)
    if not isinstance(delta_all.index, pd.DatetimeIndex):
        delta_all.index = pd.to_datetime(delta_all.index)

    price_all = price_all.sort_index()
    delta_all = delta_all.sort_index()

    r = ratio_df.copy()
    if not isinstance(r.index, pd.DatetimeIndex):
        r.index = pd.to_datetime(r.index)
    r = r.sort_index()

    dates = pd.DatetimeIndex(dates).sort_values()
    prev_date = pd.Timestamp(prev_window_last_date) if prev_window_last_date is not None else None

    if prev_date is not None:
        full_dates = pd.DatetimeIndex([prev_date]).append(dates)

        price_df = price_all.reindex(full_dates)
        r_use = r.reindex(full_dates)

        delta_df = delta_all.reindex(full_dates).fillna(0.0)
        r_use = r_use.ffill().fillna(0.0)

    else:
        price_df = price_all.reindex(dates)
        delta_df = delta_all.reindex(dates).fillna(0.0)
        r_use = r.reindex(dates).ffill().fillna(0.0)

    valid_insts = [c for c in price_df.columns if c in delta_df.columns and c in r_use.columns]
    price_df = price_df[valid_insts].astype(float)
    delta_df = delta_df[valid_insts].astype(float)
    r_use = r_use[valid_insts].astype(float).fillna(0.0)

    exposure_df = delta_df * r_use
    position_df = -exposure_df.fillna(0.0)
    price_change_df = price_df.diff()
    position_change_df = position_df.diff()
    hedge_pnl_df = (position_df.shift(1) / price_df.shift(1)) * price_change_df

    if global_first_test_date in hedge_pnl_df.index:
        hedge_pnl_df.loc[global_first_test_date] = 0.0
        position_change_df.loc[global_first_test_date] = 0.0

    price_df = price_df.loc[dates]
    price_change_df = price_change_df.loc[dates]
    delta_df = delta_df.loc[dates]
    r_use = r_use.loc[dates]
    position_df = position_df.loc[dates]
    position_change_df = position_change_df.loc[dates]
    hedge_pnl_df = hedge_pnl_df.loc[dates]

    detail = pd.concat(
        [
            price_df.stack().rename("Price"),
            price_change_df.stack().rename("Price Change"),
            delta_df.stack().rename("Delta"),
            r_use.stack().rename("Hedge Ratio"),
            position_df.stack().rename("Hedge Position"),
            position_change_df.stack().rename("Position Change"),
            hedge_pnl_df.stack().rename("Hedge PnL"),
        ],
        axis=1,
    ).reset_index()

    detail.rename(columns={"level_0": "Date", "level_1": "Instrument"}, inplace=True)
    detail = detail.fillna(0.0)

    return detail


def _calc_perf_metrics(
    daily_pnl: pd.Series,
    n_trades: int = 0,
    annual_trading_days: int = 252,
) -> PerfMetrics:

    daily_pnl = daily_pnl.sort_index()

    start_date = daily_pnl.index[0]
    end_date = daily_pnl.index[-1]

    total_pnl = float(daily_pnl.sum())
    mean_pnl = float(daily_pnl.mean())
    std_pnl = float(daily_pnl.std(ddof=1))

    if std_pnl == 0:
        ann_sharpe = 0.0
        volatility = 0.0
    else:
        ann_sharpe = mean_pnl / std_pnl * np.sqrt(annual_trading_days)
        volatility = std_pnl * np.sqrt(annual_trading_days)

    cum_pnl = daily_pnl.cumsum()
    running_max = cum_pnl.cummax()
    drawdown = cum_pnl - running_max

    if drawdown.empty:
        max_drawdown = 0.0
    else:
        dd_min = float(drawdown.min())
        max_drawdown = dd_min

    hit_days = int((daily_pnl > 0).sum())
    hit_ratio = hit_days / len(daily_pnl)

    return PerfMetrics(
        start_date=start_date,
        end_date=end_date,
        total_pnl=total_pnl,
        ann_sharpe=ann_sharpe,
        max_drawdown=max_drawdown,
        n_trades=int(n_trades),
        hit_ratio=hit_ratio,
        volatility=volatility,
    )


def _compute_hedge_pnl_series(
    md: MarketData,
    hedge_ratios: Dict[str, float],
) -> Tuple[pd.Series, pd.Series, int]:

    price_df = md.price.copy()
    delta_df = md.delta.copy()

    if not isinstance(price_df.index, pd.DatetimeIndex):
        price_df.index = pd.to_datetime(price_df.index)
    if not isinstance(delta_df.index, pd.DatetimeIndex):
        delta_df.index = pd.to_datetime(delta_df.index)

    price_df = price_df.sort_index()
    delta_df = delta_df.sort_index()
    instruments = list(hedge_ratios.keys())

    valid_instruments = [inst for inst in instruments if inst in price_df.columns and inst in delta_df.columns]

    if not valid_instruments:
        zero_pnl = pd.Series(0.0, index=price_df.index)
        zero_trades = pd.Series(0, index=price_df.index, dtype=int)
        return zero_pnl, zero_trades, 0

    price_df = price_df[valid_instruments].astype(float)
    delta_df = delta_df[valid_instruments].astype(float)

    ratio_s = pd.Series(
        {inst: hedge_ratios.get(inst, 0.0) for inst in valid_instruments},
        index=valid_instruments,
        dtype=float,
    )

    exposure_df = delta_df.mul(ratio_s, axis=1)
    position_df = -exposure_df
    price_change_df = price_df.diff().fillna(0.0)
    prev_price_df = price_df.shift(1)
    shares_df = position_df.shift(1) / prev_price_df
    shares_df = shares_df.replace([np.inf, -np.inf], np.nan).fillna(0.0)
    pnl_df = shares_df * price_change_df
    daily_pnl = pnl_df.sum(axis=1)
    pos_change = position_df.diff().fillna(0.0)
    trade_events = pos_change != 0.0
    daily_trades = trade_events.sum(axis=1).astype(int)
    n_trades = int(daily_trades.sum())

    return daily_pnl, daily_trades, n_trades


def _compute_hedge_pnl_from_ratio_df(
    md: MarketData,
    ratio_df: pd.DataFrame,
) -> Tuple[pd.Series, pd.Series, int]:

    price_df = md.price.copy()
    delta_df = md.delta.copy()

    if not isinstance(price_df.index, pd.DatetimeIndex):
        price_df.index = pd.to_datetime(price_df.index)
    if not isinstance(delta_df.index, pd.DatetimeIndex):
        delta_df.index = pd.to_datetime(delta_df.index)

    price_df = price_df.sort_index()
    delta_df = delta_df.sort_index()

    dates = price_df.index
    delta_df = delta_df.reindex(dates).fillna(0.0)

    ratio_df = ratio_df.copy()
    if not isinstance(ratio_df.index, pd.DatetimeIndex):
        ratio_df.index = pd.to_datetime(ratio_df.index)
    ratio_df = ratio_df.sort_index().reindex(dates)

    valid_instruments = [c for c in price_df.columns if (c in delta_df.columns and c in ratio_df.columns)]
    if not valid_instruments:
        zero_pnl = pd.Series(0.0, index=dates)
        zero_trades = pd.Series(0, index=dates, dtype=int)
        return zero_pnl, zero_trades, 0

    price_df = price_df[valid_instruments].astype(float)
    delta_df = delta_df[valid_instruments].astype(float)
    ratio_df = ratio_df[valid_instruments].astype(float).fillna(0.0)
    exposure_df = delta_df * ratio_df
    position_df = -exposure_df
    price_change_df = price_df.diff().fillna(0.0)
    prev_price_df = price_df.shift(1)
    shares_df = position_df.shift(1) / prev_price_df
    shares_df = shares_df.replace([np.inf, -np.inf], np.nan).fillna(0.0)
    pnl_df = shares_df * price_change_df
    daily_pnl = pnl_df.sum(axis=1)
    pos_change = position_df.diff().fillna(0.0)
    trade_events = pos_change != 0.0
    daily_trades = trade_events.sum(axis=1).astype(int)
    n_trades = int(daily_trades.sum())

    return daily_pnl, daily_trades, n_trades


def _compute_eln_pnl_series(md: MarketData) -> pd.Series:

    price_df = md.price.copy()
    if not isinstance(price_df.index, pd.DatetimeIndex):
        price_df.index = pd.to_datetime(price_df.index)
    price_df = price_df.sort_index()
    base_index = price_df.index

    pnl_df = getattr(md, "pnl", None)
    if pnl_df is None or pnl_df.empty:
        return pd.Series(0.0, index=base_index)

    pnl_df = pnl_df.copy()
    if not isinstance(pnl_df.index, pd.DatetimeIndex):
        pnl_df.index = pd.to_datetime(pnl_df.index)
    pnl_df = pnl_df.sort_index()
    pnl_df = pnl_df.reindex(base_index).fillna(0.0)

    if pnl_df.shape[1] == 1:
        s = pnl_df.iloc[:, 0].astype(float)
    else:
        s = pnl_df.astype(float).sum(axis=1)

    return s

# 修該最後一個 train/test window
def _build_rolling_windows(
    dates: pd.DatetimeIndex,
    train_window_days: int,
    test_window_days: int,
) -> List[Tuple[int, int, int, int]]:

    dates = pd.DatetimeIndex(dates).sort_values()
    n = len(dates)

    windows: List[Tuple[int, int, int, int]] = []
    start_idx = 0


    while True:
        train_start_idx = start_idx
        train_end_idx = train_start_idx + train_window_days - 1
        test_start_idx = train_end_idx + 1

        if train_end_idx >= n:
            break
        if test_start_idx >= n:
            break

        test_end_idx = min(test_start_idx + test_window_days - 1, n - 1)
        windows.append((train_start_idx, train_end_idx, test_start_idx, test_end_idx))
        start_idx += test_window_days

    return windows



def compute_net_pnl_on_dates(
    md: MarketData,
    hedge_ratios: Dict[str, float],
    dates: pd.DatetimeIndex,
) -> Tuple[pd.Series, pd.Series, int]:

    dates = pd.to_datetime(pd.Index(dates)).sort_values().unique()

    price_df = md.price.copy()
    delta_df = md.delta.copy()
    pnl_df = getattr(md, "pnl", None)

    if not isinstance(price_df.index, pd.DatetimeIndex):
        price_df.index = pd.to_datetime(price_df.index)
    if not isinstance(delta_df.index, pd.DatetimeIndex):
        delta_df.index = pd.to_datetime(delta_df.index)
    if pnl_df is not None and not isinstance(pnl_df.index, pd.DatetimeIndex):
        pnl_df.index = pd.to_datetime(pnl_df.index)

    price_df = price_df.sort_index().loc[dates]
    delta_df = delta_df.sort_index().loc[dates]
    if pnl_df is not None and not pnl_df.empty:
        pnl_df = pnl_df.sort_index().loc[dates]
    else:
        pnl_df = None

    md_slice = MarketData(
        price=price_df,
        delta=delta_df,
        pnl=pnl_df,
    )

    hedge_pnl, daily_trades, n_trades = _compute_hedge_pnl_series(md_slice, hedge_ratios)
    eln_pnl = _compute_eln_pnl_series(md_slice)

    hedge_pnl = hedge_pnl.reindex(dates).fillna(0.0)
    eln_pnl = eln_pnl.reindex(dates).fillna(0.0)
    daily_trades = daily_trades.reindex(dates).fillna(0).astype(int)

    net_pnl = eln_pnl + hedge_pnl

    return net_pnl, daily_trades, int(n_trades)


def _resolve_hedge_ratios(
    settings: Settings,
    hedge_ratios_override: Optional[Dict[str, float]] = None,
) -> Dict[str, float]:

    others_cfg_key = None
    others_cfg = None
    for inst, cfg in settings.hedge_configs.items():
        if inst.strip().upper() == "OTHERS (USD)":
            others_cfg_key = inst
            others_cfg = cfg
            break

    override_others = None
    if hedge_ratios_override is not None:
        if "OTHERS (USD)" in hedge_ratios_override:
            override_others = hedge_ratios_override["OTHERS (USD)"]
        elif others_cfg_key is not None and others_cfg_key in hedge_ratios_override:
            override_others = hedge_ratios_override[others_cfg_key]

    if override_others is not None:
        others_ratio = float(override_others)
    elif others_cfg is not None and others_cfg.initial_ratio is not None:
        others_ratio = float(others_cfg.initial_ratio)
    else:
        others_ratio = 0.0

    ratios: Dict[str, float] = {}
    for inst, cfg in settings.hedge_configs.items():
        if hedge_ratios_override is not None and inst in hedge_ratios_override:
            r = hedge_ratios_override[inst]
        else:
            if cfg.initial_ratio is not None:
                r = cfg.initial_ratio
            else:
                r = others_ratio

        ratios[inst] = float(r)

    return ratios


def _resolve_others_rule_instruments(
    settings: Settings,
    price_columns: List[str],
    hedge_ratios_override: Optional[Dict[str, float]] = None,
) -> List[str]:
   

    price_set = set(price_columns)
    out: List[str] = []
    fallback_all: List[str] = []

    for inst, cfg in settings.hedge_configs.items():
        inst_name = str(inst).strip()
        inst_upper = inst_name.upper()

        if inst_upper in {"OTHERS", "OTHERS (USD)"}:
            continue

        if inst_name not in price_set:
            continue

        fallback_all.append(inst_name)

        if cfg.initial_ratio is None:
            out.append(inst_name)

    # if out:
    #     return out

    return fallback_all


def run_backtest(
    settings: Settings,
    md: MarketData,
    hedge_ratios_override: Optional[Dict[str, float]] = None,
) -> BacktestResult:

    price_df = md.price.copy()
    if not isinstance(price_df.index, pd.DatetimeIndex):
        price_df.index = pd.to_datetime(price_df.index)
    price_df = price_df.sort_index()

    backtest_dates = price_df.index

    delta_df = md.delta.copy()
    if not isinstance(delta_df.index, pd.DatetimeIndex):
        delta_df.index = pd.to_datetime(delta_df.index)
    delta_df = delta_df.sort_index().reindex(backtest_dates).fillna(0.0)

    pnl_df = getattr(md, "pnl", None)
    if pnl_df is not None and (not pnl_df.empty):
        pnl_df = pnl_df.copy()
        if not isinstance(pnl_df.index, pd.DatetimeIndex):
            pnl_df.index = pd.to_datetime(pnl_df.index)
        pnl_df = pnl_df.sort_index().reindex(backtest_dates).fillna(0.0)
    else:
        pnl_df = None

    md_bt = MarketData(
        price=price_df,
        delta=delta_df,
        pnl=pnl_df,
    )

    hedge_ratios = _resolve_hedge_ratios(settings, hedge_ratios_override)
    ratio_clip = None
    indicator_rule_system = getattr(settings, "indicator_rule_system", None)

    if indicator_rule_system is not None:
        others_instruments = _resolve_others_rule_instruments(
            settings=settings,
            price_columns=list(price_df.columns),
            hedge_ratios_override=hedge_ratios_override,
        )

       
        indicator_price_df = getattr(md, "indicator_price", None)

        if indicator_price_df is None:
            indicator_price_df = price_df

        indicator_price_df = indicator_price_df.copy()

        if not isinstance(indicator_price_df.index, pd.DatetimeIndex):
            indicator_price_df.index = pd.to_datetime(indicator_price_df.index)

        indicator_price_df = indicator_price_df.sort_index()

        indicator_price_cols = [
            c for c in price_df.columns
            if c in indicator_price_df.columns
        ]

        indicator_price_df = indicator_price_df[indicator_price_cols]

        ratio_df_full, adj_df_full = build_effective_ratio_df(
            price_df=indicator_price_df,
            base_ratios=hedge_ratios,
            indicator_rule_system=indicator_rule_system,
            ratio_clip=ratio_clip,
            others_instruments=others_instruments,
        )

        ratio_df = ratio_df_full.reindex(
            index=backtest_dates,
            columns=price_df.columns,
        )

        adj_df = adj_df_full.reindex(
            index=backtest_dates,
            columns=price_df.columns,
        )

        for c in price_df.columns:
            base_r = float(hedge_ratios.get(c, 0.0))
            ratio_df[c] = ratio_df[c].fillna(base_r)
            adj_df[c] = adj_df[c].fillna(0.0)

        ratio_df = ratio_df.astype(float)
        adj_df = adj_df.astype(float)

        try:
            adjusted_cells = int((adj_df != 0).sum().sum())
            # print("\n[DEBUG][backtester.run_backtest]")
            # print("date range =", backtest_dates.min(), "->", backtest_dates.max())
            # print("indicator_price range =", indicator_price_df.index.min(), "->", indicator_price_df.index.max())
            # print("adjusted cells =", adjusted_cells)
        except Exception:
            pass

    else:
        base_row = pd.Series(
            {c: float(hedge_ratios.get(c, 0.0)) for c in price_df.columns},
            index=price_df.columns,
            dtype=float,
        )

        ratio_df = pd.DataFrame(
            np.tile(base_row.values, (len(backtest_dates), 1)),
            index=backtest_dates,
            columns=price_df.columns,
        )

        adj_df = pd.DataFrame(
            0.0,
            index=backtest_dates,
            columns=price_df.columns,
        )

    hedge_pnl_bt, daily_trades_bt, _ = _compute_hedge_pnl_from_ratio_df(
        md_bt,
        ratio_df,
    )

    eln_pnl_bt = _compute_eln_pnl_series(md_bt)

    eln_pnl_bt = eln_pnl_bt.reindex(backtest_dates).fillna(0.0)
    hedge_pnl_bt = hedge_pnl_bt.reindex(backtest_dates).fillna(0.0)
    daily_trades_bt = daily_trades_bt.reindex(backtest_dates).fillna(0).astype(int)

    net_pnl_bt = eln_pnl_bt + hedge_pnl_bt

    train_days = settings.train_window
    test_days = settings.test_window

    windows_idx: List[Tuple[int, int, int, int]] = []

    if (
        train_days is not None
        and test_days is not None
        and int(train_days) > 0
        and int(test_days) > 0
    ):
        try:
            windows_idx = _build_rolling_windows(
                backtest_dates,
                int(train_days),
                int(test_days),
            )
        except ValueError:
            windows_idx = []

    window_summaries: List[WindowSummary] = []
    train_mask = pd.Series(False, index=backtest_dates)
    test_mask = pd.Series(False, index=backtest_dates)

    for win_id, (tr_s, tr_e, te_s, te_e) in enumerate(windows_idx, start=1):
        tr_dates = backtest_dates[tr_s: tr_e + 1]
        te_dates = backtest_dates[te_s: te_e + 1]

        train_mask.iloc[tr_s: tr_e + 1] = True
        test_mask.iloc[te_s: te_e + 1] = True

        train_pnl = net_pnl_bt.loc[tr_dates]
        train_trades = int(daily_trades_bt.loc[tr_dates].sum())
        train_metrics = _calc_perf_metrics(train_pnl, train_trades)

        test_pnl = net_pnl_bt.loc[te_dates]
        test_trades = int(daily_trades_bt.loc[te_dates].sum())
        test_metrics = _calc_perf_metrics(test_pnl, test_trades)

        window_summaries.append(
            WindowSummary(
                window_id=win_id,
                side="Train",
                train_start=tr_dates[0],
                train_end=tr_dates[-1],
                test_start=te_dates[0],
                test_end=te_dates[-1],
                total_pnl=train_metrics.total_pnl,
                ann_sharpe=train_metrics.ann_sharpe,
                max_drawdown=train_metrics.max_drawdown,
                n_trades=train_metrics.n_trades,
                hit_ratio=train_metrics.hit_ratio,
            )
        )

        window_summaries.append(
            WindowSummary(
                window_id=win_id,
                side="Test",
                train_start=tr_dates[0],
                train_end=tr_dates[-1],
                test_start=te_dates[0],
                test_end=te_dates[-1],
                total_pnl=test_metrics.total_pnl,
                ann_sharpe=test_metrics.ann_sharpe,
                max_drawdown=test_metrics.max_drawdown,
                n_trades=test_metrics.n_trades,
                hit_ratio=test_metrics.hit_ratio,
            )
        )

    overall_trades = int(daily_trades_bt.sum())
    overall_metrics = _calc_perf_metrics(net_pnl_bt, overall_trades)

    if windows_idx:
        train_pnl_all = net_pnl_bt[train_mask]
        test_pnl_all = net_pnl_bt[test_mask]

        train_trades_all = int(daily_trades_bt[train_mask].sum())
        test_trades_all = int(daily_trades_bt[test_mask].sum())

        train_metrics_all = _calc_perf_metrics(
            train_pnl_all,
            train_trades_all,
        )

        test_metrics_all = _calc_perf_metrics(
            test_pnl_all,
            test_trades_all,
        )
    else:
        train_metrics_all = overall_metrics
        test_metrics_all = overall_metrics

    br = BacktestResult(
        backtest_start=backtest_dates[0],
        backtest_end=backtest_dates[-1],
        eln_pnl=eln_pnl_bt,
        hedge_pnl=hedge_pnl_bt,
        net_pnl=net_pnl_bt,
        ratio_df=ratio_df,
        adj_df=adj_df,
        window_summaries=window_summaries,
        train_metrics=train_metrics_all,
        test_metrics=test_metrics_all,
        overall_metrics=overall_metrics,
        overall_pnl=overall_metrics.total_pnl,
        overall_sharpe=overall_metrics.ann_sharpe,
        overall_max_dd=overall_metrics.max_drawdown,
        n_trades=overall_metrics.n_trades,
        hit_ratio=overall_metrics.hit_ratio,
        volatility=overall_metrics.volatility,
    )

    return br