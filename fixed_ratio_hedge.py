from __future__ import annotations

from typing import Dict

import pandas as pd
from openpyxl.styles import Font, PatternFill

from setting_loader import load_settings, Settings
from data_loader import load_market_data, MarketData
from indicator_loader import load_indicator_rule_system
from backtester import run_backtest, BacktestResult, build_hedge_detail_df
from result_writer import write_backtest_results, write_hedge_detail
import result_writer as _rw


FONT_ARIAL_11 = Font(name="Arial", size=11)
FONT_ARIAL_11_BOLD = Font(name="Arial", size=11, bold=True, color="FFFFFF")
HEADER_FILL = PatternFill(start_color="4BACC6", end_color="4BACC6", fill_type="solid")


def _autosize_columns(ws) -> None:
    for col_cells in ws.columns:
        max_length = 0
        col_letter = col_cells[0].column_letter
        for cell in col_cells:
            v = "" if cell.value is None else str(cell.value)
            if len(v) > max_length:
                max_length = len(v)
        ws.column_dimensions[col_letter].width = max_length + 2


# def write_hedge_detail_sheet(
#     excel_path: str,
#     hedge_detail_df: pd.DataFrame,
#     sheet_name: str = "Hedge Detail (FullyHedge)",
# ) -> None:
#
#
#     wb = load_workbook(excel_path)
#
#     if sheet_name in wb.sheetnames:
#         ws = wb[sheet_name]
#         ws.delete_rows(1, ws.max_row)
#     else:
#         ws = wb.create_sheet(sheet_name)
#
#     headers = list(hedge_detail_df.columns)
#     for col_idx, h in enumerate(headers, start=1):
#         cell = ws.cell(row=1, column=col_idx, value=h)
#         cell.font = FONT_ARIAL_11_BOLD
#         cell.fill = HEADER_FILL
#
#     for row_idx, row in enumerate(hedge_detail_df.itertuples(index=False), start=2):
#         for col_idx, value in enumerate(row, start=1):
#             ws.cell(row=row_idx, column=col_idx, value=value).font = FONT_ARIAL_11
#
#     _autosize_columns(ws)
#     wb.save(excel_path)


def update_fullyhedge_sheets(
    excel_path: str,
    *,
    align_start: pd.Timestamp | None = None,
    align_end: pd.Timestamp | None = None,
    return_bt: bool = False,
) -> BacktestResult | None:

    from backtester import _calc_perf_metrics

    print("[INFO] 正在更新 Results (FullyHedge) 及 Hedge Detail (FullyHedge) 工作表...")

    settings: Settings = load_settings(excel_path)

    # FullyHedge 也要套用 indicator rule
    settings.indicator_rule_system = load_indicator_rule_system(excel_path)

    md: MarketData = load_market_data(excel_path, settings)

    # 所有 base ratio = 1.0；
    # 若有 indicator rule，實際 ratio 會在 run_backtest() 中變成 1.0 + rule adjustment。
    fully_ratios: Dict[str, float] = {inst: 1.0 for inst in settings.hedge_configs.keys()}

    bt_fully: BacktestResult = run_backtest(
        settings,
        md,
        hedge_ratios_override=fully_ratios,
    )

    if not hasattr(bt_fully, "net_pnl") or bt_fully.net_pnl is None:
        raise ValueError("BacktestResult.net_pnl 不存在或為空，無法進行 FullyHedge 輸出。")

    def _to_dt_index(s: pd.Series) -> pd.Series:
        s = pd.Series(s).copy()
        s.index = pd.to_datetime(s.index)
        return s.sort_index()

    def _to_dt_df(df: pd.DataFrame) -> pd.DataFrame:
        df = df.copy()
        df.index = pd.to_datetime(df.index)
        return df.sort_index()

    bt_fully.net_pnl = _to_dt_index(bt_fully.net_pnl)
    bt_fully.eln_pnl = _to_dt_index(bt_fully.eln_pnl)
    bt_fully.hedge_pnl = _to_dt_index(bt_fully.hedge_pnl)
    bt_fully.ratio_df = _to_dt_df(bt_fully.ratio_df)
    bt_fully.adj_df = _to_dt_df(bt_fully.adj_df)

    if align_start is not None:
        bt_start = pd.to_datetime(align_start)
    elif settings.backtest_start is not None:
        bt_start = pd.to_datetime(settings.backtest_start)
    else:
        bt_start = pd.to_datetime(bt_fully.net_pnl.index.min())

    if align_end is not None:
        bt_end = pd.to_datetime(align_end)
    elif settings.backtest_end is not None:
        bt_end = pd.to_datetime(settings.backtest_end)
    else:
        bt_end = pd.to_datetime(bt_fully.net_pnl.index.max())

    bt_start = pd.Timestamp(bt_start)
    bt_end = pd.Timestamp(bt_end)

    if bt_start > bt_end:
        raise ValueError(f"backtest 起始日（{bt_start.date()}） > backtest 終止日（{bt_end.date()}）。")

    def _slice_series(s: pd.Series) -> pd.Series:
        s = _to_dt_index(s)
        return s.loc[(s.index >= bt_start) & (s.index <= bt_end)]

    def _slice_df(df: pd.DataFrame) -> pd.DataFrame:
        df = _to_dt_df(df)
        return df.loc[(df.index >= bt_start) & (df.index <= bt_end)]

    bt_fully.eln_pnl = _slice_series(bt_fully.eln_pnl)
    bt_fully.hedge_pnl = _slice_series(bt_fully.hedge_pnl)
    bt_fully.net_pnl = _slice_series(bt_fully.net_pnl)
    bt_fully.ratio_df = _slice_df(bt_fully.ratio_df)
    bt_fully.adj_df = _slice_df(bt_fully.adj_df)

    if bt_fully.net_pnl.empty:
        raise ValueError("回測期間沒有資料。")

    bt_fully.backtest_start = bt_start
    bt_fully.backtest_end = bt_end

    dates = pd.DatetimeIndex(bt_fully.net_pnl.index)
    global_first_test_date = pd.Timestamp(dates.min())

    hedge_detail_df = build_hedge_detail_df(
        md=md,
        ratio_df=bt_fully.ratio_df,
        dates=dates,
        global_first_test_date=global_first_test_date,
    )

    hp = hedge_detail_df.groupby("Date")["Hedge PnL"].sum()
    hp.index = pd.to_datetime(hp.index)
    hp = hp.sort_index().reindex(dates).fillna(0.0).astype(float)

    bt_fully.hedge_pnl = hp
    bt_fully.eln_pnl = bt_fully.eln_pnl.reindex(dates).fillna(0.0).astype(float)
    bt_fully.net_pnl = (bt_fully.eln_pnl + bt_fully.hedge_pnl).astype(float)

    prev_n_trades = 0
    try:
        prev_n_trades = int(getattr(bt_fully, "overall_metrics").n_trades)  # type: ignore
    except Exception:
        prev_n_trades = 0

    new_overall = _calc_perf_metrics(bt_fully.net_pnl, n_trades=prev_n_trades)

    bt_fully.overall_metrics = new_overall
    bt_fully.train_metrics = new_overall
    bt_fully.test_metrics = new_overall

    bt_fully.overall_pnl = new_overall.total_pnl
    bt_fully.overall_sharpe = new_overall.ann_sharpe
    bt_fully.overall_max_dd = new_overall.max_drawdown
    bt_fully.n_trades = new_overall.n_trades
    bt_fully.hit_ratio = new_overall.hit_ratio
    bt_fully.volatility = new_overall.volatility

    _prev_header_fill = getattr(_rw, "HEADER_FILL", None)
    try:
        _rw.HEADER_FILL = HEADER_FILL

        write_backtest_results(
            excel_path,
            bt_fully,
            wf_windows=None,
            results_sheet_name="Results (FullyHedge)",
        )
    finally:
        if _prev_header_fill is not None:
            _rw.HEADER_FILL = _prev_header_fill

    write_hedge_detail(
        excel_path,
        hedge_detail_df,
        sheet_name="Hedge Detail (FullyHedge)",
        header_fill=HEADER_FILL,
    )

    # print("[INFO] Results (FullyHedge) 及 Hedge Detail (FullyHedge) 工作表已更新。")

    if return_bt:
        return bt_fully
    return None


if __name__ == "__main__":
    excel_path = "ELN_backtest.xlsx"
    update_fullyhedge_sheets(excel_path)