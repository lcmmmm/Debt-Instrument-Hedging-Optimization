# result_writer.py
from __future__ import annotations

from typing import Dict, List, Any, Tuple, Optional
import os
import pandas as pd

from openpyxl import load_workbook
from openpyxl.worksheet.worksheet import Worksheet
from openpyxl.styles import Font, PatternFill
from numbers import Number
from openpyxl.utils import get_column_letter
from openpyxl.drawing.image import Image as XLImage

from backtester import BacktestResult
from optimizer import WFWindowResult


FONT_ARIAL_11 = Font(name="Arial", size=11)
FONT_ARIAL_11_BOLD = Font(name="Arial", size=11, bold=True, color="FFFFFF")
HEADER_FILL = PatternFill(start_color="00B050", end_color="00B050", fill_type="solid")
FONT_ARIAL_11_RED = Font(name="Arial", size=11, color="FF0000")
NUMBER_FORMAT_2DP = '#,##0.00;[Red]-#,##0.00'
RATIO_KEYWORDS = ("ratio", "adjustment", "hit ratio", "sharpe")


def _ensure_sheet(wb, name: str) -> Worksheet:
    if name in wb.sheetnames:
        return wb[name]
    return wb.create_sheet(title=name)


def _autosize_columns(ws: Worksheet) -> None:
    for col_cells in ws.columns:
        if not col_cells:
            continue
        max_length = 0
        col_letter = col_cells[0].column_letter
        for cell in col_cells:
            v = "" if cell.value is None else str(cell.value)
            if len(v) > max_length:
                max_length = len(v)
        ws.column_dimensions[col_letter].width = max_length + 2

def _is_ratio_like_header(header: str) -> bool:
    h = str(header).strip().lower()
    return any(k in h for k in RATIO_KEYWORDS)


def _apply_body_cell_format(cell, header: str, value: Any) -> None:

    if value is None:
        cell.font = FONT_ARIAL_11
        return

    if isinstance(value, str) and value.strip().lower() == "nan":
        cell.value = "NaN"
        cell.font = FONT_ARIAL_11
        return

    if isinstance(value, pd.Timestamp):
        cell.font = FONT_ARIAL_11
        cell.number_format = "yyyy/mm/dd"
        return

    if isinstance(value, Number) and not isinstance(value, bool):
        v = float(value)
        cell.value = v

        if _is_ratio_like_header(header):
            cell.number_format = "0.00"
        else:
            cell.number_format = NUMBER_FORMAT_2DP

        cell.font = FONT_ARIAL_11_RED if v < 0 else FONT_ARIAL_11
        return

    cell.font = FONT_ARIAL_11


def _write_daily_pnl(ws: Worksheet, result: BacktestResult) -> None:
    ws.delete_rows(1, ws.max_row)

    headers = ["Date", "ELN PnL", "Hedge PnL", "Net PnL"]
    for col, h in enumerate(headers, start=1):
        cell = ws.cell(row=1, column=col, value=h)
        cell.font = FONT_ARIAL_11_BOLD
        cell.fill = HEADER_FILL

    dates = result.net_pnl.index
    eln = result.eln_pnl.reindex(dates).fillna(0.0)
    hedge = result.hedge_pnl.reindex(dates).fillna(0.0)
    net = result.net_pnl.reindex(dates).fillna(0.0)

    row_idx = 2
    for dt in dates:
        values = [
            pd.to_datetime(dt),
            float(eln.loc[dt]),
            float(hedge.loc[dt]),
            float(net.loc[dt]),
        ]
        for col_idx, value in enumerate(values, start=1):
            cell = ws.cell(row=row_idx, column=col_idx, value=value)
            _apply_body_cell_format(cell, headers[col_idx - 1], value)
        row_idx += 1

    for col in range(1, 5):
        ws.column_dimensions[chr(ord("A") + col - 1)].width = 25


def _compute_perf_from_net_pnl(result: BacktestResult) -> Dict[str, Any]:

    net = result.net_pnl
    if isinstance(net, pd.DataFrame):
        net = net.iloc[:, 0]

    net = net.copy()
    if not isinstance(net.index, pd.DatetimeIndex):
        net.index = pd.to_datetime(net.index)
    net = net.sort_index().astype(float)

    start_date = net.index.min()
    end_date = net.index.max()
    duration = int(len(net))

    total_pnl = float(net.sum())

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
    max_drawdown = float(dd.min())

    n_trades = int((net != 0.0).sum())
    hit_ratio = float((net > 0.0).mean())

    return {
        "start_date": start_date,
        "end_date": end_date,
        "duration": duration,
        "total_pnl": total_pnl,
        "ann_sharpe": float(ann_sharpe),
        "n_trades": int(n_trades),
        "max_drawdown": float(max_drawdown),
        "hit_ratio": float(hit_ratio),
        "volatility": float(volatility),
        "mean_daily_pnl": float(total_pnl / max(1, duration)),
    }


def _write_performance_metrics(ws: Worksheet, result: BacktestResult) -> None:
    pm = _compute_perf_from_net_pnl(result)

    title_cell = ws.cell(row=1, column=6, value="Performance Metrics")
    title_cell.font = FONT_ARIAL_11_BOLD
    title_cell.fill = HEADER_FILL

    cell = ws.cell(row=1, column=7)
    cell.fill = HEADER_FILL

    labels = [
        ("Start", pm["start_date"]),
        ("End", pm["end_date"]),
        ("Duration", pm["duration"]),
        ("Net PnL", pm["total_pnl"]),
        ("Sharpe Ratio", pm["ann_sharpe"]),
        ("# Trade", pm["n_trades"]),
        ("Max Drawdown", pm["max_drawdown"]),
        ("Hit Ratio", pm["hit_ratio"]),
        ("Volatility", pm["volatility"]),
        ("Mean Daily PnL", pm["mean_daily_pnl"]),
    ]

    row = 2
    for label, value in labels:
        cell_label = ws.cell(row=row, column=6, value=label)
        cell_label.font = FONT_ARIAL_11

        cell_value = ws.cell(row=row, column=7, value=value)
        _apply_body_cell_format(cell_value, label, value)
        row += 1


def _collect_inst_names_from_wf(wf_windows: List[WFWindowResult]) -> List[str]:
    inst_set = set()

    for w in wf_windows:
        br = getattr(w, "best_ratios", None) or {}
        inst_set.update(br.keys())

    return sorted(inst_set)


def _parse_rule_key(k: str) -> Tuple[str, str]:
    parts = (k or "").split("::")
    if len(parts) >= 3 and parts[0] == "rule":
        return parts[1], "::".join(parts[2:])
    return "", k


def _rule_col_name(k: str) -> str:
    rn, p = _parse_rule_key(k)
    if rn:
        return f"{rn}.{p}"
    return k


def _collect_rule_param_keys_from_wf(wf_windows: List[WFWindowResult]) -> List[str]:
    keys = set()
    for w in wf_windows:
        rp = getattr(w, "best_rule_params", None)
        if isinstance(rp, dict):
            for k in rp.keys():
                if isinstance(k, str) and k.startswith("rule::"):
                    keys.add(k)
    
    return sorted(keys, key=lambda x: _rule_col_name(x))

def _write_wf_summary_table(
    ws: Worksheet,
    wf_windows: List[WFWindowResult],
    *,
    mode: str,
) -> None:

    ws.delete_rows(1, ws.max_row)
    if not wf_windows:
        return

    if mode == "train":
        rows = list(wf_windows)
    else:
        rows = [w for w in wf_windows if not getattr(w, "is_train_only_tail", False) and w.test_backtest is not None]

    if not rows:
        return

    inst_names = _collect_inst_names_from_wf(rows)
    rule_keys = _collect_rule_param_keys_from_wf(rows)
    rule_cols = [_rule_col_name(k) for k in rule_keys]

    headers = ["Window ID", "Start Date", "End Date"]
    headers += [f"{inst} ratio" for inst in inst_names]
    headers += rule_cols
    headers += [
        "Net PnL",
        "Sharpe Ratio",
        "Max Drawdown",
        "# Trade",
        "Hit Ratio",
        "Volatility",
        "MDPL",
    ]

    # Header row
    for col, h in enumerate(headers, start=1):
        cell = ws.cell(row=1, column=col, value=h)
        cell.font = FONT_ARIAL_11_BOLD
        cell.fill = HEADER_FILL

    def _mean_final_ratio(bt: Any, inst: str, best_ratios: Dict[str, Any] | None = None) -> Any:
        br = best_ratios or {}

        # OTHERS 一律用 optimizer 的 best_ratios，不從 ratio_df 展開/計算
        if inst == "OTHERS":
            return _safe_num(br.get("OTHERS", None))

        ratio_df = getattr(bt, "ratio_df", None)
        if isinstance(ratio_df, pd.DataFrame) and not ratio_df.empty and inst in ratio_df.columns:
            try:
                s = pd.to_numeric(ratio_df[inst], errors="coerce").dropna()
                if not s.empty:
                    return float(s.mean())
            except Exception:
                pass

        return _safe_num(br.get(inst, None))

    # Data rows
    row_idx = 2
    for w in rows:
        if mode == "train":
            bt = w.train_backtest
            start_dt = w.train_start
            end_dt = w.train_end
        else:
            if w.test_backtest is None:
                continue
            bt = w.test_backtest
            start_dt = w.test_start
            end_dt = w.test_end

        m = bt.overall_metrics
        duration = len(bt.net_pnl) if getattr(bt, "net_pnl", None) is not None else 0

        row_values = [
            w.window_index,
            start_dt,
            end_dt,
        ]

        row_values += [
            _safe_num(_mean_final_ratio(bt, inst, getattr(w, "best_ratios", None)))
            for inst in inst_names
        ]

        rp = getattr(w, "best_rule_params", None)
        rp = rp if isinstance(rp, dict) else {}
        row_values += [_safe_num(rp.get(k, None)) for k in rule_keys]

        try:
            mdpl = m.total_pnl / max(1, duration)
        except Exception:
            mdpl = float("nan")

        row_values += [
            _summary_metric_value(m.total_pnl),
            _summary_metric_value(m.ann_sharpe),
            _summary_metric_value(m.max_drawdown),
            _summary_metric_value(m.n_trades),
            _summary_metric_value(m.hit_ratio),
            _summary_metric_value(m.volatility),
            _summary_metric_value(mdpl),
        ]

        for col_idx, value in enumerate(row_values, start=1):
            cell = ws.cell(row=row_idx, column=col_idx, value=value)
            _apply_body_cell_format(cell, headers[col_idx - 1], value)

        row_idx += 1

    ws.column_dimensions["A"].width = 12
    ws.column_dimensions["B"].width = 22
    ws.column_dimensions["C"].width = 22

    for c in range(4, len(headers) + 1):
        letter = get_column_letter(c)
        if c <= 3 + len(inst_names):
            ws.column_dimensions[letter].width = 22
        elif c <= 3 + len(inst_names) + len(rule_cols):
            ws.column_dimensions[letter].width = 18
        else:
            ws.column_dimensions[letter].width = 16


def _write_train_summary(ws: Worksheet, wf_windows: List[WFWindowResult]) -> None:
    _write_wf_summary_table(ws, wf_windows, mode="train")


def _write_test_summary(ws: Worksheet, wf_windows: List[WFWindowResult]) -> None:
    _write_wf_summary_table(ws, wf_windows, mode="test")

def _summary_metric_value(v: Any) -> Any:
    if v is None:
        return "NaN"

    if isinstance(v, pd.Timestamp):
        return v

    try:
        fv = float(v)
        if not pd.notna(fv) or fv == float("inf") or fv == float("-inf"):
            return "NaN"
        return fv
    except Exception:
        return v


def _safe_num(v: Any) -> Any:
    if v is None:
        return "NaN"

    if isinstance(v, pd.Timestamp):
        return v

    if isinstance(v, (int, float)) and not isinstance(v, bool):
        try:
            fv = float(v)
            if not pd.notna(fv) or fv == float("inf") or fv == float("-inf"):
                return "NaN"
            if abs(fv - round(fv)) < 1e-9:
                return int(round(fv))
            return fv
        except Exception:
            return "NaN"

    try:
        fv = float(v)
        if not pd.notna(fv) or fv == float("inf") or fv == float("-inf"):
            return "NaN"
        if abs(fv - round(fv)) < 1e-9:
            return int(round(fv))
        return fv
    except Exception:
        return v



def _write_hedge_detail_sheet(
    ws: Worksheet,
    hedge_detail_df: pd.DataFrame,
    header_fill: PatternFill | None = None,
) -> None:
    ws.delete_rows(1, ws.max_row)

    fill = header_fill or HEADER_FILL

    headers = list(hedge_detail_df.columns)
    for col_idx, h in enumerate(headers, start=1):
        cell = ws.cell(row=1, column=col_idx, value=h)
        cell.font = FONT_ARIAL_11_BOLD
        cell.fill = fill

    for row_idx, row in enumerate(hedge_detail_df.itertuples(index=False), start=2):
        for col_idx, value in enumerate(row, start=1):
            cell = ws.cell(row=row_idx, column=col_idx, value=value)
            _apply_body_cell_format(cell, headers[col_idx - 1], value)

    _autosize_columns(ws)


def write_hedge_detail(
    excel_path: str,
    hedge_detail_df: pd.DataFrame,
    sheet_name: str = "Hedge Detail (Opt)",
    header_fill: PatternFill | None = None,
) -> None:
    
    if hedge_detail_df is None or getattr(hedge_detail_df, "empty", True):
        return

    wb = load_workbook(excel_path)
    ws = _ensure_sheet(wb, sheet_name)
    _write_hedge_detail_sheet(ws, hedge_detail_df, header_fill=header_fill)
    wb.save(excel_path)


def write_backtest_results(
    excel_path: str,
    result: BacktestResult,
    wf_windows: List[WFWindowResult] | None = None,
    results_sheet_name: str = "Results (Opt)",
    train_summary_sheet_name: str = "Train Summary (Opt)",
    test_summary_sheet_name: str = "Test Summary (Opt)",
) -> None:
    wb = load_workbook(excel_path)

    # Results
    ws_results = _ensure_sheet(wb, results_sheet_name)
    _write_daily_pnl(ws_results, result)
    _write_performance_metrics(ws_results, result)

    # Train / Test Summary
    if wf_windows is not None:
        ws_train = _ensure_sheet(wb, train_summary_sheet_name)
        ws_test = _ensure_sheet(wb, test_summary_sheet_name)
        _write_train_summary(ws_train, wf_windows)
        _write_test_summary(ws_test, wf_windows)

        # ws_rule = _ensure_sheet(wb, "Rule Debug")
        # _write_rule_debug_sheet(ws_rule, wf_windows)

    # Visualization
    img_path = "ELN_backtest_overview.png"
    if os.path.exists(img_path):
        ws_vis = _ensure_sheet(wb, "Visualization")

        ws_vis.delete_rows(1, ws_vis.max_row)
        if getattr(ws_vis, "_images", None):
            ws_vis._images.clear()

        img = XLImage(img_path)
        img.width = int(img.width * 0.7)
        img.height = int(img.height * 0.7)
        img.anchor = "A1"
        ws_vis.add_image(img)

    wb.save(excel_path)
