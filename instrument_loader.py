# instrument_loader.py
from __future__ import annotations

from typing import List, Any

import pandas as pd
from openpyxl import load_workbook
from openpyxl.styles import Font
from openpyxl.worksheet.worksheet import Worksheet

from setting_loader import load_settings
from data_loader import load_market_data


EXCEL_PATH = "ELN_backtest.xlsx"
SETTING_SHEET_NAME = "Setting"


def _find_cell(ws: Worksheet, target: str) -> tuple[int, int] | None:
    t = str(target).strip()
    for row in range(1, ws.max_row + 1):
        for col in range(1, ws.max_column + 1):
            val = ws.cell(row=row, column=col).value
            if isinstance(val, str) and val.strip() == t:
                return row, col
    return None


def _get_column_index_by_header_row(
    ws: Worksheet,
    header_row: int,
    header_name: str,
) -> int | None:
    t = str(header_name).strip()
    for col in range(1, ws.max_column + 1):
        val = ws.cell(row=header_row, column=col).value
        if isinstance(val, str) and val.strip() == t:
            return col
    return None


def _find_instruments_from_delta(excel_path: str) -> List[str]:
    settings = load_settings(excel_path)
    md = load_market_data(excel_path, settings)
    
    delta_df: pd.DataFrame = md.delta

    instruments: List[str] = []
    for col in delta_df.columns:
        if delta_df[col].notna().any():
            instruments.append(str(col))

    return sorted(set(instruments))



def _write_instruments_to_setting(
    excel_path: str,
    sheet_name: str,
    instruments: List[str],
) -> None:
    wb = load_workbook(excel_path)
    if sheet_name not in wb.sheetnames:
        raise ValueError(f"找不到 {sheet_name} 工作表。")

    ws = wb[sheet_name]

    # 找 header row
    pos = _find_cell(ws, "Instrument")
    if pos is None:
        raise ValueError("在 Setting 工作表中找不到 'Instrument' 標題。")
    header_row, instr_col = pos

    # 找其他欄
    opt_col = _get_column_index_by_header_row(ws, header_row, "Optimization (Y/N)")
    init_col = _get_column_index_by_header_row(ws, header_row, "Initial Ratio")
    lb_col   = _get_column_index_by_header_row(ws, header_row, "Lower Bound")
    ub_col   = _get_column_index_by_header_row(ws, header_row, "Upper Bound")
    steps_col= _get_column_index_by_header_row(ws, header_row, "Steps")

    if init_col is None:
        raise ValueError("Hedge Ticker Settings 缺少 Initial Ratio 欄")

    # 設定統一字型
    bold_font = Font(name="Arial", size=11, bold=True)

    # 清空舊的 instrument 區域內容
    for row in range(header_row + 2, ws.max_row + 1):
        for col in [instr_col, opt_col, init_col, lb_col, ub_col, steps_col]:
            if col is not None:
                cell = ws.cell(row=row, column=col)
                cell.value = None
                cell.font = bold_font

    # 寫入 instruments
    row_idx = header_row + 2
    for inst in instruments:
        # Instrument 名稱
        ws.cell(row=row_idx, column=instr_col, value=inst).font = bold_font

        ws.cell(row=row_idx, column=opt_col, value=None).font = bold_font
        ws.cell(row=row_idx, column=init_col, value=None).font = bold_font
        ws.cell(row=row_idx, column=lb_col, value=None).font = bold_font
        ws.cell(row=row_idx, column=ub_col, value=None).font = bold_font
        ws.cell(row=row_idx, column=steps_col, value=None).font = bold_font

        row_idx += 1

    wb.save(excel_path)



def main(excel_path: str = EXCEL_PATH) -> None:
    print(f"[INFO] 正在載入 instrument 至 {SETTING_SHEET_NAME}...")

    instruments = _find_instruments_from_delta(excel_path)
    print(f"[INFO] 找到 {len(instruments)} 個 instrument。")
    # for inst in instruments:
        # print("   -", inst)

    _write_instruments_to_setting(excel_path, SETTING_SHEET_NAME, instruments)

    print(f"[INFO] 已更新 {SETTING_SHEET_NAME} 工作表，請設定後再執行 main.py。")

if __name__ == "__main__":
    main()
