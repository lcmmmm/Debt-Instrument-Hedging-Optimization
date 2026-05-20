# data_preprocessing.py (generate_eq_price + data_preprocessing)
from __future__ import annotations

import os
import glob
from pathlib import Path
from typing import Dict, Tuple, List, Set

import pandas as pd
import numpy as np
import pdblp

from openpyxl import Workbook, load_workbook
from openpyxl.styles import Font, PatternFill
from openpyxl.utils.dataframe import dataframe_to_rows


pd.options.display.float_format = "{:,.2f}".format


base_dir = os.path.dirname(os.path.abspath(__file__))
os.chdir(base_dir)
data_folder = os.path.join(base_dir, "data")

EXCEL_PATH = os.path.join(base_dir, "ELN_backtest.xlsx")
EQ_PRICE_RAW_PATH = os.path.join(data_folder, "EQ Price.xlsx")
MV_CSV = os.path.join(data_folder, "MV.csv")
DELTA_CSV = os.path.join(data_folder, "EQ Delta.csv")
DELTA_UNDERLYING_CSV = os.path.join(data_folder, "EQ Delta (underlying).csv")
EQ_PRICE_BY_DATE_CSV = os.path.join(data_folder, "EQ Price.csv")

LABEL_ROW = 2
DATA_START_ROW = 3


FONT_ARIAL_11_BOLD_WHITE = Font(name="Arial", size=11, bold=True, color="FFFFFF")
FONT_ARIAL_11_BLACK = Font(name="Arial", size=11, color="000000")
FONT_NEGATIVE_RED = Font(name="Arial", size=11, color="FF0000")
FONT_NORMAL_BLACK = Font(name="Arial", size=11, color="000000")

HEADER_FILL_PURPLE = PatternFill(start_color="8064A2", end_color="8064A2", fill_type="solid")
HEADER_FILL_ORANGE = PatternFill(start_color="E26B0A", end_color="E26B0A", fill_type="solid")

# 千分位樣式、四捨五入到個位
MONEY_NUMBER_FORMAT = '#,##0.00;[Red]-#,##0.00'



def _parse_eln_datetime(series: pd.Series) -> pd.Series:
    s = series.astype(str).str.strip()
    s = s.str.replace("上午", "AM", regex=False).str.replace("下午", "PM", regex=False)
    dt_series = pd.to_datetime(s, format="%Y/%m/%d %p %I:%M:%S", errors="coerce")

    fallback_mask = dt_series.isna()
    if fallback_mask.any():
        dt_series.loc[fallback_mask] = pd.to_datetime(s.loc[fallback_mask], errors="coerce")

    return dt_series


def _normalize_instrument(value: object) -> str:
    if pd.isna(value):
        return ""
    instrument = str(value).strip()
    if instrument.upper() == "BRKB US":
        instrument = "BRK/B US"
    return instrument


def _normalize_currency(value: object) -> str:
    if pd.isna(value):
        return ""
    return str(value).strip().upper()


def _autosize_columns(ws) -> None:
    for col_cells in ws.columns:
        max_length = 0
        col_letter = col_cells[0].column_letter

        for cell in col_cells:
            value = cell.value
            if value is None:
                continue
            value_str = str(value)
            if len(value_str) > max_length:
                max_length = len(value_str)

        ws.column_dimensions[col_letter].width = max_length + 2


def clear_sheet_values_only(sheet, start_row: int = 1) -> None:
    if sheet.max_row < start_row:
        return
    for row in sheet.iter_rows(min_row=start_row, max_row=sheet.max_row, max_col=sheet.max_column):
        for cell in row:
            cell.value = None


def write_df_preserve_format(
    wb,
    sheet_name: str,
    df: pd.DataFrame,
    *,
    header_fill: PatternFill = HEADER_FILL_PURPLE,
    create_if_missing: bool = True,
    money_cols: list[str] | None = None,
) -> None:
    if sheet_name in wb.sheetnames:
        sheet = wb[sheet_name]
        clear_sheet_values_only(sheet, start_row=1)
    else:
        if not create_if_missing:
            print(f"[WARN] Sheet '{sheet_name}' not found; skip writing.")
            return
        sheet = wb.create_sheet(sheet_name)

    for r_idx, row in enumerate(dataframe_to_rows(df, index=False, header=True), start=1):
        for c_idx, value in enumerate(row, start=1):
            cell = sheet.cell(row=r_idx, column=c_idx, value=value)
            if r_idx == 1:
                cell.font = FONT_ARIAL_11_BOLD_WHITE
                cell.fill = header_fill
            else:
                cell.fill = PatternFill(fill_type=None)

                if money_cols and df.columns[c_idx - 1] in money_cols:
                    if value is not None and value != "":
                        try:
                            v = float(value)
                            # v = round(v)
                            cell.value = v
                            cell.number_format = MONEY_NUMBER_FORMAT
                            cell.font = FONT_NEGATIVE_RED if v < 0 else FONT_NORMAL_BLACK
                        except Exception:
                            cell.font = FONT_NORMAL_BLACK
                    else:
                        cell.font = FONT_NORMAL_BLACK
                else:
                    cell.font = FONT_ARIAL_11_BLACK



# 1. generate_eq_price
def _collect_template_inputs() -> Tuple[pd.Timestamp, pd.Timestamp, List[str], List[str]]:
    files = glob.glob(os.path.join(data_folder, "ELN*.xlsx"))
    if not files:
        raise FileNotFoundError(f"在 {data_folder} 找不到以 ELN 開頭的 .xlsx 檔案。")

    all_dates: List[pd.Timestamp] = []
    instruments: Set[str] = set()
    fx_pairs: Set[str] = set()

    for file in sorted(files):
        print(f"[INFO] 正在掃描 {os.path.basename(file)} ...")

        try:
            xls = pd.ExcelFile(file)
        except Exception as e:
            print(f"[WARN] 無法開啟 {os.path.basename(file)}：{e}")
            continue

        sheet_names = xls.sheet_names
        mv_sheets = [s for s in sheet_names if s.startswith("MV")]
        delta_sheets = [s for s in sheet_names if s.startswith("EQ Delta")]

        # 從 MV 抓日期與幣別
        for sheet in mv_sheets:
            try:
                df_mv = pd.read_excel(file, sheet_name=sheet)
            except Exception as e:
                print(f"[WARN] 讀取 {os.path.basename(file)} / {sheet} 失敗：{e}")
                continue

            if "M_DATE" in df_mv.columns:
                dt_series = _parse_eln_datetime(df_mv["M_DATE"]).dropna()
                if not dt_series.empty:
                    all_dates.extend(dt_series.tolist())
            else:
                print(f"[WARN] {os.path.basename(file)} / {sheet} 找不到欄位 M_DATE。")

            if "M_C_CUR_PL" in df_mv.columns:
                ccy_series = df_mv["M_C_CUR_PL"].map(_normalize_currency)
                ccy_series = ccy_series[(ccy_series != "") & (ccy_series != "USD")]
                for ccy in ccy_series.unique():
                    fx_pairs.add(f"USD{ccy}")
            else:
                print(f"[WARN] {os.path.basename(file)} / {sheet} 找不到欄位 M_C_CUR_PL。")

        # 從 EQ Delta 抓日期與標的
        for sheet in delta_sheets:
            try:
                df_delta = pd.read_excel(file, sheet_name=sheet)
            except Exception as e:
                print(f"[WARN] 讀取 {os.path.basename(file)} / {sheet} 失敗：{e}")
                continue

            if "M_DATE" in df_delta.columns:
                dt_series = _parse_eln_datetime(df_delta["M_DATE"]).dropna()
                if not dt_series.empty:
                    all_dates.extend(dt_series.tolist())
            else:
                print(f"[WARN] {os.path.basename(file)} / {sheet} 找不到欄位 M_DATE。")

            if "M_INSTRUMENT" in df_delta.columns:
                inst_series = df_delta["M_INSTRUMENT"].map(_normalize_instrument)
                inst_series = inst_series[inst_series != ""]
                for inst in inst_series.unique():
                    instruments.add(inst)
            else:
                print(f"[WARN] {os.path.basename(file)} / {sheet} 找不到欄位 M_INSTRUMENT。")

    if not all_dates:
        raise ValueError("無法從任何 ELN 檔案的 MV / EQ Delta 工作表取得有效日期。")

    min_date = pd.to_datetime(min(all_dates)).normalize()
    max_date = pd.to_datetime(max(all_dates)).normalize()

    instrument_list = sorted(instruments)
    fx_pair_list = sorted(fx_pairs)

    return min_date, max_date, instrument_list, fx_pair_list


def _connect_bloomberg(debug: bool = False) -> pdblp.BCon:
    con = pdblp.BCon(debug=debug, port=8194, timeout=5000)
    con.start()
    return con


def _fetch_bdh_px_last(
    con: pdblp.BCon,
    securities: List[str],
    start_date: pd.Timestamp,
    end_date: pd.Timestamp,
) -> Dict[str, pd.DataFrame]:
    result: Dict[str, pd.DataFrame] = {}

    start_str = pd.to_datetime(start_date).strftime("%Y%m%d")
    end_str = pd.to_datetime(end_date).strftime("%Y%m%d")

    for sec in securities:
        try:
            df = con.bdh(
                tickers=sec,
                flds=["PX_LAST"],
                start_date=start_str,
                end_date=end_str,
            )

            if df is None or df.empty:
                print(f"[WARN] {sec} 無資料，保留 header 不寫資料列。")
                result[sec] = pd.DataFrame(columns=["Date", "PX_LAST"])
                continue

            if isinstance(df.columns, pd.MultiIndex):
                try:
                    df = df[sec][["PX_LAST"]].copy()
                except Exception:
                    flat_cols = [c[-1] if isinstance(c, tuple) else c for c in df.columns]
                    df = df.copy()
                    df.columns = flat_cols
                    if "PX_LAST" not in df.columns:
                        print(f"[WARN] {sec} 找不到 PX_LAST 欄位，將保留 header 不寫資料列。")
                        result[sec] = pd.DataFrame(columns=["Date", "PX_LAST"])
                        continue
                    df = df[["PX_LAST"]].copy()
            else:
                if "PX_LAST" not in df.columns:
                    print(f"[WARN] {sec} 找不到 PX_LAST 欄位，將保留 header 不寫資料列。")
                    result[sec] = pd.DataFrame(columns=["Date", "PX_LAST"])
                    continue
                df = df[["PX_LAST"]].copy()

            df = df.reset_index()
            first_col = df.columns[0]
            df = df[[first_col, "PX_LAST"]].copy()
            df.columns = ["Date", "PX_LAST"]
            df["Date"] = pd.to_datetime(df["Date"]).dt.normalize()
            df = df.sort_values("Date", ascending=True).reset_index(drop=True)

            result[sec] = df

        except Exception as e:
            print(f"[WARN] {sec} 抓取失敗：{e}")
            result[sec] = pd.DataFrame(columns=["Date", "PX_LAST"])

    return result


def _write_common_header(ws, start_date: pd.Timestamp, end_date: pd.Timestamp) -> None:
    ws["A1"] = "Start Date"
    ws["A2"] = "End Date"

    ws["B1"] = start_date.to_pydatetime()
    ws["B2"] = end_date.to_pydatetime()

    for cell_ref in ["A1", "A2", "B1", "B2"]:
        ws[cell_ref].font = FONT_ARIAL_11_BLACK

    ws["B1"].number_format = "yyyy/mm/dd"
    ws["B2"].number_format = "yyyy/mm/dd"


def _write_price_data_layout(
    ws,
    items: List[str],
    *,
    item_suffix: str,
    data_map: Dict[str, pd.DataFrame],
    start_col: int = 4,
) -> None:
    """
    D2 = Security
    D3 = Date
    E1 = item
    E2 = item + suffix
    E3 = PX_LAST
    """
    for idx, item in enumerate(items):
        date_col = start_col + idx * 2
        price_col = date_col + 1

        security = f"{item} {item_suffix}"

        cell_d2 = ws.cell(row=2, column=date_col, value="Security")
        cell_d3 = ws.cell(row=3, column=date_col, value="Date")
        cell_e1 = ws.cell(row=1, column=price_col, value=item)
        cell_e2 = ws.cell(row=2, column=price_col, value=security)
        cell_e3 = ws.cell(row=3, column=price_col, value="PX_LAST")

        for cell in [cell_d2, cell_d3, cell_e1, cell_e2, cell_e3]:
            cell.font = FONT_ARIAL_11_BLACK

        df = data_map.get(security, pd.DataFrame(columns=["Date", "PX_LAST"]))
        if df.empty:
            continue

        for row_idx, row in enumerate(df.itertuples(index=False), start=4):
            date_cell = ws.cell(
                row=row_idx,
                column=date_col,
                value=pd.to_datetime(row.Date).to_pydatetime()
            )
            price_cell = ws.cell(
                row=row_idx,
                column=price_col,
                value=None if pd.isna(row.PX_LAST) else float(row.PX_LAST)
            )

            date_cell.font = FONT_ARIAL_11_BLACK
            price_cell.font = FONT_ARIAL_11_BLACK
            date_cell.number_format = "yyyy/mm/dd"


def generate_eq_price_workbook() -> None:
    Path(data_folder).mkdir(parents=True, exist_ok=True)

    start_date, end_date, instruments, fx_pairs = _collect_template_inputs()

    print(f"[INFO] 日期區間：{start_date.strftime('%Y-%m-%d')} ~ {end_date.strftime('%Y-%m-%d')}")
    print(f"[INFO] EQ Price blg 標的數量：{len(instruments):,}")
    print(f"[INFO] FX Price blg 匯率 pair 數量：{len(fx_pairs):,}")

    eq_securities = [f"{item} Equity" for item in instruments]
    fx_securities = [f"{item} Curncy" for item in fx_pairs]

    con = _connect_bloomberg(debug=False)
    try:
        eq_data_map = _fetch_bdh_px_last(con, eq_securities, start_date, end_date)
        fx_data_map = _fetch_bdh_px_last(con, fx_securities, start_date, end_date)
    finally:
        try:
            con.stop()
        except Exception:
            pass

    wb = Workbook()
    default_ws = wb.active
    wb.remove(default_ws)

    ws_eq = wb.create_sheet("EQ Price blg")
    ws_fx = wb.create_sheet("FX Price blg")

    _write_common_header(ws_eq, start_date, end_date)
    _write_common_header(ws_fx, start_date, end_date)

    _write_price_data_layout(
        ws_eq,
        instruments,
        item_suffix="Equity",
        data_map=eq_data_map,
        start_col=4,
    )

    _write_price_data_layout(
        ws_fx,
        fx_pairs,
        item_suffix="Curncy",
        data_map=fx_data_map,
        start_col=4,
    )

    _autosize_columns(ws_eq)
    _autosize_columns(ws_fx)

    wb.save(EQ_PRICE_RAW_PATH)
    wb.close()

    print(f"[INFO] 已建立檔案：{EQ_PRICE_RAW_PATH}")



def check_missing_dates_and_instruments(df_delta_underlying: pd.DataFrame, eq_price_df: pd.DataFrame) -> None:
    eq_price_dates = pd.to_datetime(eq_price_df["Date"], errors="coerce").dt.date.dropna().tolist()

    missing_data: list[list[object]] = []
    for _, row in df_delta_underlying.iterrows():
        d = pd.to_datetime(row["M_DATE"], errors="coerce")
        if pd.isna(d):
            continue
        date = d.date()
        instrument = f"{row['M_INSTRUMENT']} ({row['M_CURRENCY']})"

        if date not in eq_price_dates:
            missing_data.append([date, instrument])

    if not missing_data:
        print("[INFO] 沒有 Missing EQ Price.")
        return

    missing_df = pd.DataFrame(missing_data, columns=["Date", "Instrument"])
    missing_df["Date"] = pd.to_datetime(missing_df["Date"], errors="coerce")

    if not Path(EXCEL_PATH).exists():
        print(f"[WARN] 找不到 {EXCEL_PATH}，無法更新或建立 Missing EQ Price。")
        return

    wb = load_workbook(EXCEL_PATH)
    write_df_preserve_format(
        wb,
        "Missing EQ Price",
        missing_df,
        header_fill=HEADER_FILL_ORANGE,
        create_if_missing=False,
    )
    wb.save(EXCEL_PATH)
    wb.close()
    print("[INFO] Missing EQ Price 工作表已更新.")



def load_eq_price_raw(eq_price_path: str, sheet_name: str = "EQ Price blg") -> Dict[str, pd.Series]:
    df = pd.read_excel(eq_price_path, sheet_name=sheet_name, header=None)

    instrument_to_series: Dict[str, pd.Series] = {}
    n_cols = df.shape[1]

    price_cols: List[int] = []
    for col in range(n_cols):
        val = df.iloc[LABEL_ROW, col]
        if isinstance(val, str) and val.strip().upper() == "PX_LAST":
            price_cols.append(col)

    if not price_cols:
        print(f"[WARN] ({sheet_name}) 的第 {LABEL_ROW} 列找不到 'PX_LAST' 標題。")
        return instrument_to_series

    for price_col in price_cols:
        date_col = price_col - 1
        if date_col < 0:
            continue

        instrument_cell_row = LABEL_ROW - 2
        if instrument_cell_row < 0:
            continue

        raw_instrument = df.iloc[instrument_cell_row, price_col]
        if pd.isna(raw_instrument):
            continue

        instrument = str(raw_instrument).strip()
        if instrument.upper() == "BRK/B US":
            instrument = "BRKB US"

        if not instrument or instrument.lower() == "security":
            continue

        date_col_series = df.iloc[DATA_START_ROW:, date_col]
        px_col_series = df.iloc[DATA_START_ROW:, price_col]

        mask_valid_date = (
            date_col_series.notna()
            & ~date_col_series.astype(str).str.contains("#NAME", case=False, na=False)
        )

        dates_raw = date_col_series[mask_valid_date]
        px_raw = px_col_series[mask_valid_date]

        dates_num = pd.to_numeric(dates_raw, errors="coerce")
        mask_serial = dates_num.notna() & (dates_num > 1000)

        dates = pd.Series(pd.NaT, index=dates_raw.index, dtype="datetime64[ns]")

        if mask_serial.any():
            dates.loc[mask_serial] = pd.to_datetime(
                dates_num.loc[mask_serial],
                unit="D",
                origin="1899-12-30",
                errors="coerce",
            )

        mask_other = ~mask_serial
        if mask_other.any():
            dates.loc[mask_other] = pd.to_datetime(dates_raw.loc[mask_other], errors="coerce")

        prices = pd.to_numeric(px_raw, errors="coerce")

        mask_valid = dates.notna() & prices.notna()
        dates = dates[mask_valid]
        prices = prices[mask_valid]

        if len(dates) == 0:
            continue

        instrument_to_series[instrument] = pd.Series(prices.values, index=dates.values)

    return instrument_to_series


def build_fx_rate_long_df(eq_price_path: str, sheet_name: str = "FX Price blg") -> pd.DataFrame:
    fx_dict = load_eq_price_raw(eq_price_path, sheet_name=sheet_name)
    if not fx_dict:
        return pd.DataFrame(columns=["Date", "Pair", "Rate"])

    cleaned = {str(k).strip().upper().replace(" ", ""): s for k, s in fx_dict.items()}
    fx_wide = pd.DataFrame(cleaned)
    fx_wide.sort_index(inplace=True)

    fx_long = (
        fx_wide.reset_index()
        .rename(columns={"index": "Date"})
        .melt(id_vars=["Date"], var_name="Pair", value_name="Rate")
        .dropna(subset=["Date", "Rate"])
    )
    fx_long["Date"] = pd.to_datetime(fx_long["Date"], errors="coerce").dt.normalize()
    fx_long["Pair"] = fx_long["Pair"].astype(str).str.upper().str.replace(" ", "", regex=False)
    fx_long["Rate"] = pd.to_numeric(fx_long["Rate"], errors="coerce")
    fx_long = fx_long.dropna(subset=["Date", "Rate"])

    return fx_long


def convert_to_usd_by_fx(
    df: pd.DataFrame,
    date_col: str,
    ccy_col: str,
    value_cols: list[str],
    fx_long: pd.DataFrame,
    *,
    instrument_col: str | None = None,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """
    匯率轉換邏輯：
    1. USDCCY 存在 => USD = CCY / USDCCY
    2. CCYUSD 存在 => USD = CCY * CCYUSD
    3. 都不存在 => Missing FX Price => value = 0
    """
    missing_fx_df = pd.DataFrame(columns=["Date", "Instrument", "Currency", "FX_Pair"])

    if df is None or df.empty:
        return df, missing_fx_df

    if date_col not in df.columns or ccy_col not in df.columns:
        return df, missing_fx_df

    out = df.copy()
    out[date_col] = pd.to_datetime(out[date_col], errors="coerce").dt.normalize()
    out[ccy_col] = out[ccy_col].astype("string").str.upper().str.strip()

    mask_non_usd = out[ccy_col].notna() & (out[ccy_col] != "USD") & (out[ccy_col] != "")
    if not mask_non_usd.any():
        return out, missing_fx_df

    if fx_long is None or fx_long.empty:
        tmp = out.loc[mask_non_usd, [date_col, ccy_col]].copy()
        tmp = tmp.rename(columns={date_col: "Date", ccy_col: "Currency"})
        tmp["FX_Pair"] = "USD" + tmp["Currency"]
        if instrument_col and instrument_col in out.columns:
            tmp["Instrument"] = out.loc[mask_non_usd, instrument_col].astype(str)
        else:
            tmp["Instrument"] = ""
        missing_fx_df = tmp[["Date", "Instrument", "Currency", "FX_Pair"]].drop_duplicates()

        for col in value_cols:
            if col in out.columns:
                out.loc[mask_non_usd, col] = 0.0
        out.loc[mask_non_usd, ccy_col] = "USD"

        print("[WARN] FX table empty; all non-USD values set to 0.")
        return out, missing_fx_df

    fx = fx_long.copy().rename(columns={"Date": date_col})
    fx["Pair"] = fx["Pair"].astype(str).str.upper().str.replace(" ", "", regex=False)

    # 1. USDCCY
    out["_FX_PAIR_USDCCY"] = "USD" + out[ccy_col]
    out = out.merge(
        fx,
        how="left",
        left_on=[date_col, "_FX_PAIR_USDCCY"],
        right_on=[date_col, "Pair"],
    )
    out = out.rename(columns={"Rate": "_RATE_USDCCY"})
    out = out.drop(columns=["Pair"], errors="ignore")

    # 2. CCYUSD
    need_ccyusd = mask_non_usd & out["_RATE_USDCCY"].isna()
    out.loc[need_ccyusd, "_FX_PAIR_CCYUSD"] = out.loc[need_ccyusd, ccy_col] + "USD"

    out = out.merge(
        fx,
        how="left",
        left_on=[date_col, "_FX_PAIR_CCYUSD"],
        right_on=[date_col, "Pair"],
    )
    out = out.rename(columns={"Rate": "_RATE_CCYUSD"})
    out = out.drop(columns=["Pair"], errors="ignore")

    for col in value_cols:
        if col not in out.columns:
            continue

        out[col] = pd.to_numeric(out[col], errors="coerce")

        m1 = mask_non_usd & out["_RATE_USDCCY"].notna()
        out.loc[m1, col] = out.loc[m1, col] / out.loc[m1, "_RATE_USDCCY"]

        m2 = mask_non_usd & out["_RATE_USDCCY"].isna() & out["_RATE_CCYUSD"].notna()
        out.loc[m2, col] = out.loc[m2, col] * out.loc[m2, "_RATE_CCYUSD"]

        m_missing = mask_non_usd & out["_RATE_USDCCY"].isna() & out["_RATE_CCYUSD"].isna()
        out.loc[m_missing, col] = 0.0

    m_missing = mask_non_usd & out["_RATE_USDCCY"].isna() & out["_RATE_CCYUSD"].isna()
    if m_missing.any():
        tmp = out.loc[m_missing, [date_col, ccy_col]].copy()
        tmp = tmp.rename(columns={date_col: "Date", ccy_col: "Currency"})
        tmp["FX_Pair"] = "USD" + tmp["Currency"]
        if instrument_col and instrument_col in out.columns:
            tmp["Instrument"] = out.loc[m_missing, instrument_col].astype(str)
        else:
            tmp["Instrument"] = ""
        missing_fx_df = tmp[["Date", "Instrument", "Currency", "FX_Pair"]].drop_duplicates()

    out.loc[mask_non_usd, ccy_col] = "USD"

    out = out.drop(
        columns=[
            "_FX_PAIR_USDCCY",
            "_FX_PAIR_CCYUSD",
            "_RATE_USDCCY",
            "_RATE_CCYUSD",
        ],
        errors="ignore",
    )

    return out, missing_fx_df


def write_missing_fx_price_sheet(missing_fx_df: pd.DataFrame) -> None:
    if missing_fx_df is None or missing_fx_df.empty:
        return
    if not Path(EXCEL_PATH).exists():
        print(f"[WARN] 找不到 {EXCEL_PATH}，無法更新或建立 Missing FX Price。")
        return

    out = missing_fx_df.copy()

    for c in ["Date", "Instrument", "Currency", "FX_Pair"]:
        if c not in out.columns:
            out[c] = ""

    out["Date"] = pd.to_datetime(out["Date"], errors="coerce").dt.normalize()
    out["Instrument"] = out["Instrument"].astype(str).fillna("").str.strip()
    out["Currency"] = out["Currency"].astype(str).fillna("").str.upper().str.strip()
    out["FX_Pair"] = (
        out["FX_Pair"]
        .astype(str)
        .fillna("")
        .str.upper()
        .str.replace(" ", "", regex=False)
        .str.strip()
    )

    out["Instrument"] = out["Instrument"].str.split(",")
    out = out.explode("Instrument", ignore_index=True)
    out["Instrument"] = out["Instrument"].astype(str).str.strip()

    out = out.dropna(subset=["Date"])
    out = out[(out["Instrument"] != "") & (out["Currency"] != "") & (out["FX_Pair"] != "")]
    out = out[["Date", "Instrument", "Currency", "FX_Pair"]].drop_duplicates()

    def _join_instruments(s: pd.Series) -> str:
        uniq = sorted(set([x for x in s.astype(str).tolist() if x.strip() != ""]))
        return ", ".join(uniq)

    out_agg = (
        out.groupby(["Date", "Currency", "FX_Pair"], as_index=False)["Instrument"]
        .apply(_join_instruments)
        .rename(columns={"Instrument": "Instrument"})
    )

    out_agg = out_agg[["Date", "Instrument", "Currency", "FX_Pair"]]
    out_agg = out_agg.sort_values(["Date", "Currency", "FX_Pair"]).reset_index(drop=True)

    wb = load_workbook(EXCEL_PATH)
    write_df_preserve_format(
        wb,
        "Missing FX Price",
        out_agg,
        header_fill=HEADER_FILL_ORANGE,
        create_if_missing=False,
    )
    wb.save(EXCEL_PATH)
    wb.close()
    print("[INFO] Missing FX Price 工作表已更新。")



# 2. data preprocessing
def process_eln_files_to_csv() -> Tuple[pd.DataFrame | None, pd.DataFrame | None, pd.DataFrame | None]:
    files = glob.glob(os.path.join(data_folder, "ELN*.xlsx"))
    if not files:
        raise FileNotFoundError(f"在 {data_folder} 找不到以 ELN 開頭的 .xlsx 檔案。")

    all_mv_dfs: list[pd.DataFrame] = []
    all_delta_dfs: list[pd.DataFrame] = []

    for file in files:
        print(f"[INFO] 正在處理 {os.path.basename(file)}...")
        xls = pd.ExcelFile(file)
        sheet_names = xls.sheet_names

        mv_sheets = [s for s in sheet_names if s.startswith("MV")]
        delta_sheets = [s for s in sheet_names if s.startswith("EQ Delta")]

        mv_list = [pd.read_excel(file, sheet_name=s) for s in mv_sheets]
        if mv_list:
            df_mv = pd.concat(mv_list, ignore_index=True)
            for col in ["Unnamed: 23", "Unnamed: 24", "Unnamed: 25", "Unnamed: 26"]:
                if col in df_mv.columns:
                    df_mv = df_mv.drop(col, axis=1)
            all_mv_dfs.append(df_mv)
        else:
            print(f"[WARN] 在 {os.path.basename(file)} 找不到 MV 工作表。")

        delta_list = [pd.read_excel(file, sheet_name=s) for s in delta_sheets]
        if delta_list:
            df_delta = pd.concat(delta_list, ignore_index=True)
            all_delta_dfs.append(df_delta)
        else:
            print(f"[WARN] 在 {os.path.basename(file)} 找不到 EQ 工作表。")

    fx_long = pd.DataFrame(columns=["Date", "Pair", "Rate"])
    if Path(EQ_PRICE_RAW_PATH).exists():
        fx_long = build_fx_rate_long_df(EQ_PRICE_RAW_PATH, sheet_name="FX Price blg")
        if fx_long.empty:
            print("[WARN] FX Price blg 工作表為空。")
        else:
            print(f"[INFO] 已載入 FX Price blg 工作表，共有 {fx_long['Pair'].nunique():,} 組匯率。")
    else:
        print(f"[WARN] 找不到 {EQ_PRICE_RAW_PATH}。")

    df_mv_all: pd.DataFrame | None = None
    df_delta_all: pd.DataFrame | None = None
    df_delta_underlying: pd.DataFrame | None = None

    missing_fx_all: list[pd.DataFrame] = []

    # MV
    if all_mv_dfs:
        df_mv_all = pd.concat(all_mv_dfs, ignore_index=True)

        df_mv_all["M_DATE"] = (
            df_mv_all["M_DATE"].astype(str).str.replace("上午", "AM").str.replace("下午", "PM")
        )
        df_mv_all["M_DATE"] = pd.to_datetime(
            df_mv_all["M_DATE"],
            format="%Y/%m/%d %p %I:%M:%S",
            errors="coerce",
        )
        df_mv_all = df_mv_all[df_mv_all["M_DATE"].notna()].copy()
        df_mv_all["M_DATE"] = df_mv_all["M_DATE"].dt.normalize()

        mv_value_cols = ["M_PAST_CASH", "M_FUTURE_CASH", "M_MV"]
        df_mv_all, miss_mv = convert_to_usd_by_fx(
            df=df_mv_all,
            date_col="M_DATE",
            ccy_col="M_C_CUR_PL",
            value_cols=mv_value_cols,
            fx_long=fx_long,
            instrument_col="M_INSTRUMENT",
        )
        if miss_mv is not None and not miss_mv.empty:
            missing_fx_all.append(miss_mv)

        df_mv_all["total_value"] = df_mv_all["M_PAST_CASH"] + df_mv_all["M_FUTURE_CASH"] + df_mv_all["M_MV"]
        df_mv_all = df_mv_all.sort_values(["M_NB_EXT", "M_INSTRUMENT", "M_DATE"]).reset_index(drop=True)
        df_mv_all["M_PnL"] = df_mv_all.groupby(["M_NB_EXT", "M_INSTRUMENT"])["total_value"].diff()
        df_mv_all = df_mv_all[df_mv_all["M_PnL"].notna()].copy()

        mv_columns = ["M_DATE", "M_NB_EXT", "M_INSTRUMENT", "M_C_CUR_PL", "M_PnL"]
        df_mv_all[mv_columns].to_csv(MV_CSV, index=False, encoding="utf-8-sig")
        print("[INFO] 已建立 MV.csv。")
    else:
        print("[WARN] 沒有找到任何 MV 工作表。")

    # Delta
    if all_delta_dfs:
        df_delta_all = pd.concat(all_delta_dfs, ignore_index=True)

        delta_columns = ["M_DATE", "M_INSTRUMENT", "M_NB_EXT", "M_CURRENCY", "M_EQ_DELTA"]

        df_delta_all["M_DATE"] = (
            df_delta_all["M_DATE"].astype(str).str.replace("上午", "AM").str.replace("下午", "PM")
        )
        df_delta_all["M_DATE"] = pd.to_datetime(
            df_delta_all["M_DATE"],
            format="%Y/%m/%d %p %I:%M:%S",
            errors="coerce",
        )
        df_delta_all = df_delta_all[df_delta_all["M_DATE"].notna()].copy()
        df_delta_all["M_DATE"] = df_delta_all["M_DATE"].dt.normalize()

        df_delta_all, miss_delta = convert_to_usd_by_fx(
            df=df_delta_all,
            date_col="M_DATE",
            ccy_col="M_CURRENCY",
            value_cols=["M_EQ_DELTA"],
            fx_long=fx_long,
            instrument_col="M_INSTRUMENT",
        )
        if miss_delta is not None and not miss_delta.empty:
            missing_fx_all.append(miss_delta)

        df_delta_all[delta_columns].to_csv(DELTA_CSV, index=False, encoding="utf-8-sig")
        print("[INFO] 已建立 EQ Delta.csv。")

        df_delta_underlying = (
            df_delta_all.groupby(["M_DATE", "M_INSTRUMENT"], as_index=False)["M_EQ_DELTA"].sum()
        )
        df_delta_underlying["M_CURRENCY"] = "USD"

        df_delta_underlying.to_csv(DELTA_UNDERLYING_CSV, index=False, encoding="utf-8-sig")
        print("[INFO] 已建立 EQ Delta (underlying).csv。")
    else:
        print("[WARN] 沒有找到任何 EQ Delta 工作表。")

    if missing_fx_all:
        missing_fx_df = pd.concat(missing_fx_all, ignore_index=True).drop_duplicates()
        write_missing_fx_price_sheet(missing_fx_df)

    return df_mv_all, df_delta_all, df_delta_underlying


def build_eq_price_by_date_df(
    eq_price_path: str,
    instrument_cols: list[str],
    df_delta_underlying: pd.DataFrame,
    sheet_name: str = "EQ Price blg",
) -> pd.DataFrame:
    instrument_to_series = load_eq_price_raw(eq_price_path, sheet_name=sheet_name)

    if not instrument_to_series:
        print("[WARN] EQ Price.xlsx 中沒有任何標的。")
        return pd.DataFrame(columns=["Date", *instrument_cols])

    price_raw = pd.DataFrame(instrument_to_series)
    price_raw.sort_index(inplace=True)

    eq_price_df = pd.DataFrame({"Date": price_raw.index})

    for col in instrument_cols:
        base_instrument = col.split("(")[0].strip()
        if base_instrument in price_raw.columns:
            eq_price_df[col] = price_raw[base_instrument].values
        else:
            eq_price_df[col] = pd.NA

    check_missing_dates_and_instruments(df_delta_underlying, eq_price_df)

    return eq_price_df


def build_price_csv_from_eq_price(df_delta_underlying: pd.DataFrame) -> pd.DataFrame | None:
    df_tmp = df_delta_underlying.copy()
    df_tmp["Instrument_Full"] = df_tmp["M_INSTRUMENT"] + " (" + df_tmp["M_CURRENCY"] + ")"
    instrument_cols = sorted(df_tmp["Instrument_Full"].unique())

    eq_price_df = build_eq_price_by_date_df(
        eq_price_path=EQ_PRICE_RAW_PATH,
        instrument_cols=instrument_cols,
        df_delta_underlying=df_delta_underlying,
        sheet_name="EQ Price blg",
    )

    eq_price_df.to_csv(EQ_PRICE_BY_DATE_CSV, index=False, encoding="utf-8-sig")
    print("[INFO] 已建立 EQ Price.csv。")

    return eq_price_df


def write_to_eln_backtest_from_csv() -> None:
    pnl_summary = None
    if Path(MV_CSV).exists():
        mv = pd.read_csv(MV_CSV)
        mv["M_DATE"] = pd.to_datetime(mv["M_DATE"], errors="coerce")
        mv = mv[mv["M_DATE"].notna()].copy()
        pnl_summary = (
            mv.groupby("M_DATE", as_index=False)["M_PnL"]
            .sum()
            .rename(columns={"M_DATE": "Date", "M_PnL": "PnL"})
        )
    else:
        print(f"[WARN] 找不到 {MV_CSV}，無法更新 PnL_by_Date 工作表。")

    delta_wide = None
    if Path(DELTA_UNDERLYING_CSV).exists():
        delta_under = pd.read_csv(DELTA_UNDERLYING_CSV)
        delta_under["M_DATE"] = pd.to_datetime(delta_under["M_DATE"], errors="coerce")
        delta_under = delta_under[delta_under["M_DATE"].notna()].copy()

        delta_under["Instrument_Full"] = delta_under["M_INSTRUMENT"] + " (" + delta_under["M_CURRENCY"] + ")"
        delta_wide = (
            delta_under.pivot_table(
                index="M_DATE",
                columns="Instrument_Full",
                values="M_EQ_DELTA",
                aggfunc="sum",
            )
            .reset_index()
            .rename(columns={"M_DATE": "Date"})
        )
        delta_wide.columns.name = None
        delta_wide["Date"] = pd.to_datetime(delta_wide["Date"], errors="coerce").shift(-1)
    else:
        print(f"[WARN] 找不到 {DELTA_UNDERLYING_CSV}，無法更新 EQ_Delta_by_Date 工作表。")

    eq_price_by_date = None
    if Path(EQ_PRICE_BY_DATE_CSV).exists():
        eq_price_by_date = pd.read_csv(EQ_PRICE_BY_DATE_CSV)
        if "Date" in eq_price_by_date.columns:
            eq_price_by_date["Date"] = pd.to_datetime(eq_price_by_date["Date"], errors="coerce")
    else:
        print(f"[WARN] 找不到 {EQ_PRICE_BY_DATE_CSV}，無法更新 EQ_Price_by_Date 工作表。")

    if not Path(EXCEL_PATH).exists():
        with pd.ExcelWriter(EXCEL_PATH, engine="openpyxl") as writer:
            if pnl_summary is not None:
                pnl_summary.to_excel(writer, sheet_name="PnL_by_Date", index=False)
            if delta_wide is not None:
                delta_wide.to_excel(writer, sheet_name="EQ_Delta_by_Date", index=False)
            if eq_price_by_date is not None:
                money_cols = [c for c in eq_price_by_date.columns if c != "Date"]
                write_df_preserve_format(wb, "EQ_Price_by_Date", eq_price_by_date, money_cols=money_cols)

        print("[INFO] PnL_by_Date、EQ_Delta_by_Date、EQ_Price_by_Date 三張工作表已建立。")
        return

    wb = load_workbook(EXCEL_PATH)

    if pnl_summary is not None:
        write_df_preserve_format(wb, "PnL_by_Date", pnl_summary, money_cols=["PnL"])

    if delta_wide is not None:
        money_cols = [c for c in delta_wide.columns if c != "Date"]
        write_df_preserve_format(wb, "EQ_Delta_by_Date", delta_wide, money_cols=money_cols)

    if eq_price_by_date is not None:
        write_df_preserve_format(wb, "EQ_Price_by_Date", eq_price_by_date)

    wb.save(EXCEL_PATH)
    wb.close()

    print("[INFO] PnL_by_Date、EQ_Delta_by_Date、EQ_Price_by_Date 三張工作表已更新。")




def run_all() -> None:
    print("[INFO] Step 1：產生 EQ Price.xlsx ...")
    generate_eq_price_workbook()

    print("[INFO] Step 2：處理 ELN 檔並輸出 CSV ...")
    df_mv_all, df_delta_all, df_delta_underlying = process_eln_files_to_csv()

    if df_delta_underlying is None or df_delta_underlying.empty:
        raise ValueError("df_delta_underlying 為空，無法建立 EQ Price.csv。")

    print("[INFO] Step 3：建立 EQ Price.csv ...")
    build_price_csv_from_eq_price(df_delta_underlying)

    print("[INFO] Step 4：更新 ELN_backtest.xlsx ...")
    write_to_eln_backtest_from_csv()

    print("[INFO] 資料前處理已完成。")


if __name__ == "__main__":
    run_all()