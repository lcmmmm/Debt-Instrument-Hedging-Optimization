# data_loader.py
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional
import pandas as pd

from setting_loader import Settings


@dataclass
class MarketData:
    price: pd.DataFrame
    delta: pd.DataFrame
    pnl: Optional[pd.DataFrame] = None


def _load_timeseries_sheet(
    excel_path: str,
    sheet_name: str,
    date_col_name: str = "Date",
) -> pd.DataFrame:
    """
    從指定工作表讀取時間序列資料，將日期欄轉為 DatetimeIndex 並排序。
    """
    try:
        df = pd.read_excel(excel_path, sheet_name=sheet_name)
    except ValueError as e:
        raise ValueError(f"讀取 {excel_path} {sheet_name} 工作表失敗：{e}")

    if df.empty:
        raise ValueError(f"{sheet_name} 工作表是空的。")

    # 找 Date 欄，如果沒有就使用第一欄
    if date_col_name in df.columns:
        date_col = date_col_name
    else:
        date_col = df.columns[0]

    df[date_col] = pd.to_datetime(df[date_col])
    df = df.set_index(date_col)
    df = df.sort_index()

    return df


def _slice_by_backtest_range(
    df: pd.DataFrame,
    settings: Settings,
) -> pd.DataFrame:
    """
    根據 backtest_start / backtest_end 對資料做時間切片。
    若未設定起迄日，則不做切片。
    """
    start = settings.backtest_start
    end = settings.backtest_end

    # 若沒有設定日期，就不切
    if start is None and end is None:
        return df.copy()

    if start is None:
        start = df.index.min()
    if end is None:
        end = df.index.max()

    start = pd.to_datetime(start)
    end = pd.to_datetime(end)

    sliced = df.loc[(df.index >= start) & (df.index <= end)].copy()

    if sliced.empty:
        raise ValueError(
            f"在工作表中，[{start.date()} ~ {end.date()}] 區間內沒有任何資料，請檢查日期或資料。"
        )

    return sliced


def load_market_data(
    excel_path: str,
    settings: Settings,
    price_sheet: str = "EQ_Price_by_Date",
    delta_sheet: str = "EQ_Delta_by_Date",
    pnl_sheet: Optional[str] = "PnL_by_Date",
) -> MarketData:
    

    # 讀價格
    price_df = _load_timeseries_sheet(excel_path, price_sheet)
    price_df = _slice_by_backtest_range(price_df, settings)

    # 讀 delta
    delta_df = _load_timeseries_sheet(excel_path, delta_sheet)
    delta_df = _slice_by_backtest_range(delta_df, settings)

    # 讀 PnL_by_Date
    pnl_df: Optional[pd.DataFrame] = None
    if pnl_sheet is not None:
        try:
            pnl_df_raw = _load_timeseries_sheet(excel_path, pnl_sheet)
            pnl_df = _slice_by_backtest_range(pnl_df_raw, settings)
        except ValueError:
            # 若工作表不存在或區間內沒有資料，就忽略 PnL
            pnl_df = None

    return MarketData(
        price=price_df,
        delta=delta_df,
        pnl=pnl_df,
    )


if __name__ == "__main__":
    
    from setting_loader import load_settings

    excel_path = "ELN_backtest.xlsx"
    settings = load_settings(excel_path)

    md = load_market_data(
        excel_path=excel_path,
        settings=settings,
    )

    print("[INFO] price shape :", md.price.shape)
    print("[INFO] delta shape :", md.delta.shape)
    if md.pnl is not None:
        print("[INFO] pnl shape   :", md.pnl.shape)
    else:
        print("[INFO] pnl         : None")

    print("[INFO] DONE")
