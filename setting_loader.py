# setting_loader.py

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple, Any
from datetime import datetime

from openpyxl import load_workbook



@dataclass
class HedgeConfig:
    instrument: str
    optimize: bool
    initial_ratio: float
    lower_bound: Optional[float] = None
    upper_bound: Optional[float] = None
    steps: Optional[int] = None

    # 衍生欄位（給 grid / hyperopt 用）
    grid_values: List[float] = field(default_factory=list)
    min_ratio: Optional[float] = None
    max_ratio: Optional[float] = None
    step_size: Optional[float] = None


@dataclass
class ObjectiveConfig:
    metric: str         
    use: bool            
    direction: str       
    weight: float        


@dataclass
class Settings:
    # Hedge
    hedge_configs: Dict[str, HedgeConfig] = field(default_factory=dict)

    # Backtest & Optimize
    train_window: int = 30
    test_window: int = 10
    backtest_start: Optional[datetime] = None
    backtest_end: Optional[datetime] = None
    optimization_method: str = "hyperopt"  # "hyperopt" / "grid"
    max_evaluation: int = 100

    # Objective Config
    objectives: List[ObjectiveConfig] = field(default_factory=list)




def _as_bool(val: Any) -> bool:
    if val is None:
        return False
    if isinstance(val, bool):
        return val
    s = str(val).strip().lower()
    return s in ("y", "yes", "true", "1")


def _as_float(val: Any) -> Optional[float]:
    if val is None or val == "":
        return None
    try:
        return float(val)
    except Exception:
        return None


def _as_int(val: Any, default: Optional[int] = None) -> Optional[int]:
    if val is None or val == "":
        return default
    try:
        return int(val)
    except Exception:
        try:
            return int(float(val))
        except Exception:
            return default


def _as_date(val: Any) -> Optional[datetime]:
    if val is None or val == "":
        return None
    if isinstance(val, datetime):
        return val
    s = str(val).strip()
    for fmt in ("%Y-%m-%d", "%Y/%m/%d", "%Y.%m.%d"):
        try:
            return datetime.strptime(s, fmt)
        except ValueError:
            continue
    return None


def _find_cell(ws, text: str) -> Optional[Tuple[int, int]]:
    """搜尋整張工作表中第一個值等於 text 的儲存格，回傳 (row, col)"""
    for row in ws.iter_rows(min_row=1, max_row=ws.max_row,
                            min_col=1, max_col=ws.max_column):
        for cell in row:
            if cell.value == text:
                return cell.row, cell.column
    return None




def load_settings(excel_path: str, sheet_name: str = "Setting") -> Settings:
    wb = load_workbook(excel_path, data_only=True)
    ws = wb[sheet_name]

    settings = Settings()

    # 讀 Hedge section
    hedge_header = _find_cell(ws, "Instrument")
    if hedge_header is None:
        raise ValueError("找不到 'Instrument' 標題")

    row0, col0 = hedge_header
    col_instrument = col0
    col_optimize = col0 + 1
    col_initial = col0 + 2
    col_lower = col0 + 3
    col_upper = col0 + 4
    col_steps = col0 + 5

    row = row0 + 1
    while True:
        inst = ws.cell(row=row, column=col_instrument).value
        if inst is None or str(inst).strip() == "":
            break

        inst_name = str(inst).strip()
        optimize = _as_bool(ws.cell(row=row, column=col_optimize).value)
        initial_ratio = _as_float(ws.cell(row=row, column=col_initial).value)
        lower = _as_float(ws.cell(row=row, column=col_lower).value)
        upper = _as_float(ws.cell(row=row, column=col_upper).value)
        steps = _as_int(ws.cell(row=row, column=col_steps).value)

        hc = HedgeConfig(
            instrument=inst_name,
            optimize=optimize,
            initial_ratio=initial_ratio,
            lower_bound=lower,
            upper_bound=upper,
            steps=steps,
        )

        # 產生 grid / hyperopt 用的值
        if optimize and lower is not None and upper is not None and steps and steps > 1:
            step_size = (upper - lower) / (steps - 1)
            hc.step_size = step_size
            hc.min_ratio = lower
            hc.max_ratio = upper
            hc.grid_values = [round(lower + i * step_size, 10) for i in range(steps)]

        settings.hedge_configs[inst_name] = hc
        row += 1

    # 讀 Backtest & Optimize section
    bt_header = _find_cell(ws, "Setting")
    if bt_header is None:
        raise ValueError("找不到 'Setting' 標題")

    row0, col0 = bt_header
    col_name = col0
    col_val = col0 + 1

    row = row0 + 1
    bt_dict = {}
    while True:
        name = ws.cell(row=row, column=col_name).value
        if name is None or str(name).strip() == "":
            break
        value = ws.cell(row=row, column=col_val).value
        bt_dict[str(name).strip()] = value
        row += 1

    settings.train_window = _as_int(bt_dict.get("Train Window (days)"), 30)
    settings.test_window = _as_int(bt_dict.get("Test Window (days)"), 10)
    settings.backtest_start = _as_date(bt_dict.get("Backtest Start Date"))
    settings.backtest_end = _as_date(bt_dict.get("Backtest End Date"))

    method = str(bt_dict.get("Optimization Method", "hyperopt") or "hyperopt").strip().lower()

    if method in ("grid", "grids", "gridsearch"):
        settings.optimization_method = "grid"
    elif method.startswith("optuna"):
        settings.optimization_method = "optuna"
    elif method in ("hyperopt", "tpe"):
        settings.optimization_method = "hyperopt"
    else:
        settings.optimization_method = "hyperopt"

    settings.max_evaluation = _as_int(bt_dict.get("Max Evaluation"), 100)

    # 讀 Objective Config section
    obj_header = _find_cell(ws, "Objective Config")
    if obj_header:
        row0, col0 = obj_header
        header_row = row0 + 1

        col_metric = col0
        col_use = col0 + 1
        col_dir = col0 + 2
        col_weight = col0 + 3

        row = header_row + 1
        while True:
            metric = ws.cell(row=row, column=col_metric).value
            if metric is None or str(metric).strip() == "":
                break

            use = _as_bool(ws.cell(row=row, column=col_use).value)
            direction = str(ws.cell(row=row, column=col_dir).value or "Max").capitalize()
            direction = "Max" if direction not in ("Max", "Min") else direction
            weight = _as_float(ws.cell(row=row, column=col_weight).value)

            settings.objectives.append(
                ObjectiveConfig(
                    metric=str(metric).strip(),
                    use=use,
                    direction=direction,
                    weight=weight,
                )
            )
            row += 1

    return settings




if __name__ == "__main__":
    excel_path = r"ELN_backtest.xlsx"

    print("讀取設定中...\n")
    settings = load_settings(excel_path)

    print("========== Hedge Config ==========")
    for inst, cfg in settings.hedge_configs.items():
        print(f"{inst}: optimize={cfg.optimize}, "
              f"initial_ratio={cfg.initial_ratio}, "
              f"bounds=({cfg.lower_bound}, {cfg.upper_bound}), "
              f"steps={cfg.steps}, "
              f"grid_values={cfg.grid_values}, "
              f"min/max={cfg.min_ratio}/{cfg.max_ratio}, step_size={cfg.step_size}")

    print("\n========== Backtest & Optimize ==========")
    print("Train window:", settings.train_window)
    print("Test window:", settings.test_window)
    print("Backtest start:", settings.backtest_start)
    print("Backtest end:", settings.backtest_end)
    print("Optimization method:", settings.optimization_method)
    print("Max evaluation:", settings.max_evaluation)

    print("\n========== Objective Config ==========")
    for obj in settings.objectives:
        print(f"{obj.metric}: use={obj.use}, direction={obj.direction}, weight={obj.weight}")

    print("\n完成。")
