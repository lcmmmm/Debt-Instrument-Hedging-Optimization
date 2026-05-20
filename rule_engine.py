# rule_engine.py
from __future__ import annotations

from typing import Any, Dict, Tuple, Optional, List

import numpy as np
import pandas as pd
import talib


_NUM_INT_PARAMS = {
    "timeperiod",
    "fastperiod",
    "slowperiod",
    "signalperiod",
    "fastk_period",
    "slowk_period",
    "slowd_period",
    "fastd_period",
    "fastd_matype",
    "slowk_matype",
    "slowd_matype",
    "matype",
}


DEBUG_RULE_ENGINE = False
DEBUG_RULE_ENGINE_TAIL_N = 20


def _as_float(x: Any) -> Optional[float]:
    if x is None or (isinstance(x, float) and np.isnan(x)):
        return None
    if isinstance(x, str) and x.strip() == "":
        return None
    try:
        return float(x)
    except Exception:
        return None


def _as_int(x: Any) -> Optional[int]:
    v = _as_float(x)
    if v is None:
        return None
    try:
        return int(round(v))
    except Exception:
        return None


def _is_blank_like(x: Any) -> bool:
    if x is None:
        return True
    if isinstance(x, float) and np.isnan(x):
        return True
    if isinstance(x, str) and x.strip() == "":
        return True
    return False


def _is_price_value(x: Any) -> bool:

    if x is None:
        return False

    s = str(x).strip().lower()
    s = s.replace("（", "(").replace("）", ")")
    return s in {
        "price",
        "stock_price",
        "stock price",
        "px_last",
        "px last",
        "pxlast",
        "股價",
        "價格",
        "股價價格",
    }


def _resolve_rule_value(rs: Any, params: Dict[str, Any]) -> Tuple[Any, bool]:
    

    rs_value = getattr(rs, "value", None)
    param_value = params.get("value", None)

    if _is_price_value(rs_value) or _is_price_value(param_value):
        return "price", True

    rs_float = _as_float(rs_value)
    param_float = _as_float(param_value)

    if rs_float is not None:
        return rs_value, False

    if param_float is not None:
        return param_value, False

    if not _is_blank_like(rs_value):
        return rs_value, False

    return param_value, False


def _coerce_indicator_params(params: Dict[str, Any]) -> Dict[str, Any]:
    
    out: Dict[str, Any] = {}

    for k, v in params.items():
        if not isinstance(k, str):
            continue

        if k.startswith("__"):
            continue

        if k in {"value", "ratio_adjustment"}:
            continue

        if v is None:
            continue

        k_norm = k.strip().lower()

        if k_norm in _NUM_INT_PARAMS:
            iv = _as_int(v)
            if iv is not None:
                out[k] = iv
        else:
            fv = _as_float(v)
            if fv is not None:
                out[k] = fv
            else:
                out[k] = v

    return out


def _apply_operator(series: pd.Series, op: str, threshold) -> pd.Series:
    
    
    op = (op or "").strip()

    if isinstance(threshold, pd.Series):
        threshold = threshold.reindex(series.index)

    if op == ">":
        return series > threshold
    elif op == "<":
        return series < threshold
    elif op == ">=":
        return series >= threshold
    elif op == "<=":
        return series <= threshold
    elif op in {"=", "=="}:
        return series == threshold
    elif op == "!=":
        return series != threshold

    raise ValueError(f"Unknown operator: {repr(op)}")


def _compute_indicator_series(
    price_s: pd.Series,
    indicator_name: str,
    ind_params: Dict[str, Any],
) -> pd.Series:
    indicator_name = (indicator_name or "").strip().upper()

    func = getattr(talib, indicator_name, None)
    if func is None:
        raise ValueError(f"TA-Lib has no indicator named: {indicator_name}")

    x = price_s.astype(float).values
    out = func(x, **ind_params)


    if isinstance(out, tuple):
        if indicator_name == "BBANDS" and len(out) >= 2:
            y = out[1]
        else:
            y = out[0]

    else:
        y = out


    return pd.Series(y, index=price_s.index, name=f"{indicator_name}")



def _resolve_rule_target_instruments(
    *,
    rule_inst: str,
    price_columns: List[str],
    others_instruments: Optional[List[str]] = None,
) -> List[str]:
    
    
    inst = (rule_inst or "").strip()
    if not inst:
        return []

    price_set = set(price_columns)
    inst_upper = inst.upper()

    if inst_upper in {"OTHERS", "OTHERS (USD)"}:
        out: List[str] = []
        for x in (others_instruments or []):
            x = str(x).strip()
            if x and x in price_set:
                out.append(x)
        return out

    if inst in price_set:
        return [inst]


    candidates = []
    for c in price_columns:
        c_str = str(c).strip()
        if c_str == inst:
            candidates.append(c_str)
            continue

        c_no_ccy = (
            c_str.replace(" (USD)", "")
            .replace("(USD)", "")
            .replace(" (TWD)", "")
            .replace("(TWD)", "")
            .strip()
        )

        if c_no_ccy == inst:
            candidates.append(c_str)

    return candidates


def _debug_print_rule_engine_entry(
    rule_settings: Dict[str, Any],
    rule_params: Dict[str, Any],
    instruments: List[str],
    others_instruments: Optional[List[str]],
) -> None:
    if not DEBUG_RULE_ENGINE:
        return

    print("\n[DEBUG][rule_engine entry]")
    print("rule_settings keys =", list(rule_settings.keys()))
    print("rule_runtime_params keys =", list(rule_params.keys()))
    print("price columns sample =", instruments[:20])
    print("others_instruments =", others_instruments)


def build_effective_ratio_df(
    *,
    price_df: pd.DataFrame,
    base_ratios: Dict[str, float],
    indicator_rule_system: Dict[str, Any],
    ratio_clip: Optional[Tuple[float, float]] = None,
    others_instruments: Optional[List[str]] = None,
) -> Tuple[pd.DataFrame, pd.DataFrame]:

    if indicator_rule_system is None:
        raise ValueError("indicator_rule_system 不可為 None。")

    if DEBUG_RULE_ENGINE:
        print("\n[DEBUG][rule_engine called]")
        print("indicator_rule_system type =", type(indicator_rule_system))

    if not isinstance(price_df.index, pd.DatetimeIndex):
        price_df = price_df.copy()
        price_df.index = pd.to_datetime(price_df.index)

    price_df = price_df.sort_index()

    dates = price_df.index
    instruments = list(price_df.columns)

    base_row = pd.Series(
        {inst: float(base_ratios.get(inst, 0.0)) for inst in instruments},
        index=instruments,
    )

    base_df = pd.DataFrame(
        np.tile(base_row.values, (len(dates), 1)),
        index=dates,
        columns=instruments,
    )

    adj_df = pd.DataFrame(0.0, index=dates, columns=instruments)

    rule_settings = indicator_rule_system.get("rule_settings", {})
    rule_params = indicator_rule_system.get("rule_runtime_params", {}) or {}

    if not isinstance(rule_settings, dict):
        rule_settings = {}

    if not isinstance(rule_params, dict):
        rule_params = {}

    _debug_print_rule_engine_entry(
        rule_settings=rule_settings,
        rule_params=rule_params,
        instruments=instruments,
        others_instruments=others_instruments,
    )


    all_rule_names = sorted(set(rule_settings.keys()) | set(rule_params.keys()))

    if DEBUG_RULE_ENGINE and not all_rule_names:
        print("[DEBUG][rule_engine] no rules found from rule_settings or rule_runtime_params")

    for rule_name in all_rule_names:
        params = rule_params.get(rule_name, {})
        if params is None:
            params = {}

        if DEBUG_RULE_ENGINE:
            print("\n[DEBUG][rule loop start]")
            print("Rule:", rule_name)
            print("params =", params)

        rs = rule_settings.get(rule_name)
        if rs is None:
            if DEBUG_RULE_ENGINE:
                print("[DEBUG][SKIP] rule_settings has no this rule")
            continue

        if not isinstance(params, dict):
            if DEBUG_RULE_ENGINE:
                print("[DEBUG][SKIP] params is not dict")
            continue

        inst = (getattr(rs, "instrument", None) or "").strip()

        target_instruments = _resolve_rule_target_instruments(
            rule_inst=inst,
            price_columns=instruments,
            others_instruments=others_instruments,
        )

        if DEBUG_RULE_ENGINE:
            print("Rule instrument:", repr(inst))
            print("Target instruments:", target_instruments)

        if not target_instruments:
            if DEBUG_RULE_ENGINE:
                print("[DEBUG][SKIP] no target instruments")
                print("Price columns sample:", instruments[:20])
            continue

        indicator = (getattr(rs, "indicator", None) or "").strip()
        operator = (getattr(rs, "operator", None) or "").strip()

        thr_raw, use_price_as_threshold = _resolve_rule_value(rs, params)

        rs_value = getattr(rs, "value", None)
        param_value = params.get("value", None)

        adj_raw = params.get("ratio_adjustment", getattr(rs, "ratio_adjustment", None))

        thr = None if use_price_as_threshold else _as_float(thr_raw)
        adj = _as_float(adj_raw)

        if DEBUG_RULE_ENGINE:
            print("Indicator:", repr(indicator))
            print("Operator:", repr(operator))
            print("rs.value =", repr(rs_value))
            print("params.value =", repr(param_value))
            print("final thr_raw =", repr(thr_raw))
            print("use_price_as_threshold =", use_price_as_threshold)
            print("adj_raw =", repr(adj_raw))
            print("adj =", adj)

        if not indicator:
            if DEBUG_RULE_ENGINE:
                print("[DEBUG][SKIP] empty indicator")
            continue

        if not operator:
            if DEBUG_RULE_ENGINE:
                print("[DEBUG][SKIP] empty operator")
            continue

        if adj is None:
            if DEBUG_RULE_ENGINE:
                print("[DEBUG][SKIP] ratio_adjustment is None / not numeric")
            continue

        if (not use_price_as_threshold) and thr is None:
            if DEBUG_RULE_ENGINE:
                print("[DEBUG][SKIP] value is not price and not numeric")
            continue

        ind_params = _coerce_indicator_params(params)

        if DEBUG_RULE_ENGINE:
            print("TA-Lib params =", ind_params)

        for target_inst in target_instruments:
            if target_inst not in price_df.columns:
                if DEBUG_RULE_ENGINE:
                    print("[DEBUG][SKIP] target_inst not in price_df:", target_inst)
                continue

            price_s = price_df[target_inst].astype(float)

            try:
                ind_s = _compute_indicator_series(
                    price_s=price_s,
                    indicator_name=indicator,
                    ind_params=ind_params,
                )
            except Exception as e:
                if DEBUG_RULE_ENGINE:
                    print("[DEBUG][SKIP] failed to compute indicator")
                    print("Rule:", rule_name)
                    print("Instrument:", target_inst)
                    print("Indicator:", indicator)
                    print("Params:", ind_params)
                    print("Error:", repr(e))
                continue

            if use_price_as_threshold:
                threshold = price_s.reindex(ind_s.index).astype(float)
            else:
                threshold = float(thr)

            try:
                trig = _apply_operator(ind_s, operator, threshold).fillna(False)
            except Exception as e:
                if DEBUG_RULE_ENGINE:
                    print("[DEBUG][SKIP] failed to apply operator")
                    print("Rule:", rule_name)
                    print("Instrument:", target_inst)
                    print("Operator:", operator)
                    print("Error:", repr(e))
                continue

            if isinstance(threshold, pd.Series):
                threshold_for_debug = threshold
            else:
                threshold_for_debug = pd.Series(float(threshold), index=ind_s.index)

            if DEBUG_RULE_ENGINE:
                debug_df = pd.DataFrame(
                    {
                        "Price": price_s.reindex(ind_s.index),
                        "Indicator": ind_s,
                        "Threshold": threshold_for_debug.reindex(ind_s.index),
                        "Triggered": trig,
                    }
                )

                print("\n[DEBUG][rule result]")
                print("Rule:", rule_name)
                print("Instrument:", target_inst)
                print("Value Mode:", "price" if use_price_as_threshold else "numeric")
                print("Triggered count:", int(trig.sum()))
                print(debug_df.tail(DEBUG_RULE_ENGINE_TAIL_N))

            if int(trig.sum()) > 0:
                adj_df.loc[trig.values, target_inst] += float(adj)

    ratio_df = base_df + adj_df

    if ratio_clip is not None:
        lo, hi = ratio_clip
        ratio_df = ratio_df.clip(lower=lo, upper=hi)

    if DEBUG_RULE_ENGINE:
        total_adjusted = int((adj_df != 0).sum().sum())
        print("\n[DEBUG][rule_engine exit]")
        print("Total adjusted cells:", total_adjusted)

    return ratio_df, adj_df

