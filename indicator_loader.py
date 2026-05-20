# indicator_loader.py
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import warnings


SHEET_RULES = "Indicator Rules"
SHEET_INDICATORS = "Indicators"


DEBUG_INDICATOR_LOADER = False


_PRICE_VALUE_ALIASES = {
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



@dataclass(frozen=True)
class RuleSetting:
    enabled: bool
    rule_name: str
    instrument: str
    indicator: str
    operator: str
    value: Any
    ratio_adjustment: Optional[float]


@dataclass(frozen=True)
class ParamSearchSpace:
    optimize: bool
    lower: Optional[float]
    upper: Optional[float]
    steps: Optional[int]


@dataclass(frozen=True)
class OptimizationTarget:
    rule_name: str
    parameter: str
    kind: str
    indicator: str
    default_value: Any
    space: ParamSearchSpace


def _coerce_bool(v: Any) -> bool:
    if isinstance(v, bool):
        return v
    if pd.isna(v):
        return False
    s = str(v).strip().upper()
    return s in {"Y", "YES", "TRUE", "1", "T"}


def _coerce_float(v: Any) -> Optional[float]:
    if pd.isna(v) or v == "":
        return None
    try:
        return float(v)
    except Exception:
        return None


def _coerce_int(v: Any) -> Optional[int]:
    if pd.isna(v) or v == "":
        return None
    try:
        return int(float(v))
    except Exception:
        return None


def _is_price_value(v: Any) -> bool:
    if v is None:
        return False
    if isinstance(v, float) and np.isnan(v):
        return False

    s = str(v).strip().lower()
    s = s.replace("（", "(").replace("）", ")")

    return s in _PRICE_VALUE_ALIASES


def _coerce_rule_value(v: Any) -> Any:
   
   
    if pd.isna(v) or v == "":
        return None

    if _is_price_value(v):
        return str(v).strip()

    try:
        return float(v)
    except Exception:
        return v


def _norm_cell(x: Any) -> str:
    if pd.isna(x):
        return ""
    return str(x).strip().lower()


def _read_raw(excel_path: Path, sheet: str) -> pd.DataFrame:
    with warnings.catch_warnings():
        warnings.filterwarnings(
            "ignore",
            message="Data Validation extension is not supported*",
            category=UserWarning,
        )
        return pd.read_excel(excel_path, sheet_name=sheet, engine="openpyxl", header=None)


def _find_header_row(df_raw: pd.DataFrame, required_headers: List[str]) -> int:
    req = [_norm_cell(s) for s in required_headers]

    for ridx in range(df_raw.shape[0]):
        row = [_norm_cell(x) for x in df_raw.iloc[ridx].tolist()]
        if all(any(r == cell for cell in row) for r in req):
            return ridx

    raise ValueError(
        f"Cannot find header row. Required headers={required_headers}"
    )


def _extract_table_by_headers(
    df_raw: pd.DataFrame,
    header_row: int,
    header_names: List[str],
    pick: str = "first",
) -> pd.DataFrame:
    if pick not in {"first", "last"}:
        raise ValueError("pick must be 'first' or 'last'")

    header = df_raw.iloc[header_row].tolist()
    df = df_raw.iloc[header_row + 1:].copy()
    df.columns = [str(x).strip() if not pd.isna(x) else "" for x in header]
    df = df.dropna(how="all")

    cols = list(df.columns)
    idxs: List[int] = []

    for name in header_names:
        matches = [i for i, c in enumerate(cols) if c == name]
        if not matches:
            raise KeyError(f"Missing column '{name}'. Existing columns={cols}")
        idxs.append(matches[0] if pick == "first" else matches[-1])

    out = df.iloc[:, idxs].copy()
    out.columns = header_names

    return out


def load_rule_settings(excel_path: str | Path) -> Dict[str, RuleSetting]:
    excel_path = Path(excel_path)
    raw = _read_raw(excel_path, SHEET_RULES)

    setting_headers = [
        "Enabled (Y/N)",
        "Rule Name",
        "Instrument",
        "Indicator",
        "Operator",
        "Value",
        "Ratio Adjustment",
    ]

    hr = _find_header_row(raw, setting_headers)

    df = _extract_table_by_headers(raw, hr, setting_headers, pick="last")
    df = df.dropna(subset=["Rule Name"])

    out: Dict[str, RuleSetting] = {}

    for _, r in df.iterrows():
        rule_name = str(r["Rule Name"]).strip() if not pd.isna(r["Rule Name"]) else ""
        if not rule_name:
            continue

        if rule_name in out:
            warnings.warn(
                f"[Indicator Rules/Setting] Duplicate Rule Name '{rule_name}' found. "
                f"Keeping the first occurrence and ignoring the later one.",
                category=UserWarning,
            )
            continue

        out[rule_name] = RuleSetting(
            enabled=_coerce_bool(r["Enabled (Y/N)"]),
            rule_name=rule_name,
            instrument=str(r["Instrument"]).strip() if not pd.isna(r["Instrument"]) else "",
            indicator=str(r["Indicator"]).strip() if not pd.isna(r["Indicator"]) else "",
            operator=str(r["Operator"]).strip() if not pd.isna(r["Operator"]) else "",
            value=_coerce_rule_value(r["Value"]),
            ratio_adjustment=_coerce_float(r["Ratio Adjustment"]),
        )

    return out


def load_rule_optimization_rows(excel_path: str | Path) -> pd.DataFrame:
    """
    Required: Rule, Parameter, Optimization (Y/N)
    Optional: Lower Bound, Upper Bound, Steps
    """
    excel_path = Path(excel_path)
    raw = _read_raw(excel_path, SHEET_RULES)

    required = ["Rule", "Parameter", "Optimization (Y/N)"]
    hr = _find_header_row(raw, required)

    header = raw.iloc[hr].tolist()
    header_norm = [str(x).strip() if not pd.isna(x) else "" for x in header]

    optional = ["Lower Bound", "Upper Bound", "Steps"]
    want = required + [c for c in optional if c in header_norm]

    df = _extract_table_by_headers(raw, hr, want, pick="first")
    df = df.dropna(subset=["Rule"])

    return df


def load_indicator_defaults(excel_path: str | Path) -> Dict[str, Dict[str, Any]]:
    excel_path = Path(excel_path)
    raw = _read_raw(excel_path, SHEET_INDICATORS)

    header_row = _find_header_row(raw, ["Indicator", "Parameter 1", "Value 1"])

    header = raw.iloc[header_row].tolist()
    df = raw.iloc[header_row + 1:].copy()
    df.columns = [str(x).strip() if not pd.isna(x) else "" for x in header]
    df = df.dropna(how="all")
    df = df.loc[:, ~pd.Index(df.columns).duplicated(keep="first")]

    if "Indicator" not in df.columns and len(df.columns) > 0:
        df = df.rename(columns={df.columns[0]: "Indicator"})

    ks: List[int] = []
    for c in df.columns:
        if isinstance(c, str) and c.strip().lower().startswith("parameter "):
            try:
                ks.append(int(c.strip().split()[-1]))
            except Exception:
                pass

    max_k = max(ks) if ks else 0

    out: Dict[str, Dict[str, Any]] = {}

    for _, r in df.iterrows():
        ind = r.get("Indicator", np.nan)
        if pd.isna(ind):
            continue

        ind = str(ind).strip()
        if not ind:
            continue

        defaults: Dict[str, Any] = {}

        for k in range(1, max_k + 1):
            pcol = f"Parameter {k}"
            vcol = f"Value {k}"

            if pcol not in df.columns:
                continue

            pname = r.get(pcol, np.nan)
            if pd.isna(pname) or str(pname).strip() == "":
                continue

            pname = str(pname).strip()

            pval = r.get(vcol, np.nan) if vcol in df.columns else np.nan

            if pd.isna(pval) or (isinstance(pval, str) and pval.strip() == ""):
                defaults[pname] = None
            else:
                defaults[pname] = pval.strip() if isinstance(pval, str) else pval

        out[ind] = defaults

    return out


def build_rule_runtime_params(
    rule_settings: Dict[str, RuleSetting],
    indicator_defaults: Dict[str, Dict[str, Any]],
) -> Tuple[Dict[str, Dict[str, Any]], List[str]]:
    warnings_list: List[str] = []
    out: Dict[str, Dict[str, Any]] = {}

    for rn, rs in rule_settings.items():
        if not rs.enabled:
            continue

        ind = (rs.indicator or "").strip()
        if not ind:
            warnings_list.append(f"[Enabled rule missing Indicator] rule='{rn}'")
            defaults = {}
        else:
            defaults = indicator_defaults.get(ind)
            if defaults is None:
                warnings_list.append(
                    f"[Indicator not found in Indicators] rule='{rn}', indicator='{ind}'"
                )
                defaults = {}

        params = dict(defaults)
        params["value"] = rs.value
        params["ratio_adjustment"] = rs.ratio_adjustment
        params["__indicator__"] = ind
        params["__instrument__"] = rs.instrument

        out[rn] = params

    return out, warnings_list


def _normalize_opt_parameter_name(p: str) -> str:
    s = str(p).strip().lower()

    if s in {"ratio", "ratio adjustment", "ratio_adjustment", "ratioadj", "ratioadj."}:
        return "ratio_adjustment"

    if s in {"value", "trigger", "trigger_value", "trigger value"}:
        return "value"

    return str(p).strip()


def _add_opt_space_warnings(
    warnings_list: List[str],
    rule_name: str,
    param: str,
    space: ParamSearchSpace,
) -> None:
    if space.optimize:
        if space.lower is None or space.upper is None:
            warnings_list.append(
                f"[Optimization space incomplete] Rule='{rule_name}', Param='{param}': "
                f"Lower/Upper Bound missing (lb={space.lower}, ub={space.upper})."
            )

        if space.steps is None:
            warnings_list.append(
                f"[Optimization space incomplete] Rule='{rule_name}', Param='{param}': Steps missing."
            )
        elif space.steps <= 0:
            warnings_list.append(
                f"[Optimization space invalid] Rule='{rule_name}', Param='{param}': "
                f"Steps must be > 0 (steps={space.steps})."
            )

        if (
            space.lower is not None
            and space.upper is not None
            and space.lower > space.upper
        ):
            warnings_list.append(
                f"[Optimization space invalid] Rule='{rule_name}', Param='{param}': "
                f"Lower Bound > Upper Bound (lb={space.lower}, ub={space.upper})."
            )


def _add_opt_default_warnings(
    warnings_list: List[str],
    rule_name: str,
    param: str,
    kind: str,
    indicator: str,
    default_value: Any,
) -> None:
    if default_value is None:
        warnings_list.append(
            f"[Optimization default is None] Rule='{rule_name}', Param='{param}', "
            f"kind='{kind}', indicator='{indicator}'."
        )
        return

    if isinstance(default_value, str) and default_value.startswith("<") and default_value.endswith(">"):
        warnings_list.append(
            f"[Optimization default unresolved] Rule='{rule_name}', Param='{param}', "
            f"kind='{kind}', indicator='{indicator}', default='{default_value}'."
        )


def build_optimization_targets(
    rule_settings: Dict[str, RuleSetting],
    optimization_df: pd.DataFrame,
    indicator_defaults: Dict[str, Dict[str, Any]],
) -> Tuple[List[OptimizationTarget], List[str]]:
    """
    For each optimization row where Optimization=Y:
      - map Rule -> indicator via rule_settings
      - resolve default_value:
          * if parameter is 'value' -> from RuleSetting.value
          * if parameter is 'ratio_adjustment' -> from RuleSetting.ratio_adjustment
          * else -> from Indicators default params for that indicator

    注意：
    value = price 是動態門檻，不適合當成 numeric optimization target。
    這裡不阻止建立 target，但會加入 warning。
    """
    warnings_list: List[str] = []
    out: List[OptimizationTarget] = []

    has_lb = "Lower Bound" in optimization_df.columns
    has_ub = "Upper Bound" in optimization_df.columns
    has_steps = "Steps" in optimization_df.columns

    for _, r in optimization_df.iterrows():
        rn = str(r["Rule"]).strip() if not pd.isna(r["Rule"]) else ""
        param_raw = str(r["Parameter"]).strip() if not pd.isna(r["Parameter"]) else ""
        opt_flag = _coerce_bool(r["Optimization (Y/N)"])

        if not rn or not opt_flag:
            continue

        if not param_raw:
            warnings_list.append(
                f"[Optimization skipped] Rule='{rn}' has Optimization=Y but Parameter is blank"
            )
            continue

        if rn not in rule_settings:
            warnings_list.append(
                f"[Optimization refers to unknown rule] Rule='{rn}' not found in Setting section"
            )
            indicator = ""
        else:
            indicator = rule_settings[rn].indicator

        space = ParamSearchSpace(
            optimize=True,
            lower=_coerce_float(r["Lower Bound"]) if has_lb else None,
            upper=_coerce_float(r["Upper Bound"]) if has_ub else None,
            steps=_coerce_int(r["Steps"]) if has_steps else None,
        )

        _add_opt_space_warnings(warnings_list, rn, param_raw, space)

        param_key = _normalize_opt_parameter_name(param_raw)

        if param_key == "value":
            kind = "rule_value"
            default_value = None if rn not in rule_settings else rule_settings[rn].value

            if _is_price_value(default_value):
                warnings_list.append(
                    f"[Optimization target warning] Rule='{rn}', Param='value': "
                    f"value='{default_value}' is dynamic price threshold and should not be "
                    f"optimized as numeric search space."
                )

        elif param_key == "ratio_adjustment":
            kind = "rule_ratio"
            default_value = None if rn not in rule_settings else rule_settings[rn].ratio_adjustment

        else:
            kind = "indicator_param"

            if not indicator:
                default_value = "<NO_INDICATOR>"
            else:
                d = indicator_defaults.get(indicator)
                if d is None:
                    default_value = "<INDICATOR_NOT_FOUND>"
                else:
                    default_value = d.get(param_raw, "<PARAM_NOT_FOUND>")

        _add_opt_default_warnings(
            warnings_list=warnings_list,
            rule_name=rn,
            param=param_raw,
            kind=kind,
            indicator=indicator,
            default_value=default_value,
        )

        out.append(
            OptimizationTarget(
                rule_name=rn,
                parameter=param_raw,
                kind=kind,
                indicator=indicator,
                default_value=default_value,
                space=space,
            )
        )

    return out, warnings_list



def _debug_print_indicator_loader_summary(
    rule_settings: Dict[str, RuleSetting],
    rule_runtime_params: Dict[str, Dict[str, Any]],
    warnings_list: List[str],
) -> None:
    if not DEBUG_INDICATOR_LOADER:
        return

    print("\n[DEBUG][indicator_loader]")
    print("rule_settings count =", len(rule_settings))
    print("runtime enabled count =", len(rule_runtime_params))

    if warnings_list:
        print("warnings =")
        for w in warnings_list:
            print(" -", w)

    for rn, rs in rule_settings.items():
        params = rule_runtime_params.get(rn, {})
        print(
            f"  rule={rn!r}, enabled={rs.enabled}, instrument={rs.instrument!r}, "
            f"indicator={rs.indicator!r}, operator={rs.operator!r}, "
            f"setting.value={rs.value!r}, runtime.value={params.get('value', None)!r}, "
            f"ratio_adjustment={rs.ratio_adjustment!r}"
        )

def load_indicator_rule_system(excel_path: str | Path) -> Dict[str, Any]:
    excel_path = Path(excel_path)

    rule_settings = load_rule_settings(excel_path)
    optimization_df = load_rule_optimization_rows(excel_path)
    indicator_defaults = load_indicator_defaults(excel_path)

    rule_runtime_params, runtime_warnings = build_rule_runtime_params(
        rule_settings,
        indicator_defaults,
    )

    optimization_targets, opt_warnings = build_optimization_targets(
        rule_settings,
        optimization_df,
        indicator_defaults,
    )

    warnings_list: List[str] = []
    warnings_list.extend(runtime_warnings)
    warnings_list.extend(opt_warnings)

    _debug_print_indicator_loader_summary(
        rule_settings=rule_settings,
        rule_runtime_params=rule_runtime_params,
        warnings_list=warnings_list,
    )

    return {
        "rule_settings": rule_settings,
        "indicator_defaults": indicator_defaults,
        "rule_runtime_params": rule_runtime_params,
        "optimization_df": optimization_df,
        "optimization_targets": optimization_targets,
        "warnings": warnings_list,
    }


def print_loaded_indicator_rules(data: Dict[str, Any]) -> None:
    settings: Dict[str, RuleSetting] = data["rule_settings"]
    rule_params: Dict[str, Dict[str, Any]] = data["rule_runtime_params"]
    opt_targets: List[OptimizationTarget] = data["optimization_targets"]
    warnings_list: List[str] = data.get("warnings", [])

    opt_by_rule: Dict[str, List[OptimizationTarget]] = {}
    for t in opt_targets:
        opt_by_rule.setdefault(t.rule_name, []).append(t)

    enabled_rules = [rn for rn, rs in settings.items() if rs.enabled]

    print("=" * 110)
    print("INDICATOR RULES CHECK")
    print("=" * 110)

    if warnings_list:
        print("\n[WARNINGS]")
        for w in warnings_list:
            print("-", w)
    else:
        print("\n[WARNINGS] (none)")

    print("\n" + "-" * 110)
    print("[SUMMARY]")
    print(f"  Rule Settings (all)         : {len(settings)} rules")
    print(f"  Enabled Rules (runtime)     : {len(enabled_rules)} rules")
    print(f"  Optimization Targets (Y)    : {len(opt_targets)} rows")
    print("-" * 110)

    for i, rn in enumerate(enabled_rules, start=1):
        rs = settings[rn]

        print(f"\n[{i}] ENABLED RULE = {rn}")
        print("-" * 110)

        print("  [Setting]")
        print(f"    Instrument       : {rs.instrument}")
        print(f"    Indicator        : {rs.indicator}")
        print(f"    Operator         : {rs.operator}")
        print(f"    Value            : {rs.value}")
        print(f"    Ratio Adjustment : {rs.ratio_adjustment}")

        print("\n  [Runtime Parameters = ALL indicator defaults + (value, ratio_adjustment)]")
        params = rule_params.get(rn, {})
        if not params:
            print("    !!! No runtime params built")
        else:
            keys = [k for k in params.keys() if not str(k).startswith("__")]
            for k in sorted(keys):
                print(f"    - {k:<18} = {params[k]}")

        print("\n  [Optimization Targets (subset to optimize)]")
        rows = opt_by_rule.get(rn, [])

        if not rows:
            print("    (No optimization targets for this rule)")
        else:
            for t in rows:
                s = t.space
                print(
                    f"    - param={t.parameter:<18} | "
                    f"kind={t.kind:<14} | "
                    f"default={str(t.default_value):<14} | "
                    f"lb={s.lower} | ub={s.upper} | steps={s.steps}"
                )

    print("\n" + "=" * 110)
    print("END OF CHECK")
    print("=" * 110)


if __name__ == "__main__":
    EXCEL_PATH = "./ELN_backtest.xlsx"
    data = load_indicator_rule_system(EXCEL_PATH)
    print_loaded_indicator_rules(data)