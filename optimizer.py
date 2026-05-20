# optimizer.py
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Any, Tuple, Optional
import copy
import itertools
from collections import defaultdict

import numpy as np
import pandas as pd
from tqdm import tqdm
from hyperopt import fmin, tpe, hp, Trials, STATUS_OK
from hyperopt.exceptions import AllTrialsFailed
from hyperopt.fmin import generate_trials_to_calculate

import optuna

from setting_loader import Settings, ObjectiveConfig
from data_loader import MarketData
from backtester import run_backtest, BacktestResult, _calc_perf_metrics, _build_rolling_windows


import warnings
from optuna.exceptions import ExperimentalWarning
warnings.filterwarnings("ignore", category=ExperimentalWarning)
optuna.logging.set_verbosity(optuna.logging.WARNING)


_objective_norm_ref: Dict[str, float] | None = None
_objective_base_ref: Dict[str, float] | None = None

_RATIO_L1_PENALTY_COEF = 0.02  # 0.01~0.05
_DD_WORSEN_TOL = 0.50  # allow dd to worsen up to 50% of baseline magnitude
_HARD_PENALTY = 5.0

_DEBUG_OPT = False

@dataclass
class HedgeOptTrial:
    ratios: Dict[str, float]
    rule_params: Dict[str, Any] | None = None
    objective_value: float = 0.0
    overall_pnl: float = 0.0
    overall_sharpe: float = 0.0
    overall_max_dd: float = 0.0


@dataclass
class WFWindowResult:
    window_index: int
    train_start: pd.Timestamp
    train_end: pd.Timestamp
    test_start: Optional[pd.Timestamp]
    test_end: Optional[pd.Timestamp]
    best_ratios: Dict[str, float]
    best_rule_params: Dict[str, Any]
    train_backtest: BacktestResult
    test_backtest: Optional[BacktestResult]
    is_train_only_tail: bool = False


@dataclass
class HedgeOptResult:
    best_settings: Settings
    best_ratios: Dict[str, float]
    best_objective_value: float
    best_backtest: BacktestResult
    trials: List[HedgeOptTrial]
    wf_windows: List[WFWindowResult] | None = None


@dataclass
class RuleOptTrial:
    rule_params: Dict[str, Any]
    objective_value: float
    overall_pnl: float
    overall_sharpe: float
    overall_max_dd: float


@dataclass
class RuleOptResult:
    best_settings: Settings
    best_rule_params: Dict[str, Any]
    best_objective_value: float
    best_backtest: BacktestResult
    trials: List[RuleOptTrial]


def _has_rule_optimization_targets(settings: Settings) -> bool:
    sys = getattr(settings, "indicator_rule_system", None)
    if not isinstance(sys, dict):
        return False
    targets = sys.get("optimization_targets", [])
    return isinstance(targets, list) and len(targets) > 0


def _extract_best_rule_params_from_space(best_params: Dict[str, Any]) -> Dict[str, Any]:
    out: Dict[str, Any] = {}
    for k, v in (best_params or {}).items():
        if isinstance(k, str) and k.startswith("rule::"):
            out[k] = float(v) if v is not None else v
    return out


def _attach_best_rule_params(settings: Settings, best_rule_params: Dict[str, Any]) -> None:
    sys = getattr(settings, "indicator_rule_system", None)
    if isinstance(sys, dict):
        sys["best_rule_params"] = dict(best_rule_params or {})


def _get_rule_optimization_targets(settings: Settings) -> List[Any]:
    sys = getattr(settings, "indicator_rule_system", None)
    if not isinstance(sys, dict):
        return []
    targets = sys.get("optimization_targets", [])
    return targets if isinstance(targets, list) else []


def _is_int_like_param(param_name: str) -> bool:
    p = (param_name or "").strip().lower()
    if p in {"matype"}:
        return True
    if p.endswith("period") or p in {"period", "timeperiod"}:
        return True
    return False




def _is_price_rule_value(x: Any) -> bool:
    """
    Return True when an Indicator Rule value is a dynamic price threshold.

    value='price' must remain a string and must not be overwritten by
    numeric optimizer trial parameters.
    """
    if x is None:
        return False
    s = str(x).strip().lower()
    s = s.replace("（", "(").replace("）", ")")
    return s in {
        "price",
        "price()",
        "stock_price",
        "stock price",
        "px_last",
        "px last",
        "pxlast",
        "股價",
        "股价",
        "價格",
        "价格",
        "股價價格",
    }

def _coerce_rule_param_value(param_name: str, v: Any) -> Any:
    if v is None:
        return None
    if _is_int_like_param(param_name):
        try:
            return int(round(float(v)))
        except Exception:
            return v
    try:
        return float(v)
    except Exception:
        return v


def _apply_rule_trial_params(trial_settings: Settings, params: Dict[str, Any], targets: List[Any]) -> None:
    sys = getattr(trial_settings, "indicator_rule_system", None)
    if not isinstance(sys, dict):
        return

    rule_params = sys.get("rule_runtime_params", {})
    if not isinstance(rule_params, dict):
        return

    for t in targets:
        rn = getattr(t, "rule_name", None)
        param_raw = getattr(t, "parameter", None)
        kind = getattr(t, "kind", None)

        if not rn or not param_raw:
            continue
        if rn not in rule_params:
            continue

        if kind == "rule_value":
            key = "value"
        elif kind == "rule_ratio":
            key = "ratio_adjustment"
        else:
            key = str(param_raw).strip()

        # value = price is a dynamic threshold. Do not let an optimizer
        # trial overwrite it with a numeric value.
        if key == "value":
            cur_value = rule_params.get(rn, {}).get("value", None)
            default_value = getattr(t, "default_value", None)
            if _is_price_rule_value(cur_value) or _is_price_rule_value(default_value):
                continue

        space_key = f"rule::{rn}::{key}"
        if space_key not in params:
            continue

        v = _coerce_rule_param_value(key, params[space_key])
        rule_params[rn][key] = v


def _is_finite_number(x: Any) -> bool:
    """True only for numeric values that are not NaN / inf."""
    try:
        return np.isfinite(float(x))
    except Exception:
        return False


def _extract_metric(br: BacktestResult, name: str) -> float:
    """
    Extract metric from BacktestResult.

    Important:
      - Return np.nan when the metric itself is NaN / unavailable.
      - Do NOT convert NaN to 0 here, so summary table can still show NaN.
      - Objective scoring will decide whether to skip NaN metrics.
    """
    key_raw = str(name or "").strip()
    key_norm = key_raw.lower().replace(" ", "").replace("_", "")

    om = getattr(br, "overall_metrics", None)
    if om is not None:
        try:
            n_days = max(1, ((om.end_date - om.start_date).days + 1))
            mean_daily_pnl = om.total_pnl / n_days
        except Exception:
            mean_daily_pnl = np.nan

        metric_map = {
            "netpnl": getattr(om, "total_pnl", np.nan),
            "totalpnl": getattr(om, "total_pnl", np.nan),
            "pnl": getattr(om, "total_pnl", np.nan),
            "sharperatio": getattr(om, "ann_sharpe", np.nan),
            "sharpe": getattr(om, "ann_sharpe", np.nan),
            "maxdrawdown": getattr(om, "max_drawdown", np.nan),
            "maxdd": getattr(om, "max_drawdown", np.nan),
            "hitratio": getattr(om, "hit_ratio", np.nan),
            "volatility": getattr(om, "volatility", np.nan),
            "meandailypnl": mean_daily_pnl,
            "trades": getattr(om, "n_trades", np.nan),
            "ntrades": getattr(om, "n_trades", np.nan),
        }

        if key_norm in metric_map:
            try:
                return float(metric_map[key_norm])
            except Exception:
                return np.nan

    return np.nan


def _safe_series(x) -> pd.Series: 
    if isinstance(x, pd.Series):
        s = x.copy()
    elif isinstance(x, pd.DataFrame):
        s = x.iloc[:, 0].copy()
    else:
        s = pd.Series(dtype=float)
    if not isinstance(s.index, pd.DatetimeIndex) and len(s) > 0:
        s.index = pd.to_datetime(s.index)
    return s.sort_index().astype(float)


def _init_objective_context(settings: Settings, md: MarketData) -> None:
    """
    Initialize:
      - _objective_base_ref: baseline metric values
      - _objective_norm_ref: robust scales

    NaN policy:
      - Baseline metric values may remain NaN.
      - Objective scoring will skip any metric whose current or baseline value is NaN.
      - Normalization scales must always be finite.
    """
    global _objective_norm_ref, _objective_base_ref

    base_bt = run_backtest(settings, md)
    base_net = _safe_series(getattr(base_bt, "net_pnl", None))

    daily_std = float(base_net.std(ddof=0)) if len(base_net) > 1 else 0.0
    if not np.isfinite(daily_std) or daily_std < 1e-8:
        daily_std = 1.0

    base_ref: Dict[str, float] = {}
    norm_ref: Dict[str, float] = {}

    for key in ["netpnl", "sharpe", "maxdd", "hitratio", "volatility", "meandailypnl", "ntrades"]:
        name_map = {
            "netpnl": "Net PnL",
            "sharpe": "Sharpe",
            "maxdd": "MaxDD",
            "hitratio": "HitRatio",
            "volatility": "Volatility",
            "meandailypnl": "MeanDailyPnL",
            "ntrades": "NTrades",
        }
        v = _extract_metric(base_bt, name_map.get(key, key))
        base_ref[key] = float(v) if _is_finite_number(v) else np.nan

    if settings.objectives:
        for obj in settings.objectives:
            if not obj.use or (obj.weight == 0):
                continue

            key_norm = obj.metric.strip().lower().replace(" ", "").replace("_", "")
            v = _extract_metric(base_bt, obj.metric)
            base_ref[key_norm] = float(v) if _is_finite_number(v) else np.nan

            vv = float(v) if _is_finite_number(v) else 0.0

            if key_norm in {"netpnl", "totalpnl", "pnl"}:
                scale = daily_std * float(np.sqrt(max(1, len(base_net))))
            elif key_norm in {"sharpe", "sharperatio", "hitratio"}:
                scale = 1.0
            elif key_norm in {"maxdd", "maxdrawdown"}:
                scale = max(abs(vv), daily_std * float(np.sqrt(max(1, len(base_net)))))
            elif key_norm in {"volatility"}:
                scale = max(abs(vv), daily_std * float(np.sqrt(252.0)))
            elif key_norm in {"meandailypnl"}:
                scale = max(abs(vv), daily_std)
            elif key_norm in {"trades", "ntrades"}:
                scale = max(abs(vv), 1.0)
            else:
                scale = max(abs(vv), 1.0)

            if not np.isfinite(scale) or scale < 1e-8:
                scale = 1.0
            norm_ref[key_norm] = float(scale)
    else:
        norm_ref["netpnl"] = float(daily_std * float(np.sqrt(max(1, len(base_net)))))

    _objective_base_ref = base_ref
    _objective_norm_ref = norm_ref


def _delta_metric(metric_name: str, current: float, baseline: float, direction: str) -> float:
    """
    Convert metric to "improvement" value (higher is better).
    direction:
      - "Max": improvement = current - baseline
      - "Min": improvement = baseline - current
    """
    if (direction or "Max").capitalize() == "Min":
        return float(baseline - current)
    return float(current - baseline)


def _compute_objective(br: BacktestResult, objectives: List[ObjectiveConfig]) -> float:
    """
    Return scalar objective, higher is better.

    NaN policy:
      - If one objective metric is NaN, skip only that objective component.
      - Do not convert metric NaN to 0, so summary table can still show NaN.
      - If all configured objective components are skipped, return a very poor but finite score.
    """
    global _objective_norm_ref, _objective_base_ref

    if _objective_base_ref is None or _objective_norm_ref is None:
        cur = _extract_metric(br, "Net PnL")
        return float(cur) if _is_finite_number(cur) else -1e9

    if not objectives:
        cur = _extract_metric(br, "Net PnL")
        base = _objective_base_ref.get("netpnl", np.nan)
        scale = _objective_norm_ref.get("netpnl", 1.0)

        if (
            not _is_finite_number(cur)
            or not _is_finite_number(base)
            or not _is_finite_number(scale)
            or abs(float(scale)) < 1e-8
        ):
            return -1e9

        return float((float(cur) - float(base)) / float(scale))

    score = 0.0
    used_obj_count = 0

    for obj in objectives:
        if not obj.use or obj.weight == 0:
            continue

        key_norm = obj.metric.strip().lower().replace(" ", "").replace("_", "")

        cur = _extract_metric(br, obj.metric)
        base = _objective_base_ref.get(key_norm, np.nan)

        if not _is_finite_number(cur) or not _is_finite_number(base):
            if _DEBUG_OPT:
                print(f"[OBJ][SKIP NAN] metric={obj.metric}, cur={cur}, base={base}")
            continue

        imp = _delta_metric(obj.metric, float(cur), float(base), obj.direction)

        if not _is_finite_number(imp):
            if _DEBUG_OPT:
                print(f"[OBJ][SKIP NAN IMP] metric={obj.metric}, cur={cur}, base={base}, imp={imp}")
            continue

        scale = _objective_norm_ref.get(key_norm, 1.0)

        if not _is_finite_number(scale) or abs(float(scale)) < 1e-8:
            if _DEBUG_OPT:
                print(f"[OBJ][SKIP BAD SCALE] metric={obj.metric}, scale={scale}")
            continue

        term = float(obj.weight) * (float(imp) / float(scale))

        if not _is_finite_number(term):
            if _DEBUG_OPT:
                print(f"[OBJ][SKIP NAN TERM] metric={obj.metric}, term={term}")
            continue

        score += float(term)
        used_obj_count += 1

    if used_obj_count == 0:
        return -1e9

    return float(score)


def _ratio_l1_penalty(
    *,
    trial_ratios: Dict[str, float],
    base_settings: Settings,
) -> float:
    """
    L1 penalty: sum |r - r0| for optimized instruments (only those present in trial_ratios).
    Scaled later by baseline netpnl scale.
    """
    p = 0.0
    for inst, r in (trial_ratios or {}).items():
        cfg = base_settings.hedge_configs.get(inst)
        if cfg is None:
            continue
        r0 = float(cfg.initial_ratio) if cfg.initial_ratio is not None else 0.0
        p += abs(float(r) - r0)
    return float(p)


def _dd_worsen_penalty(br: BacktestResult) -> float:
    """
    Penalize if drawdown worsens too much vs baseline.
    Note: max_drawdown is typically negative (more negative = worse).
    """
    global _objective_base_ref

    if _objective_base_ref is None:
        return 0.0

    cur_dd = _extract_metric(br, "MaxDD")
    base_dd = _objective_base_ref.get("maxdd", _objective_base_ref.get("maxdrawdown", np.nan))

    if not _is_finite_number(cur_dd) or not _is_finite_number(base_dd):
        return 0.0

    base_mag = max(abs(float(base_dd)), 1e-8)
    dd_worsen = float(cur_dd) - float(base_dd)

    if dd_worsen < -_DD_WORSEN_TOL * base_mag:
        exceed = (-dd_worsen) - (_DD_WORSEN_TOL * base_mag)
        return float(_HARD_PENALTY + exceed / base_mag)

    return 0.0


def _apply_total_penalty(
    *,
    br: BacktestResult,
    trial_ratios: Dict[str, float],
    base_settings: Settings,
) -> float:
    return 0.0


# def _apply_total_penalty(
#     *,
#     br: BacktestResult,
#     trial_ratios: Dict[str, float],
#     base_settings: Settings,
# ) -> float:
#     """
#     Return penalty in normalized objective units (higher penalty => lower objective).
#     """
#     global _objective_norm_ref

#     # baseline scale for pnl-like metrics
#     pnl_scale = 1.0
#     if _objective_norm_ref is not None:
#         pnl_scale = float(_objective_norm_ref.get("netpnl", 1.0))
#         if abs(pnl_scale) < 1e-8:
#             pnl_scale = 1.0

#     l1 = _ratio_l1_penalty(trial_ratios=trial_ratios, base_settings=base_settings)

#     # Scale L1 penalty into objective units
#     # (pnl_scale makes it comparable to delta-pnl normalized terms)
#     p_l1 = (_RATIO_L1_PENALTY_COEF * l1)

#     p_dd = _dd_worsen_penalty(br)

#     # trades sanity (avoid degenerate solutions)
#     ntr = int(getattr(br.overall_metrics, "n_trades", 0) or 0) if getattr(br, "overall_metrics", None) is not None else 0
#     p_tr = 0.0
#     if ntr <= 0:
#         p_tr = _HARD_PENALTY

#     return float(p_l1 + p_dd + p_tr)



def _optimize_grid(settings: Settings, md: MarketData) -> HedgeOptResult:
    """Grid Search over hedge ratios (uses delta-vs-baseline objective + penalties)."""
    target_insts: List[str] = []
    grid_list: List[List[float]] = []

    for inst, cfg in settings.hedge_configs.items():
        if not getattr(cfg, "optimize", False):
            continue

        if (
            (not cfg.grid_values)
            and cfg.lower_bound is not None
            and cfg.upper_bound is not None
            and cfg.steps is not None
        ):
            if cfg.steps > 1:
                step = (cfg.upper_bound - cfg.lower_bound) / (cfg.steps - 1)
            else:
                step = cfg.upper_bound - cfg.lower_bound
            cfg.grid_values = [cfg.lower_bound + i * step for i in range(cfg.steps)]

        if cfg.grid_values:
            target_insts.append(inst)
            grid_list.append(list(map(float, cfg.grid_values)))

    if not target_insts:
        base_bt = run_backtest(settings, md)
        base_obj = _compute_objective(base_bt, settings.objectives)
        return HedgeOptResult(
            best_settings=settings,
            best_ratios={},
            best_objective_value=float(base_obj),
            best_backtest=base_bt,
            trials=[],
            wf_windows=None,
        )

    trials: List[HedgeOptTrial] = []
    best_obj = -float("inf")
    best_ratios: Dict[str, float] = {}
    best_bt: Optional[BacktestResult] = None

    total_combos = 1
    for values in grid_list:
        total_combos *= len(values)

    combo_iter = tqdm(
        itertools.product(*grid_list),
        total=total_combos,
        desc="Grid Search",
        ncols=80,
    )


    for combo in combo_iter:
        ratios = {inst: float(r) for inst, r in zip(target_insts, combo)}
        trial_settings = copy.deepcopy(settings)

        for inst, r in ratios.items():
            trial_settings.hedge_configs[inst].initial_ratio = r

        bt = run_backtest(trial_settings, md)
        obj = _compute_objective(bt, trial_settings.objectives)

        # penalties
        obj_adj = obj - _apply_total_penalty(br=bt, trial_ratios=ratios, base_settings=settings)

        trials.append(
            HedgeOptTrial(
                ratios=ratios,
                objective_value=float(obj_adj),
                overall_pnl=float(bt.overall_metrics.total_pnl),
                overall_sharpe=float(bt.overall_metrics.ann_sharpe),
                overall_max_dd=float(bt.overall_metrics.max_drawdown),
            )
        )

        if obj_adj > best_obj:
            best_obj = obj_adj
            best_ratios = ratios
            best_bt = bt

    assert best_bt is not None

    best_settings = copy.deepcopy(settings)
    for inst, r in best_ratios.items():
        best_settings.hedge_configs[inst].initial_ratio = r

    # recompute best objective on best_bt (with penalties)
    best_obj_final = _compute_objective(best_bt, best_settings.objectives)
    best_obj_final -= _apply_total_penalty(br=best_bt, trial_ratios=best_ratios, base_settings=settings)

    return HedgeOptResult(
        best_settings=best_settings,
        best_ratios=best_ratios,
        best_objective_value=float(best_obj_final),
        best_backtest=best_bt,
        trials=trials,
        wf_windows=None,
    )


def _optimize_optuna(settings: Settings, md: MarketData) -> HedgeOptResult:
    """Optuna (TPE) search over hedge ratios with Setting initial ratios always evaluated first."""

    # print("[DEBUG] _optimize_optuna called")

    target_insts: List[str] = []
    bounds: Dict[str, Tuple[float, float, float]] = {}

    for inst, cfg in settings.hedge_configs.items():
        if (
            getattr(cfg, "optimize", False)
            and cfg.lower_bound is not None
            and cfg.upper_bound is not None
            and cfg.steps is not None
        ):
            step = (cfg.upper_bound - cfg.lower_bound) / max(cfg.steps - 1, 1)
            target_insts.append(inst)
            bounds[inst] = (float(cfg.lower_bound), float(cfg.upper_bound), float(step))

    if not target_insts:
        base_bt = run_backtest(settings, md)
        base_obj = _compute_objective(base_bt, settings.objectives)
        return HedgeOptResult(
            best_settings=settings,
            best_ratios={},
            best_objective_value=float(base_obj),
            best_backtest=base_bt,
            trials=[],
            wf_windows=None,
        )

    # ------------------------------------------------------------
    # Build initial ratios from current Setting.initial_ratio
    # ------------------------------------------------------------
    initial_ratios: Dict[str, float] = {}
    for inst in target_insts:
        cfg = settings.hedge_configs[inst]
        r0 = float(cfg.initial_ratio) if cfg.initial_ratio is not None else 0.0
        lb, ub, st = bounds[inst]
        r0 = min(max(r0, lb), ub)
        if st > 0:
            n = round((r0 - lb) / st)
            r0 = lb + n * st
        initial_ratios[inst] = float(round(r0, 10))

    recorded_trials: List[HedgeOptTrial] = []

    def _objective(trial: optuna.Trial) -> float:
        # Optuna minimizes loss; we maximize (objective - penalty) by returning negative.
        ratios: Dict[str, float] = {}
        trial_settings = copy.deepcopy(settings)

        for inst in target_insts:
            lb, ub, st = bounds[inst]
            r = trial.suggest_float(inst, lb, ub, step=st)
            r = float(round(r, 10))
            trial_settings.hedge_configs[inst].initial_ratio = r
            ratios[inst] = r

        bt = run_backtest(trial_settings, md)
        raw_obj = _compute_objective(bt, trial_settings.objectives)
        penalty = _apply_total_penalty(br=bt, trial_ratios=ratios, base_settings=settings)
        obj_adj = raw_obj - penalty

        recorded_trials.append(
            HedgeOptTrial(
                ratios=ratios,
                objective_value=float(obj_adj),
                overall_pnl=float(bt.overall_metrics.total_pnl),
                overall_sharpe=float(bt.overall_metrics.ann_sharpe),
                overall_max_dd=float(bt.overall_metrics.max_drawdown),
            )
        )

        return float(-obj_adj)
        

    requested_total_evals = settings.max_evaluation if settings.max_evaluation and settings.max_evaluation > 0 else 50

    sampler = optuna.samplers.TPESampler(seed=42, multivariate=True, group=True)
    study = optuna.create_study(direction="minimize", sampler=sampler)

    # Guarantee baseline point is evaluated first
    study.enqueue_trial(initial_ratios)

    study.optimize(_objective, n_trials=int(requested_total_evals), show_progress_bar=True)

    best_params = dict(study.best_trial.params)
    best_ratios: Dict[str, float] = {inst: float(best_params[inst]) for inst in target_insts if inst in best_params}

    best_settings = copy.deepcopy(settings)
    for inst, r in best_ratios.items():
        if inst in best_settings.hedge_configs:
            best_settings.hedge_configs[inst].initial_ratio = r

    best_bt = run_backtest(best_settings, md)
    best_obj = _compute_objective(best_bt, best_settings.objectives)
    best_obj -= _apply_total_penalty(br=best_bt, trial_ratios=best_ratios, base_settings=settings)


    # print("[OPTUNA] best_ratios =", best_ratios)
    # print("[OPTUNA] best_objective_value =", best_obj)

    return HedgeOptResult(
        best_settings=best_settings,
        best_ratios=best_ratios,
        best_objective_value=float(best_obj),
        best_backtest=best_bt,
        trials=recorded_trials,
        wf_windows=None,
    )


def _optimize_joint_optuna(settings: Settings, md: MarketData) -> HedgeOptResult:
    """Optuna joint optimization over hedge ratios + rule params. Baseline point is evaluated first."""

    target_insts: List[str] = []
    bounds: Dict[str, Tuple[float, float, float]] = {}

    for inst, cfg in settings.hedge_configs.items():
        if (
            getattr(cfg, "optimize", False)
            and cfg.lower_bound is not None
            and cfg.upper_bound is not None
            and cfg.steps is not None
        ):
            step = (cfg.upper_bound - cfg.lower_bound) / max(cfg.steps - 1, 1)
            target_insts.append(inst)
            bounds[inst] = (float(cfg.lower_bound), float(cfg.upper_bound), float(step))

    targets = _get_rule_optimization_targets(settings)

    rule_specs: Dict[str, Tuple[float, float, float]] = {}
    for t in targets:
        rn = getattr(t, "rule_name", None)
        param_raw = getattr(t, "parameter", None)
        kind = getattr(t, "kind", None)
        space = getattr(t, "space", None)
        if not rn or not param_raw or space is None:
            continue

        if kind == "rule_value":
            key = "value"
        elif kind == "rule_ratio":
            key = "ratio_adjustment"
        else:
            key = str(param_raw).strip()

        if key == "value":
            sys_cfg = getattr(settings, "indicator_rule_system", None)
            runtime_params = {}
            if isinstance(sys_cfg, dict):
                runtime_params = sys_cfg.get("rule_runtime_params", {})
                if not isinstance(runtime_params, dict):
                    runtime_params = {}

            cur_value = None
            if rn in runtime_params and isinstance(runtime_params.get(rn), dict):
                cur_value = runtime_params[rn].get("value", None)

            default_value = getattr(t, "default_value", None)

            if _is_price_rule_value(cur_value) or _is_price_rule_value(default_value):
                print(
                    f"[OPT][SKIP RULE VALUE] Rule='{rn}', value='price' is dynamic; "
                    f"skip numeric optimization for rule value."
                )
                continue

        lb = getattr(space, "lower", None)
        ub = getattr(space, "upper", None)
        steps = getattr(space, "steps", None)
        if lb is None or ub is None or steps is None or steps <= 0:
            continue

        st = (float(ub) - float(lb)) / max(int(steps) - 1, 1)
        if st <= 0:
            st = 1.0

        sk = f"rule::{rn}::{key}"
        rule_specs[sk] = (float(lb), float(ub), float(st))

    if not target_insts and not rule_specs:
        base_bt = run_backtest(settings, md)
        base_obj = _compute_objective(base_bt, settings.objectives)
        return HedgeOptResult(
            best_settings=settings,
            best_ratios={},
            best_objective_value=float(base_obj),
            best_backtest=base_bt,
            trials=[],
            wf_windows=None,
        )

    # ---- Build initial baseline point ----
    initial_point: Dict[str, float] = {}

    for inst in target_insts:
        cfg = settings.hedge_configs[inst]
        r0 = float(cfg.initial_ratio) if cfg.initial_ratio is not None else 0.0
        lb, ub, st = bounds[inst]
        r0 = min(max(r0, lb), ub)
        if st > 0:
            n = round((r0 - lb) / st)
            r0 = lb + n * st
        initial_point[inst] = float(round(r0, 10))


    sys_cfg = getattr(settings, "indicator_rule_system", None)
    runtime_params = {}
    if isinstance(sys_cfg, dict):
        runtime_params = sys_cfg.get("rule_runtime_params", {})
        if not isinstance(runtime_params, dict):
            runtime_params = {}

    for sk, (lb, ub, st) in rule_specs.items():
        # parse key: rule::<rn>::<param>
        parts = sk.split("::")
        rn = parts[1] if len(parts) >= 3 else None
        key = parts[2] if len(parts) >= 3 else None
        v0 = None
        if rn and key and rn in runtime_params and isinstance(runtime_params.get(rn), dict) and key in runtime_params[rn]:
            v0 = _coerce_rule_param_value(key, runtime_params[rn][key])
            try:
                v0 = float(v0)
            except Exception:
                v0 = None
        if v0 is None:
            v0 = (lb + ub) / 2.0
        v0 = min(max(float(v0), lb), ub)
        if st > 0:
            n = round((v0 - lb) / st)
            v0 = lb + n * st
        initial_point[sk] = float(round(float(v0), 10))

    recorded_trials: List[HedgeOptTrial] = []

    def _objective(trial: optuna.Trial) -> float:
        trial_settings = copy.deepcopy(settings)

        params: Dict[str, Any] = {}
        ratios: Dict[str, float] = {}

        for inst in target_insts:
            lb, ub, st = bounds[inst]
            r = trial.suggest_float(inst, lb, ub, step=st)
            r = float(round(r, 10))
            trial_settings.hedge_configs[inst].initial_ratio = r
            params[inst] = r
            ratios[inst] = r

        for sk, (lb, ub, st) in rule_specs.items():
            v = trial.suggest_float(sk, lb, ub, step=st)
            v = float(round(v, 10))
            params[sk] = v

        _apply_rule_trial_params(trial_settings, params, targets)

        bt = run_backtest(trial_settings, md)
        raw_obj = _compute_objective(bt, trial_settings.objectives)
        penalty = _apply_total_penalty(br=bt, trial_ratios=ratios, base_settings=settings)
        obj_adj = raw_obj - penalty

        recorded_trials.append(
            HedgeOptTrial(
                ratios=ratios,
                rule_params=_extract_best_rule_params_from_space(params),
                objective_value=float(obj_adj),
                overall_pnl=float(bt.overall_metrics.total_pnl),
                overall_sharpe=float(bt.overall_metrics.ann_sharpe),
                overall_max_dd=float(bt.overall_metrics.max_drawdown),
            )
        )

        return float(-obj_adj)

    requested_total_evals = settings.max_evaluation if settings.max_evaluation and settings.max_evaluation > 0 else 100

    sampler = optuna.samplers.TPESampler(seed=42, multivariate=True, group=True)
    study = optuna.create_study(direction="minimize", sampler=sampler)

    study.enqueue_trial(initial_point)

    study.optimize(_objective, n_trials=int(requested_total_evals), show_progress_bar=True)

    best_params = dict(study.best_trial.params)

    # Rebuild best settings
    best_settings = copy.deepcopy(settings)
    best_ratios: Dict[str, float] = {}
    for inst in target_insts:
        if inst in best_params and inst in best_settings.hedge_configs:
            r = float(best_params[inst])
            best_settings.hedge_configs[inst].initial_ratio = r
            best_ratios[inst] = r

    _apply_rule_trial_params(best_settings, best_params, targets)
    best_rule_params = _extract_best_rule_params_from_space(best_params)
    _attach_best_rule_params(best_settings, best_rule_params)

    best_bt = run_backtest(best_settings, md)
    best_obj = _compute_objective(best_bt, best_settings.objectives)
    best_obj -= _apply_total_penalty(br=best_bt, trial_ratios=best_ratios, base_settings=settings)

    return HedgeOptResult(
        best_settings=best_settings,
        best_ratios=best_ratios,
        best_objective_value=float(best_obj),
        best_backtest=best_bt,
        trials=recorded_trials,
        wf_windows=None,
    )


def _optimize_hyperopt(settings: Settings, md: MarketData) -> HedgeOptResult:
    """Hyperopt (TPE) search over hedge ratios with Setting initial ratios always evaluated first."""

    # print("[DEBUG] _optimize_hyperopt called")
    np.random.seed(42)

    target_insts: List[str] = []
    bounds: Dict[str, Tuple[float, float, float]] = {}

    for inst, cfg in settings.hedge_configs.items():
        if (
            getattr(cfg, "optimize", False)
            and cfg.lower_bound is not None
            and cfg.upper_bound is not None
            and cfg.steps is not None
        ):
            step = (cfg.upper_bound - cfg.lower_bound) / max(cfg.steps - 1, 1)
            target_insts.append(inst)
            bounds[inst] = (float(cfg.lower_bound), float(cfg.upper_bound), float(step))

    if not target_insts:
        base_bt = run_backtest(settings, md)
        base_obj = _compute_objective(base_bt, settings.objectives)
        return HedgeOptResult(
            best_settings=settings,
            best_ratios={},
            best_objective_value=float(base_obj),
            best_backtest=base_bt,
            trials=[],
            wf_windows=None,
        )

    search_space = {
        inst: hp.quniform(inst, bounds[inst][0], bounds[inst][1], bounds[inst][2])
        for inst in target_insts
    }

    # ------------------------------------------------------------
    # Build initial ratios from current Setting.initial_ratio
    # ------------------------------------------------------------
    initial_ratios: Dict[str, float] = {}
    for inst in target_insts:
        cfg = settings.hedge_configs[inst]
        r0 = float(cfg.initial_ratio) if cfg.initial_ratio is not None else 0.0

        lb, ub, step = bounds[inst]

        # clamp into search bounds
        r0 = min(max(r0, lb), ub)

        # snap to quniform grid so that initial point matches search space
        if step > 0:
            n = round((r0 - lb) / step)
            r0 = lb + n * step

        r0 = float(round(r0, 10))
        initial_ratios[inst] = r0

    recorded_trials: List[HedgeOptTrial] = []

    def _objective(params: Dict[str, Any]):
        ratios = {inst: float(params[inst]) for inst in target_insts}
        trial_settings = copy.deepcopy(settings)

        for inst, r in ratios.items():
            trial_settings.hedge_configs[inst].initial_ratio = r

        bt = run_backtest(trial_settings, md)

        raw_obj = _compute_objective(bt, trial_settings.objectives)
        penalty = _apply_total_penalty(
            br=bt,
            trial_ratios=ratios,
            base_settings=settings,
        )
        obj_adj = raw_obj - penalty

        trial_no = len(recorded_trials) + 1
        trial_rec = HedgeOptTrial(
            ratios=ratios,
            objective_value=float(obj_adj),
            overall_pnl=float(bt.overall_metrics.total_pnl),
            overall_sharpe=float(bt.overall_metrics.ann_sharpe),
            overall_max_dd=float(bt.overall_metrics.max_drawdown),
        )
        recorded_trials.append(trial_rec)

        if _DEBUG_OPT:
            print(
                f"[OPT][TRIAL {trial_no:03d}] "
                f"raw_obj={raw_obj:.12f} "
                f"penalty={penalty:.12f} "
                f"obj={obj_adj:.12f} "
                f"pnl={trial_rec.overall_pnl:.6f} "
                f"sharpe={trial_rec.overall_sharpe:.6f} "
                f"maxdd={trial_rec.overall_max_dd:.6f} "
                f"ratios={trial_rec.ratios}"
            )

        return {"loss": -obj_adj, "status": STATUS_OK}

    requested_total_evals = settings.max_evaluation if settings.max_evaluation > 0 else 50


    if _DEBUG_OPT:
        print("\n[OPT] ===== start optimize_hyperopt =====")
        print(f"[OPT] requested_total_evals={requested_total_evals}")
        print(f"[OPT] target_insts={target_insts}")
        print(f"[OPT] initial_ratios={initial_ratios}")

    _objective(initial_ratios)

    remaining_evals = max(requested_total_evals - 1, 0)

    if _DEBUG_OPT:
        print(f"[OPT] remaining_evals={remaining_evals}")

    if remaining_evals > 0:
        trials = Trials()
        fmin(
            fn=_objective,
            space=search_space,
            algo=tpe.suggest,
            max_evals=remaining_evals,
            trials=trials,
            rstate=np.random.default_rng(42),
            show_progressbar=True,
        )

    if not recorded_trials:
        raise RuntimeError("No trials were recorded in _optimize_hyperopt().")

    if _DEBUG_OPT:
        print("\n[OPT] ===== trial summary (sorted by objective_value desc) =====")
        ranked = sorted(
            enumerate(recorded_trials, start=1),
            key=lambda t: t[1].objective_value,
            reverse=True,
        )
        for rank, (idx, tr) in enumerate(ranked, start=1):
            print(
                f"[OPT][RANK {rank:03d}] "
                f"trial_idx={idx:03d} "
                f"obj={tr.objective_value:.6f} "
                # f"pnl={tr.overall_pnl:.6f} "
                # f"sharpe={tr.overall_sharpe:.6f} "
                # f"maxdd={tr.overall_max_dd:.6f} "
                f"ratios={tr.ratios}"
            )

    # Pick best trial from all evaluated trials, including initial trial
    best_trial = max(recorded_trials, key=lambda x: x.objective_value)
    best_ratios = dict(best_trial.ratios)

    if _DEBUG_OPT:
        print("\n[OPT] ===== selected best trial =====")
        print(
            f"[OPT][BEST] "
            f"obj={best_trial.objective_value:.6f} "
            # f"pnl={best_trial.overall_pnl:.6f} "
            # f"sharpe={best_trial.overall_sharpe:.6f} "
            # f"maxdd={best_trial.overall_max_dd:.6f} "
            # f"ratios={best_trial.ratios}"
        )
        print(f"[OPT][INIT] initial_ratios={initial_ratios}")

    best_settings = copy.deepcopy(settings)
    for inst, r in best_ratios.items():
        best_settings.hedge_configs[inst].initial_ratio = r

    best_bt = run_backtest(best_settings, md)
    best_obj = _compute_objective(best_bt, best_settings.objectives)
    best_obj -= _apply_total_penalty(
        br=best_bt,
        trial_ratios=best_ratios,
        base_settings=settings,
    )

    if _DEBUG_OPT:
        print(
            f"[OPT][FINAL] best_objective_value={best_obj:.6f} "
            f"best_ratios={best_ratios}"
        )
        print("[OPT] ===== end optimize_hyperopt =====\n")

    return HedgeOptResult(
        best_settings=best_settings,
        best_ratios=best_ratios,
        best_objective_value=float(best_obj),
        best_backtest=best_bt,
        trials=recorded_trials,
        wf_windows=None,
    )

def _optimize_joint_hyperopt(settings: Settings, md: MarketData) -> HedgeOptResult:
  
  
    np.random.seed(42)

    target_insts: List[str] = []
    bounds: Dict[str, Tuple[float, float, float]] = {}

    for inst, cfg in settings.hedge_configs.items():
        if (
            getattr(cfg, "optimize", False)
            and cfg.lower_bound is not None
            and cfg.upper_bound is not None
            and cfg.steps is not None
        ):
            step = (cfg.upper_bound - cfg.lower_bound) / max(cfg.steps - 1, 1)
            target_insts.append(inst)
            bounds[inst] = (float(cfg.lower_bound), float(cfg.upper_bound), float(step))

    targets = _get_rule_optimization_targets(settings)
    search_space: Dict[str, Any] = {}

    # hedge ratios
    for inst in target_insts:
        lb, ub, st = bounds[inst]
        search_space[inst] = hp.quniform(inst, lb, ub, st)

    # rule params
    for t in targets:
        rn = getattr(t, "rule_name", None)
        param_raw = getattr(t, "parameter", None)
        kind = getattr(t, "kind", None)
        space = getattr(t, "space", None)
        if not rn or not param_raw or space is None:
            continue

        if kind == "rule_value":
            key = "value"
        elif kind == "rule_ratio":
            key = "ratio_adjustment"
        else:
            key = str(param_raw).strip()

        # value = price is a dynamic threshold, not a numeric search variable.
        # Skip building an optimizer search space for it.
        if key == "value":
            sys_cfg = getattr(settings, "indicator_rule_system", None)
            runtime_params = {}
            if isinstance(sys_cfg, dict):
                runtime_params = sys_cfg.get("rule_runtime_params", {})
                if not isinstance(runtime_params, dict):
                    runtime_params = {}

            cur_value = None
            if rn in runtime_params and isinstance(runtime_params.get(rn), dict):
                cur_value = runtime_params[rn].get("value", None)

            default_value = getattr(t, "default_value", None)

            if _is_price_rule_value(cur_value) or _is_price_rule_value(default_value):
                print(
                    f"[OPT][SKIP RULE VALUE] Rule='{rn}', value='price' is dynamic; "
                    f"skip numeric optimization for rule value."
                )
                continue

        lb = getattr(space, "lower", None)
        ub = getattr(space, "upper", None)
        steps = getattr(space, "steps", None)
        if lb is None or ub is None or steps is None or steps <= 0:
            continue

        step = (float(ub) - float(lb)) / max(int(steps) - 1, 1)
        if step <= 0:
            step = 1.0

        sk = f"rule::{rn}::{key}"
        search_space[sk] = hp.quniform(sk, float(lb), float(ub), float(step))

    if not search_space:
        base_bt = run_backtest(settings, md)
        base_obj = _compute_objective(base_bt, settings.objectives)
        return HedgeOptResult(
            best_settings=settings,
            best_ratios={},
            best_objective_value=float(base_obj),
            best_backtest=base_bt,
            trials=[],
            wf_windows=None,
        )


    initial_point: Dict[str, float] = {}

    for inst in target_insts:
        cfg = settings.hedge_configs[inst]
        r0 = float(cfg.initial_ratio) if cfg.initial_ratio is not None else 0.0

        lb, ub, step = bounds[inst]
        r0 = min(max(r0, lb), ub)

        if step > 0:
            n = round((r0 - lb) / step)
            r0 = lb + n * step

        initial_point[inst] = float(round(r0, 10))

    sys_cfg = getattr(settings, "indicator_rule_system", None)
    runtime_params = {}
    if isinstance(sys_cfg, dict):
        runtime_params = sys_cfg.get("rule_runtime_params", {})
        if not isinstance(runtime_params, dict):
            runtime_params = {}

    for t in targets:
        rn = getattr(t, "rule_name", None)
        param_raw = getattr(t, "parameter", None)
        kind = getattr(t, "kind", None)
        space = getattr(t, "space", None)
        if not rn or not param_raw or space is None:
            continue
        if rn not in runtime_params:
            continue
        if not isinstance(runtime_params[rn], dict):
            continue

        if kind == "rule_value":
            key = "value"
        elif kind == "rule_ratio":
            key = "ratio_adjustment"
        else:
            key = str(param_raw).strip()

        if key not in runtime_params[rn]:
            continue

        sk = f"rule::{rn}::{key}"

        lb = getattr(space, "lower", None)
        ub = getattr(space, "upper", None)
        steps = getattr(space, "steps", None)
        if lb is None or ub is None or steps is None or steps <= 0:
            continue

        step = (float(ub) - float(lb)) / max(int(steps) - 1, 1)
        if step <= 0:
            step = 1.0

        v0 = _coerce_rule_param_value(key, runtime_params[rn][key])
        try:
            v0 = float(v0)
        except Exception:
            continue

        v0 = min(max(v0, float(lb)), float(ub))
        n = round((v0 - float(lb)) / step)
        v0 = float(lb) + n * step

        v0 = _coerce_rule_param_value(key, v0)
        try:
            v0 = float(v0)
        except Exception:
            continue

        initial_point[sk] = float(round(v0, 10))

    trials_hp = Trials()
    recorded_trials: List[HedgeOptTrial] = []
    invalid_loss_count = 0

    def _objective(params: Dict[str, Any]):
        nonlocal invalid_loss_count

        try:
            trial_settings = copy.deepcopy(settings)

            ratios: Dict[str, float] = {}
            for inst in target_insts:
                if inst in params:
                    r = float(params[inst])
                    trial_settings.hedge_configs[inst].initial_ratio = r
                    ratios[inst] = r

            _apply_rule_trial_params(trial_settings, params, targets)

            bt = run_backtest(trial_settings, md)
            obj = _compute_objective(bt, trial_settings.objectives)

            obj_adj = obj - _apply_total_penalty(
                br=bt,
                trial_ratios=ratios,
                base_settings=settings,
            )

            loss = -float(obj_adj)

            if not np.isfinite(loss):
                invalid_loss_count += 1
                if invalid_loss_count <= 5:
                    print("[HYPEROPT][JOINT][INVALID LOSS]")
                    print("[HYPEROPT][JOINT][PARAMS]", params)
                    print("[HYPEROPT][JOINT][OBJ]", obj)
                    print("[HYPEROPT][JOINT][OBJ_ADJ]", obj_adj)

                return {"loss": 1e9, "status": STATUS_OK}

            recorded_trials.append(
                HedgeOptTrial(
                    ratios=ratios,
                    rule_params=_extract_best_rule_params_from_space(params),
                    objective_value=float(obj_adj),
                    overall_pnl=float(bt.overall_metrics.total_pnl),
                    overall_sharpe=float(bt.overall_metrics.ann_sharpe),
                    overall_max_dd=float(bt.overall_metrics.max_drawdown),
                )
            )

            return {"loss": loss, "status": STATUS_OK}

        except Exception as e:
            invalid_loss_count += 1
            if invalid_loss_count <= 5:
                print("[HYPEROPT][JOINT][FAIL] trial failed")
                print("[HYPEROPT][JOINT][FAIL] params =", params)
                print("[HYPEROPT][JOINT][FAIL] error =", repr(e))

            return {"loss": 1e9, "status": STATUS_OK}

    requested_total_evals = settings.max_evaluation if settings.max_evaluation > 0 else 100

    # Always evaluate current setting first.
    _objective(initial_point)

    remaining_evals = max(int(requested_total_evals) - 1, 0)

    if remaining_evals > 0:
        try:
            fmin(
                fn=_objective,
                space=search_space,
                algo=tpe.suggest,
                max_evals=remaining_evals,
                trials=trials_hp,
                rstate=np.random.default_rng(42),
                show_progressbar=True,
            )
        except AllTrialsFailed as e:
            print("[ERROR] AllTrialsFailed:", repr(e))
            print("[ERROR] fallback to initial/current setting")
        except Exception as e:
            print("[ERROR] fmin failed:", repr(e))
            print("[ERROR] fallback to initial/current setting")

    if not recorded_trials:
        best_params = dict(initial_point)
    else:
        best_trial = max(recorded_trials, key=lambda x: x.objective_value)
        best_params = {}
        best_params.update(best_trial.ratios or {})
        best_params.update(best_trial.rule_params or {})

    best_full_params: Dict[str, Any] = {}
    if len(trials_hp.trials) > 0:
        best_loss = None
        best_tid = None

        for tr in trials_hp.trials:
            result = tr.get("result", {})
            loss = result.get("loss", None)
            status = result.get("status", None)

            if status != STATUS_OK or loss is None:
                continue

            try:
                loss_f = float(loss)
            except Exception:
                continue

            if not np.isfinite(loss_f):
                continue

            if loss_f >= 1e9:
                continue

            if (best_loss is None) or (loss_f < best_loss):
                best_loss = loss_f
                best_tid = tr.get("tid", None)

        if best_tid is not None:
            for tr in trials_hp.trials:
                if tr.get("tid", None) == best_tid:
                    vals = tr.get("misc", {}).get("vals", {})
                    for k, v in vals.items():
                        if isinstance(v, list) and len(v) > 0:
                            best_full_params[k] = v[0]
                    break

    best_settings = copy.deepcopy(settings)
    best_ratios: Dict[str, float] = {}

    src_params = best_full_params if best_full_params else initial_point.copy()
    if best_params:
        src_params.update(best_params)

    for inst in target_insts:
        if inst in src_params:
            r = float(src_params[inst])
            best_settings.hedge_configs[inst].initial_ratio = r
            best_ratios[inst] = r

    _apply_rule_trial_params(best_settings, src_params, targets)
    _attach_best_rule_params(best_settings, _extract_best_rule_params_from_space(src_params))

    best_bt = run_backtest(best_settings, md)
    best_obj = _compute_objective(best_bt, best_settings.objectives)
    best_obj -= _apply_total_penalty(
        br=best_bt,
        trial_ratios=best_ratios,
        base_settings=settings,
    )

    if not np.isfinite(float(best_obj)):
        best_obj = -1e9

    return HedgeOptResult(
        best_settings=best_settings,
        best_ratios=best_ratios,
        best_objective_value=float(best_obj),
        best_backtest=best_bt,
        trials=recorded_trials,
        wf_windows=None,
    )


def _to_ts(x) -> pd.Timestamp:
    if isinstance(x, pd.Timestamp):
        return x
    return pd.to_datetime(x)


def _slice_market_data(md: MarketData, start: pd.Timestamp, end: pd.Timestamp) -> MarketData:
    def _slice_df(df: Optional[pd.DataFrame]) -> Optional[pd.DataFrame]:
        if df is None:
            return None

        if df.empty:
            return df

        df = df.copy()

        if not isinstance(df.index, pd.DatetimeIndex):
            df.index = pd.to_datetime(df.index)

        df = df.sort_index()

        mask = (df.index >= start) & (df.index <= end)
        return df.loc[mask]

    price_s = _slice_df(md.price)
    delta_s = _slice_df(md.delta)
    pnl_s = _slice_df(getattr(md, "pnl", None))

    md_slice = MarketData(
        price=price_s,
        delta=delta_s,
        pnl=pnl_s,
    )


    full_indicator_price = getattr(md, "indicator_price", None)

    if full_indicator_price is None:
        full_indicator_price = md.price

    if full_indicator_price is not None:
        full_indicator_price = full_indicator_price.copy()

        if not isinstance(full_indicator_price.index, pd.DatetimeIndex):
            full_indicator_price.index = pd.to_datetime(full_indicator_price.index)

        full_indicator_price = full_indicator_price.sort_index()

    setattr(md_slice, "indicator_price", full_indicator_price)

    return md_slice


def _aggregate_wf_ratios(wf_windows: List[WFWindowResult]) -> Dict[str, float]:
   
   
    if not wf_windows:
        return {}

    ratio_sum: Dict[str, float] = defaultdict(float)
    w_sum: Dict[str, float] = defaultdict(float)

    for w in wf_windows:
        bt = w.test_backtest
        pnl = float(getattr(bt.overall_metrics, "total_pnl", 0.0) or 0.0) if getattr(bt, "overall_metrics", None) is not None else 0.0
        weight = abs(pnl) + 1.0

        for inst, r in (w.best_ratios or {}).items():
            ratio_sum[inst] += float(r) * weight
            w_sum[inst] += weight

    out: Dict[str, float] = {}
    for inst, s in ratio_sum.items():
        if w_sum[inst] > 0:
            out[inst] = float(s / w_sum[inst])
    return out


def _optimize_walkforward(settings: Settings, md: MarketData, method: str) -> HedgeOptResult:
    price_df = md.price.copy()
    if not isinstance(price_df.index, pd.DatetimeIndex):
        price_df.index = pd.to_datetime(price_df.index)
    price_df = price_df.sort_index()

    full_dates = price_df.index

    bt_start = _to_ts(settings.backtest_start) if settings.backtest_start is not None else full_dates[0]
    bt_end = _to_ts(settings.backtest_end) if settings.backtest_end is not None else full_dates[-1]
    mask = (full_dates >= bt_start) & (full_dates <= bt_end)
    dates = full_dates[mask]

    if dates.empty:
        raise ValueError("在設定的 backtest_start / backtest_end 區間沒有任何價格資料。")

    train_days = int(settings.train_window)
    test_days = int(settings.test_window)

    try:
        windows_idx = _build_rolling_windows(dates, train_days, test_days)
    except ValueError:
        windows_idx = []

    if not windows_idx:
        has_rule_opt = _has_rule_optimization_targets(settings)

        if method == "grid":
            return _optimize_grid(settings, md)
        if method == "optuna":
            return _optimize_joint_optuna(settings, md) if has_rule_opt else _optimize_optuna(settings, md)
        return _optimize_joint_hyperopt(settings, md) if has_rule_opt else _optimize_hyperopt(settings, md)

    wf_windows: List[WFWindowResult] = []
    all_net_pnl: List[pd.Series] = []
    all_eln_pnl: List[pd.Series] = []
    all_hedge_pnl: List[pd.Series] = []
    all_trials: List[HedgeOptTrial] = []
    total_trades = 0

    def _run_train_optimization(
        train_settings: Settings,
        md_train: MarketData,
    ) -> HedgeOptResult:
        _init_objective_context(train_settings, md_train)
        has_rule_opt_local = _has_rule_optimization_targets(train_settings)

        if method == "grid":
            return _optimize_grid(train_settings, md_train)
        if method.startswith("optuna"):
            return _optimize_joint_optuna(train_settings, md_train) if has_rule_opt_local else _optimize_optuna(train_settings, md_train)

        return _optimize_joint_hyperopt(train_settings, md_train) if has_rule_opt_local else _optimize_hyperopt(train_settings, md_train)

    # last_test_end_idx = -1

    for win_id, (tr_s, tr_e, te_s, te_e) in enumerate(windows_idx, start=1):
        tr_dates = dates[tr_s: tr_e + 1]
        te_dates = dates[te_s: te_e + 1]

        tr_start, tr_end = tr_dates[0], tr_dates[-1]
        te_start, te_end = te_dates[0], te_dates[-1]

        md_train = _slice_market_data(md, tr_start, tr_end)
        train_settings = copy.deepcopy(settings)
        train_settings.backtest_start = tr_start
        train_settings.backtest_end = tr_end

        train_res = _run_train_optimization(train_settings, md_train)

        best_ratios_w = train_res.best_ratios
        all_trials.extend(train_res.trials)
        train_bt = train_res.best_backtest

        has_rule_opt = _has_rule_optimization_targets(train_settings)

        best_rule_params_w: Dict[str, Any] = {}
        if has_rule_opt:
            sys = getattr(train_res.best_settings, "indicator_rule_system", None)
            if isinstance(sys, dict):
                v = sys.get("best_rule_params", {})
                if isinstance(v, dict):
                    best_rule_params_w = dict(v)

        md_test = _slice_market_data(md, te_start, te_end)
        test_settings = copy.deepcopy(settings)
        test_settings.backtest_start = te_start
        test_settings.backtest_end = te_end

        for inst, r in best_ratios_w.items():
            test_settings.hedge_configs[inst].initial_ratio = r

        if has_rule_opt:
            test_settings.indicator_rule_system = copy.deepcopy(
                getattr(train_res.best_settings, "indicator_rule_system", None)
            )

        bt_test = run_backtest(test_settings, md_test)

        wf_windows.append(
            WFWindowResult(
                window_index=win_id,
                train_start=tr_start,
                train_end=tr_end,
                test_start=te_start,
                test_end=te_end,
                best_ratios=best_ratios_w,
                best_rule_params=best_rule_params_w,
                train_backtest=train_bt,
                test_backtest=bt_test,
                is_train_only_tail=False,
            )
        )

        all_net_pnl.append(bt_test.net_pnl)
        all_eln_pnl.append(bt_test.eln_pnl)
        all_hedge_pnl.append(bt_test.hedge_pnl)
        total_trades += bt_test.overall_metrics.n_trades

    #     last_test_end_idx = te_e

    # tail_start_idx = last_test_end_idx + 1
    # tail_dates = dates[tail_start_idx:] if tail_start_idx < len(dates) else pd.DatetimeIndex([])

    # if len(tail_dates) > 0:
    #     tail_train_start = tail_dates[0]
    #     tail_train_end = tail_dates[-1]

    #     md_train_tail = _slice_market_data(md, tail_train_start, tail_train_end)
    #     train_settings_tail = copy.deepcopy(settings)
    #     train_settings_tail.backtest_start = tail_train_start
    #     train_settings_tail.backtest_end = tail_train_end

    #     train_res_tail = _run_train_optimization(train_settings_tail, md_train_tail)

    #     best_ratios_tail = train_res_tail.best_ratios
    #     all_trials.extend(train_res_tail.trials)
    #     train_bt_tail = train_res_tail.best_backtest

    #     has_rule_opt_tail = _has_rule_optimization_targets(train_settings_tail)

    #     best_rule_params_tail: Dict[str, Any] = {}
    #     if has_rule_opt_tail:
    #         sys = getattr(train_res_tail.best_settings, "indicator_rule_system", None)
    #         if isinstance(sys, dict):
    #             v = sys.get("best_rule_params", {})
    #             if isinstance(v, dict):
    #                 best_rule_params_tail = dict(v)

    #     wf_windows.append(
    #         WFWindowResult(
    #             window_index=len(wf_windows) + 1,
    #             train_start=tail_train_start,
    #             train_end=tail_train_end,
    #             test_start=None,
    #             test_end=None,
    #             best_ratios=best_ratios_tail,
    #             best_rule_params=best_rule_params_tail,
    #             train_backtest=train_bt_tail,
    #             test_backtest=None,
    #             is_train_only_tail=True,
    #         )
    #     )

    wf_bt = wf_windows[0].test_backtest if wf_windows and wf_windows[0].test_backtest is not None else wf_windows[0].train_backtest

    if all_net_pnl:
        net_all = pd.concat(all_net_pnl).sort_index()
        eln_all = pd.concat(all_eln_pnl).sort_index()
        hedge_all = pd.concat(all_hedge_pnl).sort_index()

        net_all.index = pd.to_datetime(net_all.index)
        eln_all.index = pd.to_datetime(eln_all.index)
        hedge_all.index = pd.to_datetime(hedge_all.index)

        overall_metrics = _calc_perf_metrics(net_all, n_trades=total_trades)

        template_bt = next(
            (w.test_backtest for w in wf_windows if w.test_backtest is not None),
            wf_windows[0].train_backtest,
        )

        wf_bt = copy.deepcopy(template_bt)
        wf_bt.net_pnl = net_all
        wf_bt.eln_pnl = eln_all
        wf_bt.hedge_pnl = hedge_all

        wf_bt.backtest_start = pd.Timestamp(net_all.index[0])
        wf_bt.backtest_end = pd.Timestamp(net_all.index[-1])

        wf_bt.overall_metrics = overall_metrics
        wf_bt.overall_pnl = overall_metrics.total_pnl
        wf_bt.overall_sharpe = overall_metrics.ann_sharpe
        wf_bt.overall_max_dd = overall_metrics.max_drawdown
        wf_bt.n_trades = overall_metrics.n_trades
        wf_bt.hit_ratio = overall_metrics.hit_ratio
        wf_bt.volatility = overall_metrics.volatility
        wf_bt.train_metrics = overall_metrics
        wf_bt.test_metrics = overall_metrics

    _init_objective_context(settings, md)
    best_obj = _compute_objective(wf_bt, settings.objectives)

    final_best_ratios = _aggregate_wf_ratios([w for w in wf_windows if not w.is_train_only_tail])

    if not final_best_ratios and wf_windows:
        final_best_ratios = dict(wf_windows[-1].best_ratios)

    final_best_rule_params = {}
    non_tail_windows = [w for w in wf_windows if not w.is_train_only_tail]
    if non_tail_windows:
        final_best_rule_params = non_tail_windows[-1].best_rule_params
    elif wf_windows:
        final_best_rule_params = wf_windows[-1].best_rule_params

    best_settings = copy.deepcopy(settings)
    for inst, r in final_best_ratios.items():
        if inst in best_settings.hedge_configs:
            best_settings.hedge_configs[inst].initial_ratio = r

    if isinstance(getattr(best_settings, "indicator_rule_system", None), dict):
        _attach_best_rule_params(best_settings, final_best_rule_params)

    return HedgeOptResult(
        best_settings=best_settings,
        best_ratios=final_best_ratios,
        best_objective_value=float(best_obj),
        best_backtest=wf_bt,
        trials=all_trials,
        wf_windows=wf_windows,
    )

def optimize_hedge_ratios(settings: Settings, md: MarketData) -> HedgeOptResult:
    method = (settings.optimization_method or "hyperopt").lower()
    # print(f"[DEBUG] optimization_method = {method}")

    _init_objective_context(settings, md)

    has_wf = (
        settings.train_window is not None
        and settings.test_window is not None
        and settings.train_window > 0
        and settings.test_window > 0
        and settings.backtest_start is not None
        and settings.backtest_end is not None
    )

    if has_wf:

        # print("[DEBUG] entering walk-forward optimization")
        return _optimize_walkforward(settings, md, method)

    if method != "grid" and _has_rule_optimization_targets(settings):
        if method.startswith("optuna"):
            # print("[DEBUG] using JOINT OPTUNA")
            return _optimize_joint_optuna(settings, md)
        # print("[DEBUG] using JOINT HYPEROPT")
        return _optimize_joint_hyperopt(settings, md)

    if method == "grid":
        # print("[DEBUG] using GRID")
        return _optimize_grid(settings, md)
    if method.startswith("optuna"):
        # print("[DEBUG] using OPTUNA")
        return _optimize_optuna(settings, md)

    # print("[DEBUG] using HYPEROPT")
    return _optimize_hyperopt(settings, md)
