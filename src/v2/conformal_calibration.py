"""Post-Hoc Temperature Scaling & Split-Conformal Selective Abstention (Phase 5A, Novelty 4).

Calibrates 3-class neural verifiers outputting logits `z in R^{N x 3}` in canonical class order:
    0 -> SUPPORTED
    1 -> INSUFFICIENT
    2 -> CONTRADICTED

All calibration parameters (`temperature`, conformal selective thresholds `tau_sup` & `tau_con`,
and frozen primary operating point `dev_conformal`) are fit strictly on the untouched calibration
split (`bench.dev`, `n = 209`, for Dev -> Test; or `fold.train_df`, `n ~ 343`, inside each
strictly drug-disjoint 5-fold CV fold).

Design invariants:
  - Always invokes `bench.assert_no_test_drug_leakage(...)` when calibrating on Dev (`enforce_no_test_leakage=True`).
  - Exact one-sided Clopper-Pearson upper confidence bounds via `scipy.stats.beta.ppf` supporting
    effective sample sizes `n_eff = (sum w)^2 / sum(w^2)`.
  - Guaranteed monotonic threshold selection across risk levels `alpha` (falling back to the
    most conservative grid ceiling `tau_max` with `ucb_bound_met=False` whenever `alpha` lies
    below the finite-sample floor `1 - delta^(1/n_eff)`).
  - Conservative tie-breaking on `p_sup == p_con` -> abstains (`INSUFFICIENT`), guaranteeing
    mutually exclusive `accepted_mask` and `flagged_mask`.
  - Zero module-level mutable global state; zero network or GPU calls.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
from scipy.optimize import minimize_scalar
from scipy.special import log_softmax, softmax
from scipy.stats import beta as beta_dist

from src.v2.benchmark import UnifiedBenchmark, evaluate_predictions

# ---------------------------------------------------------------------------
# Constants & Canonical Class Indices
# ---------------------------------------------------------------------------

IDX_SUPPORTED: int = 0
IDX_INSUFFICIENT: int = 1
IDX_CONTRADICTED: int = 2

DEFAULT_ACCEPT_ALPHAS: tuple[float, ...] = (0.01, 0.02, 0.05, 0.10)
DEFAULT_FLAG_ALPHAS: tuple[float, ...] = (0.005, 0.01, 0.025, 0.05)
DEFAULT_DELTA: float = 0.05
DEFAULT_TAU_MIN: float = 0.35
DEFAULT_TAU_MAX: float = 0.99
DEFAULT_TAU_STEP: float = 0.01

CONFORMAL_CURVES_COLUMNS: tuple[str, ...] = (
    "model_id",
    "input_mode",
    "evidence_regime",
    "eval_split",
    "target_alpha_accept",
    "target_alpha_flag",
    "tau_sup",
    "tau_con",
    "ucb_bound_met_accept",
    "ucb_bound_met_flag",
    "cal_emp_far",
    "cal_ucb_far",
    "cal_emp_ffr",
    "cal_ucb_ffr",
    "coverage",
    "precision",
    "false_sensitivity",
    "false_sensitivity_raw",
    "false_flag_rate",
    "contradiction_precision",
    "n_accepted",
    "n_flagged",
)


# ---------------------------------------------------------------------------
# Dataclasses
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class ThresholdCalibrationPoint:
    """Calibrated selective threshold for a single target risk `alpha`."""

    target_alpha: float
    tau: float
    ucb_bound_met: bool
    cal_emp_risk: float
    cal_ucb_risk: float
    cal_n_eff: float
    cal_n_selected: int


@dataclass(frozen=True)
class ConformalCalibrationResult:
    """Complete temperature + Split-Conformal selective risk calibration artifact."""

    temperature: float
    nll_before: float
    nll_after: float
    delta: float
    primary_tau_sup: float
    primary_tau_con: float
    primary_cal_precision: float | None
    primary_cal_coverage: float | None
    primary_cal_ffr: float | None
    primary_cal_false_sensitivity: float | None
    accept_points: tuple[ThresholdCalibrationPoint, ...]
    flag_points: tuple[ThresholdCalibrationPoint, ...]


# ---------------------------------------------------------------------------
# Temperature Scaling
# ---------------------------------------------------------------------------


def _as_logits_2d(logits: np.ndarray | Sequence[Sequence[float]]) -> np.ndarray:
    arr = np.asarray(logits, dtype=np.float64)
    if arr.ndim != 2 or arr.shape[1] != 3:
        raise ValueError(f"Expected logits of shape (N, 3), got {arr.shape}")
    if not np.all(np.isfinite(arr)):
        raise ValueError("Non-finite values found in logits")
    return arr


def _as_weights(n: int, weights: np.ndarray | Sequence[float] | None) -> np.ndarray:
    if weights is None:
        return np.ones(n, dtype=np.float64)
    w = np.asarray(weights, dtype=np.float64)
    if len(w) != n:
        raise ValueError(f"Weights length {len(w)} does not match N={n}")
    if np.any(np.isnan(w)) or np.any(w < 0):
        raise ValueError("Weights must be finite and non-negative")
    return w


def apply_temperature_scaling(
    logits: np.ndarray | Sequence[Sequence[float]],
    temperature: float,
) -> np.ndarray:
    """Return calibrated 3-class probabilities `softmax(logits / temperature)`."""
    if temperature <= 0 or not np.isfinite(temperature):
        raise ValueError(f"Temperature must be positive and finite, got {temperature}")
    z = _as_logits_2d(logits)
    return softmax(z / float(temperature), axis=1)


def weighted_nll(
    logits: np.ndarray | Sequence[Sequence[float]],
    targets: np.ndarray | Sequence[int],
    temperature: float = 1.0,
    weights: np.ndarray | Sequence[float] | None = None,
) -> float:
    """Compute weighted mean negative log-likelihood for 3-class logits at `temperature`."""
    z = _as_logits_2d(logits)
    y = np.asarray(targets, dtype=np.int64)
    if len(y) != len(z):
        raise ValueError(f"Targets length {len(y)} does not match logits length {len(z)}")
    if len(y) == 0:
        return 0.0
    w = _as_weights(len(y), weights)
    w_sum = float(w.sum())
    if w_sum <= 0:
        return 0.0
    log_p = log_softmax(z / float(temperature), axis=1)
    chosen = log_p[np.arange(len(y)), y]
    return float(-(w * chosen).sum() / w_sum)


def fit_temperature_scaling(
    logits: np.ndarray | Sequence[Sequence[float]],
    targets: np.ndarray | Sequence[int],
    weights: np.ndarray | Sequence[float] | None = None,
    *,
    t_min: float = 0.1,
    t_max: float = 10.0,
) -> tuple[float, float, float]:
    """Fit scalar temperature `T in [t_min, t_max]` minimizing weighted NLL.

    Returns `(temperature, nll_before, nll_after)` guaranteeing `nll_after <= nll_before`.
    """
    z = _as_logits_2d(logits)
    y = np.asarray(targets, dtype=np.int64)
    w = _as_weights(len(y), weights)

    nll_before = weighted_nll(z, y, temperature=1.0, weights=w)
    if len(y) == 0 or float(w.sum()) <= 0:
        return (1.0, nll_before, nll_before)

    res = minimize_scalar(
        lambda t: weighted_nll(z, y, temperature=float(t), weights=w),
        bounds=(float(t_min), float(t_max)),
        method="bounded",
        options={"xatol": 1e-5},
    )
    cand_t = float(res.x) if res.success else 1.0
    cand_nll = weighted_nll(z, y, temperature=cand_t, weights=w)
    if cand_nll <= nll_before + 1e-12:
        return (cand_t, nll_before, min(cand_nll, nll_before))
    return (1.0, nll_before, nll_before)


def benchmark_labels_to_3class_targets(labels: Sequence[str] | pd.Series) -> np.ndarray:
    """Map benchmark expert labels (`TRUE/FALSE/UNCERTAIN/NOT_CHECKABLE`) to `[0, 1, 2]`."""
    mapping = {
        "TRUE": IDX_SUPPORTED,
        "SUPPORTED": IDX_SUPPORTED,
        "FALSE": IDX_CONTRADICTED,
        "CONTRADICTED": IDX_CONTRADICTED,
        "UNCERTAIN": IDX_INSUFFICIENT,
        "NOT_CHECKABLE": IDX_INSUFFICIENT,
        "INSUFFICIENT": IDX_INSUFFICIENT,
    }
    out = np.empty(len(labels), dtype=np.int64)
    for i, raw in enumerate(labels):
        key = str(raw).strip().upper()
        if key not in mapping:
            raise ValueError(f"Unrecognized label for 3-class target mapping: {raw!r}")
        out[i] = mapping[key]
    return out


# ---------------------------------------------------------------------------
# Exact Clopper-Pearson Upper Confidence Bound & Selective Prediction
# ---------------------------------------------------------------------------


def clopper_pearson_ucb(k: float, n_eff: float, delta: float = DEFAULT_DELTA) -> float:
    """Exact one-sided `(1 - delta)` Clopper-Pearson upper confidence bound for binomial risk.

    Supports continuous effective sample sizes `n_eff = (sum w)^2 / sum(w^2)` via the exact
    Beta quantile identity `Beta.ppf(1 - delta, k + 1, n_eff - k)`, reducing identically to
    `1 - delta^(1 / n_eff)` at `k = 0` and exact Clopper-Pearson for integer `(k, n)`.
    """
    if not (0.0 < delta < 1.0):
        raise ValueError(f"delta must be in (0, 1), got {delta}")
    if n_eff <= 0.0:
        return 1.0
    k_clamped = max(0.0, float(k))
    if k_clamped >= n_eff:
        return 1.0
    if k_clamped == 0.0:
        return float(1.0 - (delta ** (1.0 / float(n_eff))))
    return float(beta_dist.ppf(1.0 - float(delta), k_clamped + 1.0, float(n_eff) - k_clamped))


def predict_selective(
    probs: np.ndarray | Sequence[Sequence[float]],
    tau_sup: float,
    tau_con: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Convert 3-class probabilities `(p_sup, p_ins, p_con)` into conservative selective verdicts.

    Ties (`p_sup == p_con`) ALWAYS abstain (`INSUFFICIENT`), and `accepted_mask & flagged_mask`
    is guaranteed all-False.

    Returns `(accepted_mask, flagged_mask, verdict_strings)`.
    """
    p = _as_logits_2d(probs)
    p_sup = p[:, IDX_SUPPORTED]
    p_con = p[:, IDX_CONTRADICTED]

    accepted = (p_sup >= float(tau_sup)) & (p_sup > p_con)
    flagged = (p_con >= float(tau_con)) & (p_con > p_sup)

    verdicts = np.full(len(p), "INSUFFICIENT", dtype=object)
    verdicts[accepted] = "SUPPORTED"
    verdicts[flagged] = "CONTRADICTED"
    return accepted, flagged, verdicts


def _tau_grid(
    tau_min: float = DEFAULT_TAU_MIN,
    tau_max: float = DEFAULT_TAU_MAX,
    tau_step: float = DEFAULT_TAU_STEP,
) -> np.ndarray:
    n_steps = int(round((tau_max - tau_min) / tau_step)) + 1
    grid = np.round(np.linspace(tau_min, tau_max, n_steps), 4)
    return grid


def _effective_n(weights: np.ndarray) -> float:
    w_sum = float(weights.sum())
    if w_sum <= 0.0:
        return 0.0
    w_sq = float((weights ** 2).sum())
    return (w_sum * w_sum) / w_sq if w_sq > 0.0 else 0.0


# ---------------------------------------------------------------------------
# Split-Conformal Risk-Controlled Threshold Selection (§7)
# ---------------------------------------------------------------------------


def select_acceptance_threshold(
    probs: np.ndarray,
    labels: np.ndarray,
    weights: np.ndarray,
    alpha_acc: float,
    *,
    delta: float = DEFAULT_DELTA,
    tau_grid: np.ndarray | None = None,
) -> ThresholdCalibrationPoint:
    """Select smallest `tau_sup` achieving Clopper-Pearson `UCB_{1-delta}(FAR) <= alpha_acc`.

    Falls back conservatively to `tau_max` with `ucb_bound_met=False` if no threshold achieves
    the finite-sample UCB bound (preserving strict monotonicity in `alpha_acc`).
    """
    grid = _tau_grid() if tau_grid is None else np.asarray(tau_grid, dtype=np.float64)
    p_sup = probs[:, IDX_SUPPORTED]
    p_con = probs[:, IDX_CONTRADICTED]
    is_true = labels == "TRUE"
    is_false = labels == "FALSE"
    is_decided = is_true | is_false

    last_stats = (float(grid[-1]), 0.0, 1.0, 0.0, 0)
    for tau in grid:
        sel = (p_sup >= tau) & (p_sup > p_con) & is_decided
        w_sel = weights[sel]
        n_sel = int(sel.sum())
        n_eff = _effective_n(w_sel)
        if n_sel == 0 or n_eff <= 0.0:
            emp_far = 0.0
            ucb_far = 1.0
        else:
            emp_far = float(weights[sel & is_false].sum() / w_sel.sum())
            ucb_far = clopper_pearson_ucb(emp_far * n_eff, n_eff, delta=delta)
        last_stats = (float(tau), emp_far, ucb_far, n_eff, n_sel)
        if n_sel > 0 and ucb_far <= float(alpha_acc):
            return ThresholdCalibrationPoint(
                target_alpha=float(alpha_acc),
                tau=float(tau),
                ucb_bound_met=True,
                cal_emp_risk=emp_far,
                cal_ucb_risk=ucb_far,
                cal_n_eff=n_eff,
                cal_n_selected=n_sel,
            )

    tau_fb, emp_fb, ucb_fb, neff_fb, nsel_fb = last_stats
    return ThresholdCalibrationPoint(
        target_alpha=float(alpha_acc),
        tau=tau_fb,
        ucb_bound_met=False,
        cal_emp_risk=emp_fb,
        cal_ucb_risk=ucb_fb,
        cal_n_eff=neff_fb,
        cal_n_selected=nsel_fb,
    )


def select_flagging_threshold(
    probs: np.ndarray,
    labels: np.ndarray,
    weights: np.ndarray,
    alpha_flg: float,
    *,
    delta: float = DEFAULT_DELTA,
    tau_grid: np.ndarray | None = None,
) -> ThresholdCalibrationPoint:
    """Select smallest `tau_con` achieving Clopper-Pearson `UCB_{1-delta}(FFR) <= alpha_flg` on TRUE items."""
    grid = _tau_grid() if tau_grid is None else np.asarray(tau_grid, dtype=np.float64)
    p_sup = probs[:, IDX_SUPPORTED]
    p_con = probs[:, IDX_CONTRADICTED]
    is_true = labels == "TRUE"
    w_true = weights[is_true]
    n_eff_true = _effective_n(w_true)
    w_true_sum = float(w_true.sum())

    last_stats = (float(grid[-1]), 0.0, 1.0, n_eff_true, 0)
    for tau in grid:
        flg = (p_con >= tau) & (p_con > p_sup)
        flg_true = flg & is_true
        n_flg_all = int(flg.sum())
        if w_true_sum <= 0.0 or n_eff_true <= 0.0:
            emp_ffr = 0.0
            ucb_ffr = 1.0
        else:
            emp_ffr = float(weights[flg_true].sum() / w_true_sum)
            ucb_ffr = clopper_pearson_ucb(emp_ffr * n_eff_true, n_eff_true, delta=delta)
        last_stats = (float(tau), emp_ffr, ucb_ffr, n_eff_true, n_flg_all)
        if w_true_sum > 0.0 and ucb_ffr <= float(alpha_flg):
            return ThresholdCalibrationPoint(
                target_alpha=float(alpha_flg),
                tau=float(tau),
                ucb_bound_met=True,
                cal_emp_risk=emp_ffr,
                cal_ucb_risk=ucb_ffr,
                cal_n_eff=n_eff_true,
                cal_n_selected=n_flg_all,
            )

    tau_fb, emp_fb, ucb_fb, neff_fb, nsel_fb = last_stats
    return ThresholdCalibrationPoint(
        target_alpha=float(alpha_flg),
        tau=tau_fb,
        ucb_bound_met=False,
        cal_emp_risk=emp_fb,
        cal_ucb_risk=ucb_fb,
        cal_n_eff=neff_fb,
        cal_n_selected=nsel_fb,
    )


def select_dev_primary_operating_point(
    cal_df: pd.DataFrame,
    probs: np.ndarray,
    *,
    weight_col: str | None = None,
    min_precision: float = 0.95,
    max_ffr: float = 0.025,
    tau_grid: np.ndarray | None = None,
) -> tuple[float, float, dict[str, Any]]:
    """Select frozen primary operating point `(tau_sup*, tau_con*)` strictly on `cal_df` (§7.3).

    Maximizes weighted coverage subject to weighted `precision >= min_precision`, and
    maximizes weighted false-claim sensitivity subject to weighted `FFR <= max_ffr`.
    """
    grid = _tau_grid() if tau_grid is None else np.asarray(tau_grid, dtype=np.float64)
    p_sup = probs[:, IDX_SUPPORTED]
    p_con = probs[:, IDX_CONTRADICTED]
    labels = cal_df["label"].to_numpy()
    is_true = labels == "TRUE"
    is_false = labels == "FALSE"
    is_decided = is_true | is_false
    w = (
        np.ones(len(cal_df), dtype=np.float64)
        if weight_col is None
        else cal_df[weight_col].to_numpy(dtype=np.float64)
    )
    w_total = float(w.sum())
    w_true_total = float(w[is_true].sum())
    w_false_total = float(w[is_false].sum())

    # 1. Select tau_sup* maximizing coverage subject to precision >= min_precision
    best_sup_feasible: tuple[float, float, float] | None = None  # (cov, prec, -tau)
    best_sup_fallback: tuple[float, float, float] | None = None  # (prec, cov, -tau)
    tau_sup_star = float(grid[-1])
    tau_sup_fb = float(grid[-1])

    for tau in grid:
        acc = (p_sup >= tau) & (p_sup > p_con)
        acc_dec = acc & is_decided
        w_acc_dec = float(w[acc_dec].sum())
        if w_acc_dec <= 0.0:
            continue
        prec = float(w[acc & is_true].sum() / w_acc_dec)
        cov = float(w[acc].sum() / w_total) if w_total > 0 else 0.0
        if prec >= float(min_precision):
            score = (cov, prec, -float(tau))
            if best_sup_feasible is None or score > best_sup_feasible:
                best_sup_feasible = score
                tau_sup_star = float(tau)
        fb_score = (prec, cov, -float(tau))
        if best_sup_fallback is None or fb_score > best_sup_fallback:
            best_sup_fallback = fb_score
            tau_sup_fb = float(tau)

    chosen_tau_sup = tau_sup_star if best_sup_feasible is not None else tau_sup_fb

    # 2. Select tau_con* maximizing false sensitivity subject to FFR <= max_ffr
    best_con_feasible: tuple[float, float, float, float] | None = None  # (w_sens, raw_sens, cprec, -tau)
    best_con_fallback: tuple[float, float, float] | None = None        # (-ffr, w_sens, tau)
    tau_con_star = float(grid[-1])
    tau_con_fb = float(grid[-1])
    n_false_raw = int(is_false.sum())

    for tau in grid:
        flg = (p_con >= tau) & (p_con > p_sup)
        ffr = float(w[flg & is_true].sum() / w_true_total) if w_true_total > 0 else 0.0
        w_sens = float(w[flg & is_false].sum() / w_false_total) if w_false_total > 0 else 0.0
        raw_sens = float((flg & is_false).sum() / n_false_raw) if n_false_raw > 0 else 0.0
        w_flg_dec = float(w[flg & is_decided].sum())
        cprec = float(w[flg & is_false].sum() / w_flg_dec) if w_flg_dec > 0 else 0.0
        if ffr <= float(max_ffr):
            score = (w_sens, raw_sens, cprec, -float(tau))
            if best_con_feasible is None or score > best_con_feasible:
                best_con_feasible = score
                tau_con_star = float(tau)
        fb_score = (-ffr, w_sens, float(tau))
        if best_con_fallback is None or fb_score > best_con_fallback:
            best_con_fallback = fb_score
            tau_con_fb = float(tau)

    chosen_tau_con = tau_con_star if best_con_feasible is not None else tau_con_fb

    acc_m, flg_m, _ = predict_selective(probs, chosen_tau_sup, chosen_tau_con)
    metrics = evaluate_predictions(cal_df, acc_m, flg_m, weight_col=weight_col)
    return chosen_tau_sup, chosen_tau_con, metrics


def calibrate_conformal_selective(
    cal_df: pd.DataFrame,
    cal_logits: np.ndarray | Sequence[Sequence[float]],
    *,
    bench: UnifiedBenchmark | None = None,
    enforce_no_test_leakage: bool = True,
    weight_col: str | None = None,
    accept_alphas: Sequence[float] = DEFAULT_ACCEPT_ALPHAS,
    flag_alphas: Sequence[float] = DEFAULT_FLAG_ALPHAS,
    delta: float = DEFAULT_DELTA,
    min_precision: float = 0.95,
    max_ffr: float = 0.025,
    tau_grid: np.ndarray | None = None,
    fit_temp: bool = True,
) -> ConformalCalibrationResult:
    """Fit temperature scaling + Split-Conformal selective thresholds strictly on `cal_df` (§7).

    When `bench` is provided and `enforce_no_test_leakage=True` (default for Dev calibration),
    unconditionally calls `bench.assert_no_test_drug_leakage(...)` before touching any logits.
    """
    if bench is not None and enforce_no_test_leakage:
        cal_drugs: set[str] = set()
        for col in ("drug_a_id", "drug_b_id"):
            if col in cal_df.columns:
                cal_drugs.update(str(x) for x in cal_df[col].dropna() if str(x).strip())
        bench.assert_no_test_drug_leakage(cal_drugs)

    z = _as_logits_2d(cal_logits)
    if len(z) != len(cal_df):
        raise ValueError(f"Logits length {len(z)} does not match cal_df length {len(cal_df)}")

    w = (
        np.ones(len(cal_df), dtype=np.float64)
        if weight_col is None
        else cal_df[weight_col].to_numpy(dtype=np.float64)
    )
    targets = benchmark_labels_to_3class_targets(cal_df["label"])

    if fit_temp:
        temp, nll_before, nll_after = fit_temperature_scaling(z, targets, weights=w)
    else:
        temp = 1.0
        nll_before = weighted_nll(z, targets, temperature=1.0, weights=w)
        nll_after = nll_before

    probs = apply_temperature_scaling(z, temp)
    labels = cal_df["label"].to_numpy()
    grid = _tau_grid() if tau_grid is None else np.asarray(tau_grid, dtype=np.float64)

    acc_pts = tuple(
        select_acceptance_threshold(probs, labels, w, a, delta=delta, tau_grid=grid)
        for a in accept_alphas
    )
    flg_pts = tuple(
        select_flagging_threshold(probs, labels, w, a, delta=delta, tau_grid=grid)
        for a in flag_alphas
    )

    tau_sup_star, tau_con_star, cal_metrics = select_dev_primary_operating_point(
        cal_df,
        probs,
        weight_col=weight_col,
        min_precision=min_precision,
        max_ffr=max_ffr,
        tau_grid=grid,
    )

    return ConformalCalibrationResult(
        temperature=temp,
        nll_before=nll_before,
        nll_after=nll_after,
        delta=float(delta),
        primary_tau_sup=tau_sup_star,
        primary_tau_con=tau_con_star,
        primary_cal_precision=cal_metrics["precision"],
        primary_cal_coverage=cal_metrics["coverage"],
        primary_cal_ffr=cal_metrics["false_flag_rate"],
        primary_cal_false_sensitivity=cal_metrics["false_sensitivity"],
        accept_points=acc_pts,
        flag_points=flg_pts,
    )


def evaluate_conformal_curves(
    cal_result: ConformalCalibrationResult,
    eval_df: pd.DataFrame,
    eval_logits: np.ndarray | Sequence[Sequence[float]],
    *,
    model_id: str,
    input_mode: str,
    evidence_regime: str,
    eval_split: str,
    weight_col: str | None = None,
) -> list[dict[str, Any]]:
    """Evaluate all paired `(alpha_accept, alpha_flag)` points on `eval_df` conforming to §9.3."""
    probs = apply_temperature_scaling(eval_logits, cal_result.temperature)
    rows: list[dict[str, Any]] = []

    n_pairs = min(len(cal_result.accept_points), len(cal_result.flag_points))
    for i in range(n_pairs):
        ap = cal_result.accept_points[i]
        fp = cal_result.flag_points[i]
        acc_m, flg_m, _ = predict_selective(probs, ap.tau, fp.tau)
        m = evaluate_predictions(eval_df, acc_m, flg_m, weight_col=weight_col)
        rows.append(
            {
                "model_id": model_id,
                "input_mode": input_mode,
                "evidence_regime": evidence_regime,
                "eval_split": eval_split,
                "target_alpha_accept": ap.target_alpha,
                "target_alpha_flag": fp.target_alpha,
                "tau_sup": ap.tau,
                "tau_con": fp.tau,
                "ucb_bound_met_accept": ap.ucb_bound_met,
                "ucb_bound_met_flag": fp.ucb_bound_met,
                "cal_emp_far": ap.cal_emp_risk,
                "cal_ucb_far": ap.cal_ucb_risk,
                "cal_emp_ffr": fp.cal_emp_risk,
                "cal_ucb_ffr": fp.cal_ucb_risk,
                "coverage": m["coverage"],
                "precision": m["precision"],
                "false_sensitivity": m["false_sensitivity"],
                "false_sensitivity_raw": m["false_sensitivity_raw"],
                "false_flag_rate": m["false_flag_rate"],
                "contradiction_precision": m["contradiction_precision"],
                "n_accepted": m["n_accepted"],
                "n_flagged": m["n_flagged"],
            }
        )
    return rows
