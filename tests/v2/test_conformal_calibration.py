"""Offline unit tests for Split-Conformal Selective Abstention (`src/v2/conformal_calibration.py`)."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from scipy.stats import beta as beta_dist

from src.v2.benchmark import UnifiedBenchmark
from src.v2.conformal_calibration import (
    calibrate_conformal_selective,
    clopper_pearson_ucb,
    fit_temperature_scaling,
    predict_selective,
    select_acceptance_threshold,
    select_flagging_threshold,
)


def _synthetic_cal_df(n: int = 120, drug_prefix: str = "DB01") -> pd.DataFrame:
    rows = []
    for i in range(n):
        if i < 70:
            lbl = "TRUE"
        elif i < 95:
            lbl = "FALSE"
        else:
            lbl = "UNCERTAIN"
        rows.append(
            {
                "claim_id": f"c_{i}",
                "drug_a_id": f"{drug_prefix}{i:03d}",
                "drug_b_id": f"{drug_prefix}{i + 500:03d}",
                "label": lbl,
                "claim_type": "single_drug",
                "native_weight": 1.0,
            }
        )
    return pd.DataFrame(rows)


def _synthetic_logits_for(df: pd.DataFrame, seed: int = 42) -> np.ndarray:
    rng = np.random.default_rng(seed)
    logits = np.zeros((len(df), 3), dtype=np.float64)
    for i, lbl in enumerate(df["label"]):
        if lbl == "TRUE":
            # Overconfident raw logits (scale ~ 4.0) with occasional noisy items
            logits[i] = np.array([3.5 + rng.normal(0, 1.2), 0.2, -2.5 + rng.normal(0, 1.0)])
        elif lbl == "FALSE":
            logits[i] = np.array([-1.8 + rng.normal(0, 1.2), 0.1, 3.2 + rng.normal(0, 1.2)])
        else:
            logits[i] = np.array([-0.5 + rng.normal(0, 0.8), 2.0 + rng.normal(0, 0.8), -0.5 + rng.normal(0, 0.8)])
    return logits


def test_temperature_scaling_reduces_or_matches_nll() -> None:
    rng = np.random.default_rng(7)
    # Deliberately overconfident logits (multiplied by 5.0 with 15% label noise) so T > 1 strictly lowers NLL
    y = rng.integers(0, 3, size=200)
    z = np.full((200, 3), -4.0)
    for i in range(200):
        pred = y[i] if i % 7 != 0 else (y[i] + 1) % 3
        z[i, pred] = 6.0

    temp, nll_before, nll_after = fit_temperature_scaling(z, y)
    assert temp > 1.0
    assert nll_after <= nll_before
    assert nll_after < nll_before - 0.05


def test_conformal_thresholds_monotonic_with_alpha() -> None:
    df = _synthetic_cal_df(160)
    logits = _synthetic_logits_for(df, seed=11)
    cal = calibrate_conformal_selective(
        df,
        logits,
        accept_alphas=(0.01, 0.02, 0.05, 0.10, 0.20),
        flag_alphas=(0.005, 0.01, 0.025, 0.05, 0.15),
    )

    # Tighter risk target alpha MUST produce >= threshold tau (monotonically non-increasing in alpha)
    acc_taus = [pt.tau for pt in cal.accept_points]
    flg_taus = [pt.tau for pt in cal.flag_points]
    assert acc_taus == sorted(acc_taus, reverse=True), f"Non-monotonic accept taus: {acc_taus}"
    assert flg_taus == sorted(flg_taus, reverse=True), f"Non-monotonic flag taus: {flg_taus}"


def test_clopper_pearson_upper_bound_exactness_and_flag() -> None:
    # 1. Exact analytical boundary at k = 0: 1 - delta^(1/n)
    delta = 0.05
    n = 50.0
    expected_zero = 1.0 - (delta ** (1.0 / n))
    assert clopper_pearson_ucb(0.0, n, delta=delta) == pytest.approx(expected_zero, rel=1e-9)

    # 2. Exact Beta quantile for k = 2, n = 40
    expected_k2 = float(beta_dist.ppf(1.0 - delta, 3.0, 38.0))
    assert clopper_pearson_ucb(2.0, 40.0, delta=delta) == pytest.approx(expected_k2, rel=1e-9)

    # 3. Finite-sample floor behavior: with n_true = 20, floor = 1 - 0.05^(1/20) ~= 0.139 > 0.01
    probs = np.tile(np.array([0.9, 0.05, 0.05]), (20, 1))
    labels = np.array(["TRUE"] * 20)
    weights = np.ones(20)
    pt_unmet = select_flagging_threshold(probs, labels, weights, alpha_flg=0.01, delta=0.05)
    assert pt_unmet.ucb_bound_met is False

    pt_met = select_flagging_threshold(probs, labels, weights, alpha_flg=0.20, delta=0.05)
    assert pt_met.ucb_bound_met is True
    assert pt_met.cal_ucb_risk <= 0.20


def test_selective_predict_resolves_sup_vs_con_ties_conservatively() -> None:
    probs = np.array(
        [
            [0.50, 0.00, 0.50],  # exact tie >= tau -> MUST abstain (INSUFFICIENT)
            [0.80, 0.10, 0.10],  # clear SUPPORTED
            [0.10, 0.10, 0.80],  # clear CONTRADICTED
            [0.45, 0.45, 0.10],  # below tau -> INSUFFICIENT
        ],
        dtype=np.float64,
    )
    acc, flg, verdicts = predict_selective(probs, tau_sup=0.50, tau_con=0.50)

    assert not (acc & flg).any()  # mutually exclusive
    assert list(verdicts) == ["INSUFFICIENT", "SUPPORTED", "CONTRADICTED", "INSUFFICIENT"]
    assert acc.tolist() == [False, True, False, False]
    assert flg.tolist() == [False, False, True, False]


def test_calibration_invokes_assert_no_test_drug_leakage() -> None:
    dev_pairs = pd.DataFrame([{"pair_id": "P1", "id_a": "DB00001", "id_b": "DB00002"}])
    test_pairs = pd.DataFrame([{"pair_id": "P2", "id_a": "DB00999", "id_b": "DB00888"}])
    bench = UnifiedBenchmark(
        all_claims=pd.DataFrame(columns=["claim_id", "split", "super_split", "drug_a_id", "drug_b_id", "label", "is_probability_sampled"]),
        dev_pairs=dev_pairs,
        test_pairs=test_pairs,
        test_pool_size=10,
        test_s1_size=5,
        test_s2_size=5,
    )

    # Leaked Test drug DB00999 in cal_df MUST raise ValueError
    leaked_df = pd.DataFrame(
        [
            {"claim_id": "c1", "drug_a_id": "DB00001", "drug_b_id": "DB00002", "label": "TRUE", "claim_type": "single_drug"},
            {"claim_id": "c2", "drug_a_id": "DB00999", "drug_b_id": "DB00002", "label": "FALSE", "claim_type": "single_drug"},
        ]
    )
    logits = np.array([[2.0, 0.0, -1.0], [-1.0, 0.0, 2.0]])
    with pytest.raises(ValueError, match="Test drug leakage"):
        calibrate_conformal_selective(leaked_df, logits, bench=bench, enforce_no_test_leakage=True)

    # Clean Dev-only cal_df MUST succeed
    clean_df = leaked_df.iloc[[0]].copy()
    clean_df = pd.concat(
        [clean_df, pd.DataFrame([{"claim_id": "c3", "drug_a_id": "DB00001", "drug_b_id": "DB00002", "label": "FALSE", "claim_type": "single_drug"}])],
        ignore_index=True,
    )
    res = calibrate_conformal_selective(clean_df, logits, bench=bench, enforce_no_test_leakage=True)
    assert res.temperature > 0
