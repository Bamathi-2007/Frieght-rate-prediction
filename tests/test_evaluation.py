from __future__ import annotations

import numpy as np
import pandas as pd

from src.config import TARGET
from src.features import STATIC_FEATURES
from src.evaluation import (
    INNER_FOLDS,
    OUTER_FOLDS,
    apply_outlier_rule,
    calculate_metrics,
    evaluate_outer_fold,
    fit_outlier_rule,
    historical_oof_residuals,
    recent_level_offset,
    run_outer_evaluation,
)


def _synthetic_frame(start: str, end: str, rows_per_day: int = 3) -> pd.DataFrame:
    dates = pd.date_range(start, end, freq="D")
    rows = []
    for day_num, date in enumerate(dates):
        for j in range(rows_per_day):
            distance = 100.0 + ((day_num * 37 + j * 211) % 1800)
            rows.append({
                "load_id": f"{date:%Y%m%d}-{j}",
                "date": date,
                "distance": distance,
                "equipment": ("Dry Van", "Flatbed", "Reefer")[(day_num + j) % 3],
                "pickup": "A",
                "delivery": "B",
                "pickup_lat": 39.0,
                "pickup_lon": -84.0,
                "delivery_lat": 40.0,
                "delivery_lon": -83.0,
                "weight": 30000.0,
                TARGET: distance * (2.0 + 0.01 * j),
            })
    return pd.DataFrame(rows)


def _mean_rate_predictor(train_df, y_train, train_flagged, predict_df):
    """Fast deterministic predictor for evaluation plumbing tests; not a model experiment."""
    assert set(predict_df["load_id"]).isdisjoint(set(train_df["load_id"]))
    assert TARGET not in predict_df.columns  # held-out labels never cross the predictor boundary
    level = float(np.log(y_train / train_df["distance"]).mean())
    return np.full(len(predict_df), level)


def test_outer_folds_are_disjoint_chronological_and_cover_expected_rows_once():
    train = _synthetic_frame("2025-01-01", "2025-10-31")
    evaluation_ids = []
    for train_end, valid_start, valid_end in OUTER_FOLDS:
        fold_train = train.loc[train.date <= train_end]
        fold_valid = train.loc[train.date.between(valid_start, valid_end)]
        assert fold_train.date.max() < fold_valid.date.min()
        evaluation_ids.extend(fold_valid.load_id.tolist())
    expected = train.loc[train.date.between(OUTER_FOLDS[0][1], OUTER_FOLDS[-1][2]), "load_id"].tolist()
    assert len(evaluation_ids) == len(set(evaluation_ids))
    assert set(evaluation_ids) == set(expected)
    assert not train.loc[train.date.dt.month.eq(4), "load_id"].isin(evaluation_ids).any()


def test_run_emits_one_prediction_row_per_outer_id_and_model():
    train = _synthetic_frame("2025-01-01", "2025-10-31")
    predictions, blocks, pooled = run_outer_evaluation(train, predictor=_mean_rate_predictor)
    expected = train.loc[train.date.between("2025-05-01", "2025-10-31"), "load_id"]
    assert predictions.load_id.is_unique
    assert set(predictions.load_id) == set(expected)
    assert len(predictions) == len(expected)
    assert predictions[["prediction_static", "prediction_corrected"]].notna().all().all()
    assert set(blocks.scope) == {"all rows", "diagnostic clean subset"}
    assert set(pooled.scope) == {"all rows", "diagnostic clean subset"}


def test_validation_labels_cannot_change_rule_fit_predictions_or_offset():
    data = _synthetic_frame("2025-01-01", "2025-06-30")
    train = data.loc[data.date <= "2025-04-30"].copy()
    valid = data.loc[data.date >= "2025-05-01"].drop(columns=TARGET).copy()
    y_train = data.loc[train.index, TARGET]
    y_valid = data.loc[valid.index, TARGET]
    rule_before = fit_outlier_rule(train, y_train)
    flagged_before = apply_outlier_rule(train, y_train, rule_before)
    first, _ = evaluate_outer_fold(train, y_train, valid, y_valid, "test", "2025-05-01", _mean_rate_predictor)

    changed_y = y_valid * 4.5
    rule_after = fit_outlier_rule(train, y_train)
    flagged_after = apply_outlier_rule(train, y_train, rule_after)
    second, _ = evaluate_outer_fold(train, y_train, valid, changed_y, "test", "2025-05-01", _mean_rate_predictor)

    assert np.array_equal(rule_before.bin_edges, rule_after.bin_edges)
    assert rule_before.cell_medians == rule_after.cell_medians
    pd.testing.assert_series_equal(flagged_before, flagged_after)
    np.testing.assert_allclose(first.prediction_static, second.prediction_static)
    np.testing.assert_allclose(first.prediction_corrected, second.prediction_corrected)
    assert first.level_offset_log.nunique() == second.level_offset_log.nunique() == 1
    assert first.level_offset_log.iloc[0] == second.level_offset_log.iloc[0]
    # The changed held-out labels may change only the diagnostic reporting subset.
    assert not np.array_equal(first.label_flagged, second.label_flagged)


def test_historical_oof_residuals_are_predicted_strictly_before_their_dates():
    history = _synthetic_frame("2025-01-01", "2025-08-31")
    y = history[TARGET]
    residuals = historical_oof_residuals(history, y, "2025-09-01", predictor=_mean_rate_predictor)
    assert not residuals.empty
    assert (residuals.trained_through < residuals.date).all()
    assert (residuals.date < pd.Timestamp("2025-09-01")).all()
    assert residuals.load_id.is_unique
    assert set(residuals.prediction_period_start.astype(str).str[:10]).issubset({"2025-03-01", "2025-05-01", "2025-07-01"})


def test_recent_offset_uses_exact_fourteen_day_left_inclusive_window():
    cutoff = pd.Timestamp("2025-05-01")
    residuals = pd.DataFrame({
        "date": pd.to_datetime(["2025-04-16", "2025-04-17", "2025-04-30", "2025-05-01"]),
        "residual": [999.0, 1.0, 3.0, 200.0],
        "label_flagged": [False, False, False, False],
    })
    offset, n_rows, n_days = recent_level_offset(
        residuals, cutoff, shrink=0.75, min_rows=2, min_days=2
    )
    assert n_rows == 2
    assert n_days == 2
    assert offset == 1.5  # mean(1, 3) * 0.75


def test_recent_offset_falls_back_to_zero_without_sufficient_history():
    residuals = pd.DataFrame({
        "date": pd.to_datetime(["2025-04-30"]),
        "residual": [0.4],
        "label_flagged": [False],
    })
    offset, n_rows, n_days = recent_level_offset(residuals, "2025-05-01")
    assert offset == 0.0
    assert (n_rows, n_days) == (1, 1)


def test_static_primary_features_exclude_market_signals():
    assert {"market_index", "quote_signal", "mi_day", "qs_day", "mi_c28"}.isdisjoint(STATIC_FEATURES)


def test_metrics_match_hand_calculated_example():
    result = calculate_metrics([100.0, 200.0], [110.0, 180.0])
    assert result["MAE"] == 15.0
    assert np.isclose(result["RMSE"], np.sqrt(250.0))
    assert result["MAPE"] == 10.0
    assert result["Median APE"] == 10.0
    assert result["Mean Bias"] == -5.0
    assert np.isclose(result["R2"], 0.9)



