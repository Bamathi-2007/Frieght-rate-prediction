"""Leakage-safe pooled temporal evaluation with fold-local preprocessing."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import lightgbm as lgb
import numpy as np
import pandas as pd

from .config import OUT, RANDOM_STATE, TARGET
from .data import clean_features
from .features import STATIC_FEATURES, build_features
from .model import LGBM_PARAMS, LEVEL_SHRINK, N_SEEDS


# Three disjoint two-month forecast windows. April is warm-up/training only.
OUTER_FOLDS = [
    ("2025-04-30", "2025-05-01", "2025-06-30"),
    ("2025-06-30", "2025-07-01", "2025-08-31"),
    ("2025-08-31", "2025-09-01", "2025-10-31"),
]

# These historical windows generate prequential residuals for later outer cutoffs.
# For any outer fold, only windows ending before its validation start are used.
INNER_FOLDS = [
    ("2025-02-28", "2025-03-01", "2025-04-30"),
    ("2025-04-30", "2025-05-01", "2025-06-30"),
    ("2025-06-30", "2025-07-01", "2025-08-31"),
]

OUTLIER_THRESHOLD = 0.5  # inherited V1 value; original selection provenance is uncertain
LEVEL_WINDOW_DAYS = 14
LEVEL_MIN_ROWS = 20
LEVEL_MIN_DAYS = 7
MARKET_FEATURES = {"market_index", "quote_signal", "mi_day", "qs_day", "mi_c28"}

Predictor = Callable[[pd.DataFrame, pd.Series, pd.Series, pd.DataFrame], np.ndarray]


@dataclass(frozen=True)
class OutlierRule:
    """Training-fitted label reference used for cleaning and diagnostic reporting."""

    bin_edges: np.ndarray
    cell_medians: dict[tuple[int, str], float]
    global_median: float
    threshold: float = OUTLIER_THRESHOLD


def fit_outlier_rule(df: pd.DataFrame, y: pd.Series, threshold: float = OUTLIER_THRESHOLD) -> OutlierRule:
    """Fit distance bins and equipment medians from this history only."""
    target = pd.Series(y, index=y.index).reindex(df.index).astype(float)
    if (target <= 0).any() or (df["distance"] <= 0).any():
        raise ValueError("Outlier rule requires positive posted_rate and distance")
    lrpm = np.log(target / df["distance"].astype(float))
    _, edges = pd.qcut(df["distance"], q=20, duplicates="drop", retbins=True)
    codes = pd.cut(df["distance"], bins=edges, labels=False, include_lowest=True)
    reference = pd.DataFrame({"code": codes, "equipment": df["equipment"].astype(str), "lrpm": lrpm}, index=df.index)
    medians = reference.groupby(["code", "equipment"], observed=True)["lrpm"].median()
    cells = {(int(code), str(equipment)): float(value) for (code, equipment), value in medians.items() if pd.notna(code)}
    return OutlierRule(
        bin_edges=np.asarray(edges, dtype=float),
        cell_medians=cells,
        global_median=float(lrpm.median()),
        threshold=float(threshold),
    )


def apply_outlier_rule(df: pd.DataFrame, y: pd.Series, rule: OutlierRule) -> pd.Series:
    """Apply a frozen training rule; labels here may be used only for reporting or past OOF residual filtering."""
    target = pd.Series(y, index=y.index).reindex(df.index).astype(float)
    if (target <= 0).any() or (df["distance"] <= 0).any():
        raise ValueError("Outlier rule requires positive posted_rate and distance")
    lrpm = np.log(target / df["distance"].astype(float))
    codes = pd.cut(df["distance"], bins=rule.bin_edges, labels=False, include_lowest=True)
    baseline = [
        rule.cell_medians.get((int(code), str(equipment)), rule.global_median) if pd.notna(code) else rule.global_median
        for code, equipment in zip(codes, df["equipment"])
    ]
    deviation = lrpm - np.asarray(baseline, dtype=float)
    return pd.Series(np.abs(deviation) > rule.threshold, index=df.index, name="label_flagged")


def fit_predict_log_rate(
    train_df: pd.DataFrame,
    y_train: pd.Series,
    train_flagged: pd.Series,
    predict_df: pd.DataFrame,
) -> np.ndarray:
    """Fit the unchanged V1 LightGBM settings and return raw log(rate/mile) predictions."""
    keep = ~train_flagged.reindex(train_df.index).to_numpy(dtype=bool)
    if not keep.any():
        raise ValueError("No training rows remain after the training-only label rule")
    y_aligned = pd.Series(y_train, index=y_train.index).reindex(train_df.index).astype(float)
    target = np.log(y_aligned / train_df["distance"].astype(float)).to_numpy()
    # Keep targets out of the feature-frame boundary, including for held-out rows.
    X_train = build_features(train_df.drop(columns=[TARGET], errors="ignore"))[STATIC_FEATURES]
    X_predict = build_features(predict_df.drop(columns=[TARGET], errors="ignore"))[STATIC_FEATURES]
    predictions = []
    for seed in range(N_SEEDS):
        model = lgb.LGBMRegressor(**LGBM_PARAMS, random_state=RANDOM_STATE + seed)
        model.fit(X_train.iloc[keep], target[keep])
        predictions.append(model.predict(X_predict))
    return np.mean(predictions, axis=0)


def historical_oof_residuals(
    outer_train: pd.DataFrame,
    y_outer_train: pd.Series,
    cutoff: str | pd.Timestamp,
    predictor: Predictor = fit_predict_log_rate,
) -> pd.DataFrame:
    """Create strictly prequential log-rate residuals from inner chronological blocks."""
    cutoff = pd.Timestamp(cutoff)
    records: list[pd.DataFrame] = []
    for train_end, pred_start, pred_end in INNER_FOLDS:
        if pd.Timestamp(pred_end) >= cutoff:
            continue
        history_mask = outer_train["date"] <= train_end
        prediction_mask = outer_train["date"].between(pred_start, pred_end)
        hist = outer_train.loc[history_mask]
        pred_frame = outer_train.loc[prediction_mask]
        if hist.empty or pred_frame.empty or hist["date"].max() >= pred_frame["date"].min():
            continue
        y_hist = y_outer_train.reindex(hist.index)
        rule = fit_outlier_rule(hist, y_hist)
        history_flagged = apply_outlier_rule(hist, y_hist, rule)
        raw = predictor(hist, y_hist, history_flagged, pred_frame.drop(columns=[TARGET], errors="ignore"))
        y_pred = y_outer_train.reindex(pred_frame.index).astype(float)
        residual = np.log(y_pred / pred_frame["distance"].astype(float)).to_numpy() - raw
        pred_flagged = apply_outlier_rule(pred_frame, y_pred, rule).to_numpy(dtype=bool)
        train_max = hist["date"].max()
        records.append(pd.DataFrame({
            "load_id": pred_frame["load_id"].to_numpy(),
            "date": pred_frame["date"].to_numpy(),
            "residual": residual,
            "label_flagged": pred_flagged,
            "trained_through": train_max,
            "prediction_period_start": pd.Timestamp(pred_start),
            "prediction_period_end": pd.Timestamp(pred_end),
        }, index=pred_frame.index))
    if not records:
        return pd.DataFrame(columns=["load_id", "date", "residual", "label_flagged", "trained_through", "prediction_period_start", "prediction_period_end"])
    result = pd.concat(records).sort_values("date")
    if result["load_id"].duplicated().any():
        raise AssertionError("An inner OOF row received multiple historical predictions")
    if not (result["trained_through"] < result["date"]).all():
        raise AssertionError("Historical OOF residual used a model trained on the prediction date or later")
    if not (result["date"] < cutoff).all():
        raise AssertionError("Historical OOF residual reaches the outer validation period")
    return result.reset_index(drop=True)


def recent_level_offset(
    residuals: pd.DataFrame,
    cutoff: str | pd.Timestamp,
    window_days: int = LEVEL_WINDOW_DAYS,
    shrink: float = LEVEL_SHRINK,
    min_rows: int = LEVEL_MIN_ROWS,
    min_days: int = LEVEL_MIN_DAYS,
) -> tuple[float, int, int]:
    """Return a shrunken mean of clean historical OOF residuals in [cutoff-14d, cutoff)."""
    cutoff = pd.Timestamp(cutoff)
    if residuals.empty:
        return 0.0, 0, 0
    start = cutoff - pd.Timedelta(days=window_days)
    selected = residuals.loc[
        (residuals["date"] >= start)
        & (residuals["date"] < cutoff)
        & ~residuals["label_flagged"].astype(bool)
    ]
    n_rows, n_days = len(selected), selected["date"].nunique()
    if n_rows < min_rows or n_days < min_days:
        return 0.0, n_rows, n_days
    return float(shrink * selected["residual"].mean()), n_rows, n_days


def calculate_metrics(y_true, y_pred) -> dict[str, float]:
    """Pooled regression metrics; MAPE/APE assume strictly positive freight rates."""
    y = np.asarray(y_true, dtype=float)
    pred = np.asarray(y_pred, dtype=float)
    if y.shape != pred.shape or y.size == 0:
        raise ValueError("y_true and y_pred must have the same non-empty shape")
    if not np.isfinite(y).all() or not np.isfinite(pred).all():
        raise ValueError("Metrics require finite targets and predictions")
    if (y <= 0).any():
        raise ValueError("MAPE and APE require positive posted_rate values")
    error = pred - y
    ape = np.abs(error) / y
    denominator = np.sum((y - y.mean()) ** 2)
    r2 = float(1.0 - np.sum(error**2) / denominator) if denominator > 0 else float("nan")
    return {
        "MAE": float(np.mean(np.abs(error))),
        "RMSE": float(np.sqrt(np.mean(error**2))),
        "MAPE": float(100.0 * np.mean(ape)),
        "Median APE": float(100.0 * np.median(ape)),
        "Mean Bias": float(np.mean(error)),
        "R2": r2,
    }


def _scope_metrics(frame: pd.DataFrame, prediction_column: str, mask: np.ndarray, scope: str, fold: str) -> dict:
    subset = frame.loc[mask]
    return {
        "fold": fold,
        "scope": scope,
        "n_rows": len(subset),
        **calculate_metrics(subset["y_true"], subset[prediction_column]),
    }


def evaluate_outer_fold(
    train_df: pd.DataFrame,
    y_train: pd.Series,
    valid_df: pd.DataFrame,
    y_valid: pd.Series,
    fold_name: str,
    cutoff: str,
    predictor: Predictor = fit_predict_log_rate,
) -> tuple[pd.DataFrame, list[dict]]:
    """Fit on outer history, predict once, and use held-out labels only for scoring flags/metrics."""
    rule = fit_outlier_rule(train_df, y_train)
    train_flagged = apply_outlier_rule(train_df, y_train, rule)
    residuals = historical_oof_residuals(train_df, y_train, cutoff, predictor=predictor)
    offset, offset_rows, offset_days = recent_level_offset(residuals, cutoff)

    raw = predictor(train_df, y_train, train_flagged, valid_df.drop(columns=[TARGET], errors="ignore"))
    base_rate = valid_df["distance"].to_numpy(dtype=float) * np.exp(raw)
    corrected_rate = valid_df["distance"].to_numpy(dtype=float) * np.exp(raw + offset)
    # This label-dependent mask is reporting-only: it is created after predictions/offset are fixed.
    valid_flagged = apply_outlier_rule(valid_df, y_valid, rule).to_numpy(dtype=bool)
    frame = pd.DataFrame({
        "load_id": valid_df["load_id"].to_numpy(),
        "date": valid_df["date"].to_numpy(),
        "fold": fold_name,
        "train_end": pd.Timestamp(cutoff) - pd.Timedelta(days=1),
        "y_true": pd.Series(y_valid, index=y_valid.index).reindex(valid_df.index).to_numpy(dtype=float),
        "label_flagged": valid_flagged,
        "prediction_static": np.clip(base_rate, 1.0, None),
        "prediction_corrected": np.clip(corrected_rate, 1.0, None),
        "level_offset_log": offset,
        "offset_oof_rows": offset_rows,
        "offset_oof_days": offset_days,
    }, index=valid_df.index)
    rows = []
    clean = ~valid_flagged
    for model, col in (("Static LightGBM", "prediction_static"), ("Static LightGBM + historical OOF offset", "prediction_corrected")):
        rows.append({"model": model, **_scope_metrics(frame, col, np.ones(len(frame), dtype=bool), "all rows", fold_name)})
        if clean.any():
            rows.append({"model": model, **_scope_metrics(frame, col, clean, "diagnostic clean subset", fold_name)})
    return frame.reset_index(drop=True), rows


def run_outer_evaluation(train: pd.DataFrame, predictor: Predictor = fit_predict_log_rate) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Run the approved outer folds and return row predictions, block metrics, pooled metrics."""
    train = clean_features(train.copy()).sort_values(["date", "load_id"]).reset_index(drop=True)
    if train["load_id"].duplicated().any():
        raise ValueError("Training load_id values must be unique")
    y = train[TARGET].astype(float)
    prediction_frames, block_rows = [], []
    for i, (train_end, valid_start, valid_end) in enumerate(OUTER_FOLDS, start=1):
        train_mask = train["date"] <= train_end
        valid_mask = train["date"].between(valid_start, valid_end)
        tr, va = train.loc[train_mask], train.loc[valid_mask]
        if tr.empty or va.empty or tr["date"].max() >= va["date"].min():
            raise AssertionError(f"Fold {i} is not strictly chronological or has no rows")
        fold_name = f"outer_{i}_{valid_start}_to_{valid_end}"
        preds, metrics_rows = evaluate_outer_fold(
            tr, y.reindex(tr.index), va, y.reindex(va.index), fold_name, valid_start, predictor=predictor
        )
        prediction_frames.append(preds)
        block_rows.extend({"model": row["model"], **row} for row in metrics_rows)
    predictions = pd.concat(prediction_frames, ignore_index=True)
    if predictions["load_id"].duplicated().any():
        raise AssertionError("An outer validation ID received more than one prediction")
    expected = train.loc[train["date"].between(OUTER_FOLDS[0][1], OUTER_FOLDS[-1][2]), "load_id"]
    if set(predictions["load_id"]) != set(expected):
        raise AssertionError("Outer predictions do not cover the intended evaluation IDs exactly once")

    pooled_rows = []
    all_rows = np.ones(len(predictions), dtype=bool)
    clean = ~predictions["label_flagged"].to_numpy(dtype=bool)
    for model, col in (("Static LightGBM", "prediction_static"), ("Static LightGBM + historical OOF offset", "prediction_corrected")):
        for scope, mask in (("all rows", all_rows), ("diagnostic clean subset", clean)):
            if not mask.any():
                continue
            pooled_rows.append({
                "model": model,
                "scope": scope,
                "n_rows": int(mask.sum()),
                "n_clean": int(clean.sum()),
                "n_flagged": int((~clean).sum()),
                **calculate_metrics(predictions.loc[mask, "y_true"], predictions.loc[mask, col]),
            })
    return predictions, pd.DataFrame(block_rows), pd.DataFrame(pooled_rows)


def main() -> None:
    # Read labeled development data only; the Nov-Dec validation file is intentionally untouched.
    root = Path(__file__).resolve().parents[1]
    train = pd.read_csv(root / "data" / "train_test.csv", parse_dates=["date"])
    predictions, by_block, pooled = run_outer_evaluation(train)
    evaluation_dir = OUT / "evaluation"
    evaluation_dir.mkdir(parents=True, exist_ok=True)
    predictions.to_csv(evaluation_dir / "oof_predictions.csv", index=False)
    by_block.to_csv(evaluation_dir / "metrics_by_block.csv", index=False)
    pooled.to_csv(evaluation_dir / "metrics_pooled.csv", index=False)
    print("Pooled metrics over unique outer OOF predictions:")
    print(pooled.to_string(index=False))
    print(f"\nUnique outer IDs scored once: {predictions['load_id'].nunique():,}")
    print(f"Predictions and metrics written under {evaluation_dir}")


if __name__ == "__main__":
    main()
