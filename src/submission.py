"""Final frozen static LightGBM model and assessment prediction artifacts."""
from __future__ import annotations

from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from .config import OUT, RANDOM_STATE, TARGET
from .data import clean_features
from .features import STATIC_FEATURES, build_features
from .model import LGBM_PARAMS, N_SEEDS
from .evaluation import apply_outlier_rule, fit_outlier_rule
from .charts import render_december_chart


ROOT = Path(__file__).resolve().parents[1]
SUBMISSION_PATH = ROOT / "validation_predictions.csv"
TEMPLATE_PATH = ROOT / "data" / "validation_predictions_template.csv"
VALIDATION_PATH = ROOT / "data" / "validation.csv"
TRAIN_PATH = ROOT / "data" / "train_test.csv"
DECEMBER_INPUT_PATH = ROOT / "data" / "december_chart_inputs.csv"
OUTPUT_DIR = OUT


class FinalStaticModel:
    """Three-seed static LightGBM ensemble fit to eligible history."""

    def fit(self, train: pd.DataFrame) -> "FinalStaticModel":
        frame = clean_features(train.copy())
        y = frame[TARGET].astype(float)
        rule = fit_outlier_rule(frame, y, threshold=0.5)
        flagged = apply_outlier_rule(frame, y, rule)
        if flagged.all():
            raise ValueError("The training-only label rule removed every training row")
        X = build_features(frame)[STATIC_FEATURES]
        target = np.log(y.to_numpy() / frame["distance"].to_numpy())
        import lightgbm as lgb

        self.models_ = []
        for seed in range(N_SEEDS):
            model = lgb.LGBMRegressor(**LGBM_PARAMS, random_state=RANDOM_STATE + seed)
            model.fit(X.loc[~flagged], target[~flagged])
            self.models_.append(model)
        self.rule_ = rule
        self.n_training_rows_ = int(len(frame))
        self.n_eligible_rows_ = int((~flagged).sum())
        self.n_flagged_rows_ = int(flagged.sum())
        self.training_date_min_ = frame["date"].min()
        self.training_date_max_ = frame["date"].max()
        return self

    def predict(self, frame: pd.DataFrame) -> np.ndarray:
        clean = clean_features(frame.copy())
        X = build_features(clean)[STATIC_FEATURES]
        raw = np.mean([model.predict(X) for model in self.models_], axis=0)
        predictions = clean["distance"].to_numpy(dtype=float) * np.exp(raw)
        if not np.isfinite(predictions).all() or (predictions <= 0).any():
            raise ValueError("Model produced non-finite or non-positive predictions")
        return predictions


def validate_submission(frame: pd.DataFrame, template: pd.DataFrame) -> None:
    if list(frame.columns) != ["load_id", "predicted_rate"]:
        raise ValueError("Submission schema must be load_id,predicted_rate")
    if len(frame) != len(template) or len(frame) != 12_000:
        raise ValueError(f"Expected 12,000 predictions, got {len(frame)}")
    if frame["load_id"].isna().any() or frame["load_id"].duplicated().any():
        raise ValueError("Submission has missing or duplicate IDs")
    if not frame["load_id"].astype(str).reset_index(drop=True).equals(template["load_id"].astype(str).reset_index(drop=True)):
        raise ValueError("Submission IDs/order differ from the supplied template")
    values = pd.to_numeric(frame["predicted_rate"], errors="coerce").to_numpy(dtype=float)
    if not np.isfinite(values).all() or (values <= 0).any():
        raise ValueError("Submission predictions must be finite and positive")


def _city_coordinates(train: pd.DataFrame, city: str) -> tuple[float, float]:
    pickup = train.loc[train["pickup"].eq(city), ["pickup_lat", "pickup_lon"]].drop_duplicates()
    delivery = train.loc[train["delivery"].eq(city), ["delivery_lat", "delivery_lon"]].rename(
        columns={"delivery_lat": "pickup_lat", "delivery_lon": "pickup_lon"}
    ).drop_duplicates()
    pairs = pd.concat([pickup, delivery]).drop_duplicates()
    if len(pairs) != 1:
        raise ValueError(f"Training history does not define one coordinate pair for {city}")
    return float(pairs.iloc[0, 0]), float(pairs.iloc[0, 1])


def make_december_predictions(model: FinalStaticModel, train: pd.DataFrame) -> pd.DataFrame:
    source = pd.read_csv(DECEMBER_INPUT_PATH, parse_dates=["date"])
    if len(source) != 31 or source["predicted_rate"].notna().any():
        raise ValueError("December chart input must contain 31 blank prediction rows")
    pickup = _city_coordinates(train, "Lexington")
    delivery = _city_coordinates(train, "Fort Wayne")
    frame = pd.DataFrame({
        "load_id": [f"DEC-{i:02d}" for i in range(1, len(source) + 1)],
        "pickup": source["pickup"], "delivery": source["delivery"],
        "pickup_lat": pickup[0], "pickup_lon": pickup[1],
        "delivery_lat": delivery[0], "delivery_lon": delivery[1],
        "distance": source["distance"], "equipment": source["equipment"],
        "weight": source["weight"], "date": source["date"],
    })
    result = source.copy()
    result["predicted_rate"] = model.predict(frame)
    result.to_csv(OUTPUT_DIR / "december_predictions.csv", index=False)
    return result


def run() -> tuple[pd.DataFrame, FinalStaticModel, pd.DataFrame]:
    train = pd.read_csv(TRAIN_PATH, parse_dates=["date"])
    validation = pd.read_csv(VALIDATION_PATH, parse_dates=["date"])
    template = pd.read_csv(TEMPLATE_PATH)
    if TARGET in validation:
        raise ValueError("Validation data unexpectedly contains the target")
    if not validation["load_id"].astype(str).reset_index(drop=True).equals(template["load_id"].astype(str).reset_index(drop=True)):
        raise ValueError("Validation IDs/order differ from the supplied template")
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    model = FinalStaticModel().fit(train)
    submission = pd.DataFrame({"load_id": template["load_id"], "predicted_rate": model.predict(validation)})
    validate_submission(submission, template)
    submission.to_csv(SUBMISSION_PATH, index=False)
    joblib.dump(model, OUTPUT_DIR / "final_model.joblib")
    december = make_december_predictions(model, train)
    render_december_chart(december, OUTPUT_DIR / "candidate_december.png")
    print(f"Training rows: {model.n_training_rows_}; eligible: {model.n_eligible_rows_}; flagged: {model.n_flagged_rows_}")
    print(f"Training dates: {model.training_date_min_.date()} to {model.training_date_max_.date()}")
    print(f"Wrote {len(submission)} validation predictions to {SUBMISSION_PATH}")
    print(f"Wrote {len(december)} December predictions to {OUTPUT_DIR / 'december_predictions.csv'}")
    return submission, model, december


if __name__ == "__main__":
    run()
