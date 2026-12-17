import numpy as np
import pandas as pd

from src.data import clean_features
from src.features import STATIC_FEATURES, build_features


def _frame():
    return pd.DataFrame({
        "load_id": ["a", "b"], "date": pd.to_datetime(["2025-01-06", "2025-01-07"]),
        "pickup": [" A ", "B"], "delivery": ["B", "A"], "equipment": ["Dry Van", "Reefer"],
        "distance": [100.0, 250.0], "weight": [-12000.0, 30000.0],
        "pickup_lat": [39.0, 40.0], "pickup_lon": [-84.0, -83.0],
        "delivery_lat": [40.0, 39.0], "delivery_lon": [-83.0, -84.0],
    })


def test_cleaning_is_row_local_and_normalizes_text_and_weight():
    clean = clean_features(_frame())
    assert clean.weight.tolist() == [12000.0, 30000.0]
    assert clean.weight_was_negative.tolist() == [1, 0]
    assert clean.pickup.tolist() == ["A", "B"]


def test_model_features_are_finite_and_exclude_ids_targets_and_market():
    clean = clean_features(_frame())
    features = build_features(clean)[STATIC_FEATURES]
    assert not {"load_id", "posted_rate", "market_index", "quote_signal"}.intersection(features.columns)
    assert features.drop(columns="weight").notna().all().all()
    assert np.isfinite(features.select_dtypes(include=["number"]).to_numpy()).all()
