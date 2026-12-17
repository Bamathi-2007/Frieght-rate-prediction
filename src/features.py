"""Static shipment, geography, and weekday features used by the final model."""
from __future__ import annotations

import numpy as np
import pandas as pd

EQUIPMENT = ["Dry Van", "Flatbed", "Reefer"]

# Final model's inputs. Chosen by time-based CV (see report): geography + shipment size + weekday.
STATIC_FEATURES = [
    "distance", "log_distance", "haversine", "distance_ratio",
    "equipment", "weight", "weight_at_cap",
    "pickup_lat", "pickup_lon", "delivery_lat", "delivery_lon", "d_lat", "d_lon",
    "dow",
]


def haversine_miles(lat1, lon1, lat2, lon2):
    lat1, lon1, lat2, lon2 = map(np.radians, (lat1, lon1, lat2, lon2))
    a = np.sin((lat2 - lat1) / 2) ** 2 + np.cos(lat1) * np.cos(lat2) * np.sin((lon2 - lon1) / 2) ** 2
    return 3958.8 * 2 * np.arcsin(np.sqrt(a))


def build_features(df: pd.DataFrame) -> pd.DataFrame:
    """Static + calendar features. `df` must be cleaned and contain lat/lon columns."""
    X = pd.DataFrame(index=df.index)
    X["distance"] = df["distance"]
    X["log_distance"] = np.log(df["distance"])
    hav = haversine_miles(df.pickup_lat, df.pickup_lon, df.delivery_lat, df.delivery_lon)
    X["haversine"] = hav
    X["distance_ratio"] = df["distance"] / hav.clip(lower=1.0)  # flags distance/coordinate mismatches
    X["equipment"] = pd.Categorical(df["equipment"], categories=EQUIPMENT)
    X["weight"] = df["weight"]
    X["weight_at_cap"] = (df["weight"] >= 47_500).astype(int)
    # Continuous geography generalises to the 8 cities that only appear in validation.
    for c in ("pickup_lat", "pickup_lon", "delivery_lat", "delivery_lon"):
        X[c] = df[c]
    X["d_lat"] = df.delivery_lat - df.pickup_lat
    X["d_lon"] = df.delivery_lon - df.pickup_lon
    # Only weekday: month / day-of-year cannot be learned for Nov-Dec (absent from training),
    # and holiday / day-of-month features lowered CV accuracy.
    X["dow"] = df["date"].dt.dayofweek
    return X

