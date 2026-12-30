"""Stage 3: behavioural feature engineering + preprocessing.

Velocity / deviation features are the workhorses of fraud detection:
how unusual is this amount for this user, and how fast are transactions
arriving? ``add_features`` is shared verbatim by training and serving,
which eliminates train/serve skew for these features.
"""

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


def add_features(df: pd.DataFrame) -> pd.DataFrame:
    """Add engineered features to a raw transaction frame (copy)."""
    out = df.copy()
    out["amount_log"] = np.log1p(out["amount"].clip(lower=0))
    out["amount_zscore_user"] = (
        (out["amount"] - out["amount_mean_24h"])
        / (out["amount_std_24h"].abs() + 1.0)
    )
    out["velocity_ratio"] = out["transactions_last_1h"] / (
        out["transactions_last_24h"] + 1.0
    )
    out["is_night"] = ((out["hour"] < 5) | (out["hour"] >= 23)).astype(int)
    return out


class FeatureEngineer(BaseEstimator, TransformerMixin):
    """sklearn transformer: add_features + impute/scale/one-hot."""

    DEFAULT_NUMERIC = [
        "amount", "hour", "day_of_week", "is_weekend", "country_mismatch",
        "transactions_last_1h", "transactions_last_24h", "amount_mean_24h",
        "amount_std_24h", "time_since_last_txn_min", "account_age_days",
        "amount_log", "amount_zscore_user", "velocity_ratio", "is_night",
    ]
    DEFAULT_CATEGORICAL = ["merchant_category", "device_type"]

    def __init__(
        self,
        numeric_features: list[str] | None = None,
        categorical_features: list[str] | None = None,
    ) -> None:
        self.numeric_features = numeric_features or list(self.DEFAULT_NUMERIC)
        self.categorical_features = (
            categorical_features or list(self.DEFAULT_CATEGORICAL))

    def fit(self, X: pd.DataFrame, y=None):  # noqa: N803 - sklearn API
        enriched = add_features(X)
        numeric = Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ])
        categorical = Pipeline([
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(handle_unknown="ignore")),
        ])
        self.preprocessor_ = ColumnTransformer([
            ("num", numeric, self.numeric_features),
            ("cat", categorical, self.categorical_features),
        ])
        self.preprocessor_.fit(enriched)
        self.feature_names_ = list(self.preprocessor_.get_feature_names_out())
        return self

    def transform(self, X: pd.DataFrame):  # noqa: N803 - sklearn API
        return self.preprocessor_.transform(add_features(X))
