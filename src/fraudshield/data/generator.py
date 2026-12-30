"""Synthetic transaction generator.

IMPORTANT: every row is simulated. The generator injects known fraud
patterns (velocity bursts, country mismatch, night-time high-value
transactions on new accounts) so the modelling pipeline can be built and
evaluated end-to-end. Metrics on this data say nothing about performance
on real payment traffic.
"""

import numpy as np
import pandas as pd

MERCHANTS = ["grocery", "fuel", "restaurant", "ecommerce", "travel", "electronics",
             "pharmacy", "entertainment"]
DEVICES = ["mobile", "desktop", "pos", "atm"]


def generate_transactions(
    n: int = 120_000, fraud_rate: float = 0.008, seed: int = 42
) -> pd.DataFrame:
    """Generate ``n`` synthetic transactions with ~``fraud_rate`` fraud."""
    rng = np.random.default_rng(seed)
    is_fraud = rng.random(n) < fraud_rate
    nf = int(is_fraud.sum())
    nl = n - nf

    def legit() -> dict:
        hour = rng.choice(24, nl, p=_hour_probs())
        return {
            "amount": rng.lognormal(3.6, 0.9, nl).round(2),
            "hour": hour,
            "merchant_category": rng.choice(
                MERCHANTS, nl, p=[.24, .12, .18, .20, .06, .08, .07, .05]),
            "device_type": rng.choice(DEVICES, nl, p=[.55, .25, .17, .03]),
            "country_mismatch": (rng.random(nl) < 0.02).astype(int),
            "transactions_last_1h": rng.poisson(0.6, nl),
            "transactions_last_24h": rng.poisson(4, nl) + 1,
            "amount_mean_24h": rng.lognormal(3.6, 0.7, nl).round(2),
            "amount_std_24h": rng.lognormal(3.0, 0.8, nl).round(2),
            "time_since_last_txn_min": rng.exponential(240, nl).round(1),
            "account_age_days": rng.integers(30, 3650, nl),
        }

    def fraud() -> dict:
        # Injected patterns: night bursts, mismatched country, amounts far
        # above the user's norm, short gaps, younger accounts.
        return {
            "amount": rng.lognormal(4.7, 1.1, nf).round(2),
            "hour": rng.choice(24, nf, p=_fraud_hour_probs()),
            "merchant_category": rng.choice(
                MERCHANTS, nf, p=[.10, .08, .10, .28, .14, .16, .06, .08]),
            "device_type": rng.choice(DEVICES, nf, p=[.45, .40, .10, .05]),
            "country_mismatch": (rng.random(nf) < 0.28).astype(int),
            "transactions_last_1h": rng.poisson(2.2, nf),
            "transactions_last_24h": rng.poisson(7, nf) + 1,
            "amount_mean_24h": rng.lognormal(3.6, 0.7, nf).round(2),
            "amount_std_24h": rng.lognormal(3.0, 0.8, nf).round(2),
            "time_since_last_txn_min": rng.exponential(55, nf).round(1),
            "account_age_days": rng.integers(1, 1800, nf),
        }

    frames = []
    for part, label in ((legit(), 0), (fraud(), 1)):
        frame = pd.DataFrame(part)
        frame["is_fraud"] = label
        frames.append(frame)
    df = pd.concat(frames, ignore_index=True)
    df = df.sample(frac=1.0, random_state=seed).reset_index(drop=True)

    start = pd.Timestamp("2026-01-01")
    offsets = pd.to_timedelta(np.sort(rng.random(n)) * 180, unit="D")
    df["timestamp"] = start + offsets
    df = df.sort_values("timestamp").reset_index(drop=True)
    df["hour"] = df["timestamp"].dt.hour.where(
        rng.random(n) < 0.85, df["hour"]).astype(int)
    df["day_of_week"] = df["timestamp"].dt.day_of_week
    df["is_weekend"] = (df["day_of_week"] >= 5).astype(int)
    df["transaction_id"] = [f"txn_{i:07d}" for i in range(n)]
    df["user_id"] = [f"user_{i:05d}" for i in rng.integers(0, 8000, n)]
    columns = [
        "transaction_id", "timestamp", "user_id", "amount", "hour",
        "day_of_week", "is_weekend", "merchant_category", "device_type",
        "country_mismatch", "transactions_last_1h", "transactions_last_24h",
        "amount_mean_24h", "amount_std_24h", "time_since_last_txn_min",
        "account_age_days", "is_fraud",
    ]
    return df[columns]


def _hour_probs() -> np.ndarray:
    weights = np.array([2, 1, 1, 1, 2, 4, 7, 9, 10, 10, 10, 10,
                        11, 10, 10, 10, 10, 11, 11, 10, 8, 6, 4, 3], float)
    return weights / weights.sum()


def _fraud_hour_probs() -> np.ndarray:
    weights = np.array([12, 14, 15, 14, 11, 7, 4, 3, 3, 3, 3, 3,
                        3, 3, 3, 3, 3, 3, 3, 4, 5, 6, 8, 10], float)
    return weights / weights.sum()


if __name__ == "__main__":
    data = generate_transactions()
    print(data.shape, "fraud rate", round(float(data["is_fraud"].mean()), 4))
