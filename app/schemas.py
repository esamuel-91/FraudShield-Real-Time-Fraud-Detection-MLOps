"""Pydantic request/response schemas for the FraudShield API."""

from pydantic import BaseModel, Field


class Transaction(BaseModel):
    """One transaction to score (raw fields; features engineered inside)."""

    amount: float = Field(ge=0, examples=[129.99])
    hour: int = Field(ge=0, le=23, examples=[14])
    day_of_week: int = Field(ge=0, le=6, examples=[2])
    is_weekend: bool = False
    merchant_category: str = Field(examples=["ecommerce"])
    device_type: str = Field(examples=["mobile"])
    country_mismatch: bool = False
    transactions_last_1h: int = Field(ge=0, examples=[1])
    transactions_last_24h: int = Field(ge=0, examples=[5])
    amount_mean_24h: float = Field(ge=0, examples=[85.0])
    amount_std_24h: float = Field(ge=0, examples=[40.0])
    time_since_last_txn_min: float = Field(ge=0, examples=[180.0])
    account_age_days: int = Field(ge=0, examples=[720])


class BatchRequest(BaseModel):
    transactions: list[Transaction] = Field(min_length=1, max_length=1000)


class TopFeature(BaseModel):
    feature: str
    contribution: float


class Prediction(BaseModel):
    fraud_probability: float
    decision: str
    threshold: float
    top_features: list[TopFeature]
    explanation_method: str


class BatchResponse(BaseModel):
    predictions: list[Prediction]
