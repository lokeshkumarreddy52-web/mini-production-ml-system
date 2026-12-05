"""Pydantic request/response schemas. Malformed payloads -> HTTP 422."""
from typing import List, Literal, Optional

from pydantic import BaseModel, ConfigDict, Field


class CustomerFeatures(BaseModel):
    """Required: id + the 3 strongest drivers. All else optional (imputed)."""
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)

    customerID: str = Field(min_length=1, max_length=64)
    tenure: int = Field(ge=0, le=120, description="Months with the company")
    MonthlyCharges: float = Field(ge=0, le=1000)
    Contract: str = Field(min_length=1, max_length=40)

    TotalCharges: Optional[float] = Field(default=None, ge=0, le=50000)
    SeniorCitizen: Optional[Literal[0, 1]] = None
    gender: Optional[str] = None
    Partner: Optional[str] = None
    Dependents: Optional[str] = None
    PhoneService: Optional[str] = None
    MultipleLines: Optional[str] = None
    InternetService: Optional[str] = None
    OnlineSecurity: Optional[str] = None
    OnlineBackup: Optional[str] = None
    DeviceProtection: Optional[str] = None
    TechSupport: Optional[str] = None
    StreamingTV: Optional[str] = None
    StreamingMovies: Optional[str] = None
    PaperlessBilling: Optional[str] = None
    PaymentMethod: Optional[str] = None


class PredictionResponse(BaseModel):
    customerID: str
    churn_probability: float
    churn_prediction: int
    threshold: float
    mode: Literal["model", "fallback_heuristic"]
    model_version: str
    warnings: List[str] = []


class BatchRequest(BaseModel):
    records: List[CustomerFeatures] = Field(min_length=1, max_length=1000)


class BatchResponse(BaseModel):
    model_version: str
    predictions: List[PredictionResponse]
