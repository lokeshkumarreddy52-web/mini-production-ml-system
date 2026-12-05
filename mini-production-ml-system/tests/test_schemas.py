import pytest
from pydantic import ValidationError

from src.serving.schemas import CustomerFeatures
from tests.conftest import VALID


def test_valid_payload_accepts_missing_optionals():
    assert CustomerFeatures(**VALID).TotalCharges is None


@pytest.mark.parametrize("bad", [
    {"tenure": -1}, {"tenure": 10_000}, {"MonthlyCharges": -3},
    {"MonthlyCharges": "abc"}, {"MonthlyCharges": float("nan")}, {"SeniorCitizen": 2},
    {"unexpected": 1},
])
def test_malformed_payloads_rejected(bad):
    with pytest.raises(ValidationError):
        CustomerFeatures(**{**VALID, **bad})


def test_missing_required_rejected():
    with pytest.raises(ValidationError):
        CustomerFeatures(customerID="a", tenure=1)
