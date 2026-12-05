import pytest
from fastapi.testclient import TestClient

from src.serving.app import app


@pytest.fixture(scope="module")
def client():
    with TestClient(app) as c:
        yield c


VALID = {"customerID": "T-1", "tenure": 5, "MonthlyCharges": 80.5, "Contract": "Month-to-month",
         "InternetService": "Fiber optic", "PaymentMethod": "Electronic check"}
