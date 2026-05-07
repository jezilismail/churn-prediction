import pytest
from api.app import app

VALID_PAYLOAD = {
    "gender": "Male",
    "SeniorCitizen": 0,
    "Partner": "Yes",
    "Dependents": "No",
    "tenure": 12,
    "PhoneService": "Yes",
    "MultipleLines": "No",
    "InternetService": "DSL",
    "OnlineSecurity": "No",
    "OnlineBackup": "Yes",
    "DeviceProtection": "No",
    "TechSupport": "No",
    "StreamingTV": "No",
    "StreamingMovies": "No",
    "Contract": "Month-to-month",
    "PaperlessBilling": "Yes",
    "PaymentMethod": "Electronic check",
    "MonthlyCharges": 55.0,
    "TotalCharges": 660.0,
}


@pytest.fixture
def client():
    app.config["TESTING"] = True
    with app.test_client() as c:
        yield c


def test_health(client):
    resp = client.get("/health")
    assert resp.status_code == 200
    data = resp.get_json()
    assert data["status"] == "ok"
    assert "model" in data


def test_predict_valid_payload(client):
    resp = client.post("/predict", json=VALID_PAYLOAD)
    assert resp.status_code == 200
    data = resp.get_json()
    assert "churn_probability" in data
    assert "churn_prediction" in data
    assert "label" in data
    assert 0.0 <= data["churn_probability"] <= 1.0
    assert data["churn_prediction"] in (0, 1)
    assert data["label"] in ("Churn", "No Churn")


def test_predict_missing_field(client):
    payload = {k: v for k, v in VALID_PAYLOAD.items() if k != "tenure"}
    resp = client.post("/predict", json=payload)
    assert resp.status_code == 400
    assert "tenure" in resp.get_json()["error"]


def test_predict_no_body(client):
    resp = client.post("/predict", data="not json", content_type="text/plain")
    assert resp.status_code == 400


def test_predict_high_churn_risk(client):
    payload = {**VALID_PAYLOAD, "Contract": "Month-to-month", "tenure": 1,
               "OnlineSecurity": "No", "TechSupport": "No"}
    resp = client.post("/predict", json=payload)
    assert resp.status_code == 200


def test_predict_low_churn_risk(client):
    payload = {**VALID_PAYLOAD, "Contract": "Two year", "tenure": 60,
               "OnlineSecurity": "Yes", "TechSupport": "Yes"}
    resp = client.post("/predict", json=payload)
    assert resp.status_code == 200
    data = resp.get_json()
    assert data["churn_probability"] < 0.5
