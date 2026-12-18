import io

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from app.main import app

client = TestClient(app)


def make_csv(n_assets=10, n_days=500, seed=0, with_date=True) -> bytes:
    rng = np.random.default_rng(seed)
    drift = rng.uniform(0.0001, 0.0008, n_assets)
    vol = rng.uniform(0.008, 0.025, n_assets)
    data = rng.normal(drift, vol, size=(n_days, n_assets))
    df = pd.DataFrame(data, columns=[f"T{i}" for i in range(n_assets)])
    if with_date:
        df.insert(0, "date", pd.bdate_range("2023-01-02", periods=n_days).strftime("%Y-%m-%d"))
    return df.to_csv(index=False).encode()


def post(csv: bytes, risk_level="0.30", max_weight="0.3"):
    return client.post(
        "/optimize-portfolio",
        files={"file": ("returns.csv", io.BytesIO(csv), "text/csv")},
        data={"risk_level": risk_level, "max_weight": max_weight},
    )


def test_health():
    assert client.get("/health").json() == {"status": "ok"}


def test_optimal_portfolio_respects_constraints():
    res = post(make_csv())
    assert res.status_code == 200
    body = res.json()
    weights = body["optimal_portfolio"]
    assert sum(weights.values()) == pytest.approx(1.0, abs=1e-4)
    assert all(0 < w <= 0.3 + 1e-3 for w in weights.values())
    assert body["metrics"]["annual_volatility"] <= 0.30 + 1e-3


def test_works_without_date_column():
    assert post(make_csv(with_date=False)).status_code == 200


def test_lower_risk_gives_lower_volatility():
    csv = make_csv()
    low = post(csv, risk_level="0.12").json()["metrics"]
    high = post(csv, risk_level="0.60").json()["metrics"]
    assert low["annual_volatility"] <= high["annual_volatility"] + 1e-6
    assert low["expected_annual_return"] <= high["expected_annual_return"] + 1e-6


def test_infeasible_max_weight():
    res = post(make_csv(n_assets=10), max_weight="0.05")
    assert res.status_code == 422
    assert "infactible" in res.json()["detail"]


def test_infeasible_risk_level_reports_minimum():
    res = post(make_csv(), risk_level="0.01")
    assert res.status_code == 422
    assert "mínima" in res.json()["detail"]


@pytest.mark.parametrize("risk,weight", [("-1", "0.2"), ("0.2", "0"), ("0.2", "1.5")])
def test_invalid_parameters(risk, weight):
    assert post(make_csv(), risk_level=risk, max_weight=weight).status_code == 422


def test_too_few_rows():
    assert post(make_csv(n_days=10)).status_code == 422


def test_missing_file():
    res = client.post("/optimize-portfolio", data={"risk_level": "0.2", "max_weight": "0.3"})
    assert res.status_code == 422
