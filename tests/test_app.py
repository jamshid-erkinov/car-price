import sys
from pathlib import Path

from fastapi.testclient import TestClient

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from backend.app import app  # noqa: E402

client = TestClient(app)
GOLF = {"make": "Volkswagen", "model": "Golf", "year": 2020, "miles": 40_000, "power": 148, "automatic": False, "fuel": "petrol"}


def price(**changes):
    reply = client.post("/api/predict", json=GOLF | changes)
    assert reply.status_code == 200, reply.text
    return reply.json()["price"]


def test_pages():
    assert client.get("/").status_code == 200
    f = client.get("/api/report").json()["facts"]
    assert f["error"] < f["linear_error"] < f["base_error"]
    assert len(client.get("/api/cars").json()) > 30


def test_direction():
    assert 9_000 < price() < 20_000
    assert price(year=2012) < price(year=2016) < price() < price(year=2025, miles=3_000)
    assert price(miles=120_000) < price() < price(miles=5_000)
    assert price(power=300) > price(power=100)
    assert price(make="BMW", model="X5", power=280, automatic=True, fuel="diesel") > 1.5 * price()


def test_every_car_works():
    for make, models in client.get("/api/cars").json().items():
        for m in models[:3]:
            r = client.post("/api/predict", json=GOLF | {"make": make, "model": m["model"], "power": m["power"], "year": m["years"][1], "fuel": m["fuels"][0]}).json()
            assert 500 < r["low"] < r["price"] < r["high"] < 250_000, (make, m)


def test_bad_input():
    assert client.post("/api/predict", json=GOLF | {"model": "Spaceship"}).status_code == 404
    for wrong in ({"year": 1950}, {"miles": -1}, {"fuel": "coal"}, {"power": 5000}):
        assert client.post("/api/predict", json=GOLF | wrong).status_code == 422
