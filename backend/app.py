"""Used car price: API and page.   uvicorn backend.app:app"""
import json
from functools import lru_cache
from pathlib import Path
from typing import Literal

import numpy as np
from fastapi import FastAPI, HTTPException
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from .features import FUELS, matrix

ROOT = Path(__file__).resolve().parent.parent
# "async def" everywhere: requests run one after another, so a model is never loaded twice at the same time
app = FastAPI(title="Used car price")


class Car(BaseModel):
    make: str = Field(max_length=40)
    model: str = Field(max_length=60)
    year: int = Field(ge=2005, le=2026)
    miles: int = Field(ge=0, le=250_000)
    power: int = Field(ge=40, le=800)
    automatic: bool
    fuel: Literal["petrol", "diesel", "hybrid", "plugin", "electric"]


@lru_cache(maxsize=1)
def report_data():
    return json.loads((ROOT / "model" / "report.json").read_text())


@lru_cache(maxsize=1)
def cars():
    return json.loads((ROOT / "model" / "cars.json").read_text())


@lru_cache(maxsize=1)
def forest():
    import joblib
    model = joblib.load(ROOT / "model" / "forest.joblib")
    model.n_jobs = 1
    return model


@app.get("/api/report")
async def report():
    return report_data()


@app.get("/api/cars")
async def car_list():
    return cars()


@app.post("/api/predict")
async def predict(car: Car):
    known = next((m for m in cars().get(car.make, []) if m["model"] == car.model), None)
    if known is None:
        raise HTTPException(404, "unknown_car")
    row = matrix([known["level"]], [car.year], [car.miles], [car.power], [car.automatic], [FUELS[car.fuel]])
    price = float(np.exp(forest().predict(row)[0]))
    low, high = report_data()["range"][int(np.searchsorted([2011, 2016, 2020], car.year))]  # past errors for cars of this age
    return {"price": price, "low": price * low, "high": price * high}


app.mount("/", StaticFiles(directory=ROOT / "static", html=True))
