"""Train the used car price models on UK adverts.

    python train/train.py          # download (60 MB), clean, train, test, write model/

Data: UK used car market, 479,975 AutoTrader adverts of 17 October 2026, collected by KTHESAT, Hugging Face, CC BY 4.0.
"""
import json
import sys
import urllib.request
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import make_column_transformer
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import GroupShuffleSplit
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from backend.features import FUELS, NOW, matrix  # noqa: E402

URL = "https://huggingface.co/datasets/KTHESAT/uk-used-car-market-autotrader/resolve/98893b2a34ddc9b6f11e0f19ce7c848d7aa0de3b/uk_used_cars_autotrader_480k.parquet"
FUEL = {"Petrol": "petrol", "Diesel": "diesel", "Petrol Hybrid": "hybrid", "Diesel Hybrid": "hybrid", "Petrol Plug-in Hybrid": "plugin",
        "Diesel Plug-in Hybrid": "plugin", "Electric": "electric"}


def load():
    path = ROOT / "data" / "raw" / "cars_uk.parquet"
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        urllib.request.urlretrieve(URL, path)
    raw = pd.read_parquet(path)
    raw = raw.drop_duplicates(["title", "price_gbp", "mileage_miles", "reg_year"])  # one car advertised twice
    d = pd.DataFrame({"make": raw.make, "model": raw.model, "year": raw.reg_year, "miles": raw.mileage_miles, "power": raw.power_hp,
                      "automatic": (raw.transmission == "Automatic").astype(int), "fuel": raw.fuel.map(FUEL), "price": raw.price_gbp,
                      "seller": raw.seller_name.where(raw.seller_type == "Trade", raw.id)})
    d = d[(raw.condition == "Used") & raw.transmission.isin(["Automatic", "Manual"]) & d.fuel.notna() & d.year.between(2005, 2026)
          & d.price.between(500, 150_000) & d.miles.between(10, 250_000) & d.power.between(40, 800)]
    d["car"] = d.make + " " + d.model
    return d[d.groupby("car").car.transform("size") >= 300].reset_index(drop=True)


def split(d):
    """By seller: dealers advertise many almost identical cars, so one dealer is never on both sides."""
    train, test = next(GroupShuffleSplit(1, test_size=0.2, random_state=42).split(d, groups=d.seller))
    return d.iloc[train], d.iloc[test]


def year_table(train, test):
    """What people do by hand: the middle price of the same model and year."""
    table = train.groupby(["car", "year"]).price.median()
    guess = pd.Series(pd.MultiIndex.from_frame(test[["car", "year"]]).map(table), test.index, dtype=float)
    return guess.fillna(test.car.map(train.groupby("car").price.median())).to_numpy()


def linear_columns(d):
    age = NOW - d.year
    return pd.DataFrame({"car": d.car, "fuel": d.fuel, "age": age, "age2": age ** 2, "miles": d.miles / 1000, "power": np.log(d.power), "automatic": d.automatic})


def fit_linear(train):
    return make_pipeline(make_column_transformer((OneHotEncoder(handle_unknown="ignore"), ["car", "fuel"]), remainder="passthrough"),
                         LinearRegression()).fit(linear_columns(train), np.log(train.price))


def car_levels(linear):
    """The linear regression's own number for each make and model. The forest gets it in place of 250 names."""
    names = linear[0].named_transformers_["onehotencoder"].categories_[0]
    return pd.Series(linear[-1].coef_[:len(names)], names)


def forest_input(levels, d):
    return matrix(d.car.map(levels), d.year, d.miles, d.power, d.automatic, d.fuel.map(FUELS))


def fit_forest(levels, train):
    forest = RandomForestRegressor(60, min_samples_leaf=5, max_leaf_nodes=4000, max_features=0.6, max_samples=0.5, n_jobs=4, random_state=0)
    return forest.fit(forest_input(levels, train), np.log(train.price))


def scores(real, guess):
    error = np.abs(guess / real - 1)
    return {"error": float(np.median(error) * 100), "pounds": float(np.median(np.abs(guess - real))), "within": float((error < 0.1).mean() * 100)}


def main():
    d = load()
    train, test = split(d)
    linear = fit_linear(train)
    levels = car_levels(linear)
    forest = fit_forest(levels, train)
    guess = np.exp(forest.predict(forest_input(levels, test)))
    facts = scores(test.price, guess)
    facts |= {f"linear_{k}": v for k, v in scores(test.price, np.exp(linear.predict(linear_columns(test)))).items()}
    facts |= {f"base_{k}": v for k, v in scores(test.price, year_table(train, test)).items()}
    old = (test.year < 2012).to_numpy()
    facts |= {"old_error": scores(test.price[old], guess[old])["error"], "rows": len(d), "models": d.car.nunique(), "train": len(train), "test": len(test)}
    print(json.dumps(facts, indent=1))
    ratio = (test.price / guess).groupby(pd.cut(test.year, [2004, 2011, 2016, 2020, 2026], labels=False)).quantile([0.1, 0.9]).unstack()

    cars = {}
    for car, g in d.groupby("car"):
        fuels = g.fuel.value_counts(normalize=True)
        cars.setdefault(g.make.iloc[0], []).append({
            "model": g.model.iloc[0], "level": round(float(levels[car]), 4), "power": int(g.power.median()),
            "powers": [int(v) for v in g.power.quantile([0.01, 0.99])], "years": [int(g.year.quantile(0.005)), int(g.year.max())],
            "fuels": [f for f in FUELS if fuels.get(f, 0) > 0.02], "automatic": round(float(g.automatic.mean()), 2)})
    (ROOT / "model").mkdir(exist_ok=True)
    joblib.dump(forest, ROOT / "model" / "forest.joblib", compress=9)
    (ROOT / "model" / "cars.json").write_text(json.dumps(cars, separators=(",", ":")))
    (ROOT / "model" / "report.json").write_text(json.dumps({"facts": facts, "range": ratio.round(3).values.tolist()}, indent=1))


if __name__ == "__main__":
    main()
