import numpy as np

FEATURES = ["level", "age", "miles", "power", "automatic", "fuel"]
FUELS = {"petrol": 0, "diesel": 1, "hybrid": 2, "plugin": 3, "electric": 4}
NOW = 2026.8  # the adverts were collected in October 2026


def matrix(level, year, miles, power, automatic, fuel):
    """level: how expensive this make and model is by itself, from the linear regression."""
    return np.column_stack([level, NOW - np.asarray(year, float), np.asarray(miles, float) / 1000, power, automatic, fuel]).astype("float32")
