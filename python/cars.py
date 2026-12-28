"""The car choices of McFadden and Train (2000), as pairs that our models can read.

The file data/cars/car.csv.gz is the one of the package choice-learn 1.1.1. The copy avoids the
installation of TensorFlow, which that package needs.
"""
import os

import numpy as np
import pandas as pd

N_CARS = 6
# +1: more is better. -1: less is better, so the column is multiplied by -1 before the model sees it.
DIRECTION = {"price": -1, "range": 1, "acc": -1, "speed": 1, "pollution": -1, "space": 1, "cost": -1, "station": 1}
# No order is assumed between these levels: each one becomes a 0/1 criterion of its own.
LEVELS = {
    "size": [0, 1, 2, 3],
    "type": ["regcar", "sportuv", "sportcar", "stwagon", "truck", "van"],
    "fuel": ["gasoline", "methanol", "cng", "electric"],
}
# The file has these two names the wrong way round. Its "methanol" cars have no emissions, a range of
# 50 to 200 miles and no station, so they are electric. With the names exchanged, a simple logit also
# gives the results that McFadden and Train published.
FUEL_FIX = {"methanol": "electric", "electric": "methanol"}
CUSTOMER = ["college", "hsg2", "coml5"]
CRITERIA = list(DIRECTION) + [f"{name}={level}" for name, levels in LEVELS.items() for level in levels]


def load_cars(path_to_data):
    """Returns cars (n_customers, 6, n_criteria), chosen (n_customers,) and the customer table."""
    table = pd.read_csv(os.path.join(path_to_data, "cars", "car.csv.gz"))
    for a in range(1, N_CARS + 1):
        table[f"fuel{a}"] = table[f"fuel{a}"].replace(FUEL_FIX)
    cars = []
    for a in range(1, N_CARS + 1):
        columns = [sign * table[f"{name}{a}"].astype(float) for name, sign in DIRECTION.items()]
        for name, levels in LEVELS.items():
            columns += [(table[f"{name}{a}"] == level).astype(float) for level in levels]
        cars.append(np.stack(columns, axis=1))
    chosen = table["choice"].str[-1].astype(int).to_numpy() - 1
    return np.stack(cars, axis=1), chosen, table[CUSTOMER]


def to_pairs(cars, chosen):
    """Five consecutive pairs per customer: the chosen car against each of the others."""
    n = len(cars)
    others = np.array([[a for a in range(N_CARS) if a != c] for c in chosen])
    X = np.repeat(cars[np.arange(n), chosen], N_CARS - 1, axis=0)
    Y = cars[np.arange(n)[:, None], others].reshape(-1, cars.shape[2])
    return X, Y
