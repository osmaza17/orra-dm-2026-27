"""A quick check of our two classes on invented data: python test_models.py"""
import sys

sys.path.append("python/")

import numpy as np
from metrics import ClusterIntersection, PairsExplained
from models import HeuristicModel, TwoClustersMIP
from scipy.optimize import check_grad

rng = np.random.default_rng(0)

# the gradient of the heuristic agrees with finite differences, with one pair and with five pairs per decision
D = rng.normal(size=(20, 6))
for size in (1, 5):
    model = HeuristicModel(n_clusters=2, n_pieces=3)
    error = check_grad(lambda w: model._loss(w, D, size, 1e-3)[0], lambda w: model._loss(w, D, size, 1e-3)[1], rng.random(12))
    assert error < 1e-5, error

# two clusters with different criteria: both classes must find them
A, B = rng.random((400, 3)), rng.random((400, 3))
Z = rng.integers(0, 2, 400)
u = np.array([[0.8, 0.1, 0.1], [0.1, 0.1, 0.8]])[Z]
better = ((A - B) * u).sum(axis=1) > 0
X, Y = np.where(better[:, None], A, B), np.where(better[:, None], B, A)
for model in (TwoClustersMIP(n_pieces=2, n_clusters=2), HeuristicModel(n_clusters=2, n_pieces=2)):
    model.fit(X, Y)
    breakpoints, values = model.marginal_functions()
    assert np.allclose(values[:, :, -1].sum(axis=1), 1) and (np.diff(values) >= -1e-9).all()
    explained = PairsExplained().from_model(model, X, Y)
    print(type(model).__name__, "explained", explained, "Rand", round(ClusterIntersection().from_model(model, X, Y, Z), 3))
    assert explained > 0.97
print("all checks passed")
