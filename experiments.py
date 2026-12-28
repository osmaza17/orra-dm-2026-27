"""Every number and figure of the report. Run it from this folder: python experiments.py

It writes results/results.json and results/*.pdf. A part can run alone: python experiments.py cars
"""
import json
import os
import sys
import time

sys.path.append("python/")

import matplotlib.pyplot as plt
import numpy as np
from cars import CRITERIA, DIRECTION, load_cars, to_pairs
from data import Dataloader
from metrics import ClusterIntersection, PairsExplained
from models import HeuristicModel, TwoClustersMIP
from scipy.special import logsumexp
from sklearn.cluster import KMeans

EXPLAINED, INTERSECTION = PairsExplained(), ClusterIntersection()
BLUE, ORANGE, INK, GRID = "#257de0", "#f47230", "#666666", "#e1e0d9"
plt.rcParams.update({"font.family": "Cambria", "font.size": 10, "axes.edgecolor": GRID, "axes.labelcolor": INK,
                     "xtick.color": INK, "ytick.color": INK, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.grid": True, "grid.color": GRID, "axes.axisbelow": True, "legend.frameon": False})


def load(name):
    loader = Dataloader(f"data/{name}")
    X, Y = loader.load()
    return X, Y, loader.get_ground_truth_labels()


def split(n, seed, share=0.8):
    index = np.random.RandomState(seed).permutation(n)
    return index[: int(share * n)], index[int(share * n):]


def timed(model, *data):
    start = time.time()
    model.fit(*data)
    model.seconds = time.time() - start
    return model


def scores(model, X, Y, Z, train, test):
    return {"train_explained": EXPLAINED.from_model(model, X[train], Y[train]),
            "test_explained": EXPLAINED.from_model(model, X[test], Y[test]),
            "test_rand": INTERSECTION.from_model(model, X[test], Y[test], Z[test]),
            "seconds": model.seconds}


def save(figure, name):
    figure.savefig(f"results/{name}.pdf", bbox_inches="tight")
    plt.close(figure)


def mip():
    X, Y, Z = load("dataset_4")
    everything = np.arange(len(X))
    full = timed(TwoClustersMIP(), X, Y)
    out = {"full": scores(full, X, Y, Z, everything, everything) | {"error": full.total_error},
           "weights": full.criterion_weights().round(3).tolist()}

    out["splits"] = {}
    for seed in range(5):
        train, test = split(len(X), seed)
        out["splits"][seed] = {
            "MIP": scores(timed(TwoClustersMIP(), X[train], Y[train]), X, Y, Z, train, test),
            "heuristic": scores(timed(HeuristicModel(2), X[train], Y[train]), X, Y, Z, train, test),
            "mixture (t = 1)": scores(timed(HeuristicModel(2, sharpness=1), X[train], Y[train]), X, Y, Z, train, test)}

    train, test = split(len(X), 0)
    out["epsilon"] = {}
    for epsilon in (0, 1e-4, 1e-3, 2e-3, 5e-3, 1e-2, 2e-2, 5e-2):
        model = timed(TwoClustersMIP(epsilon=epsilon, time_limit=60), X[train], Y[train])
        out["epsilon"][epsilon] = scores(model, X, Y, Z, train, test) | {"error": model.total_error, "bound": model.bound}

    # 5 % and 10 % of the pairs reversed: does the share of explained pairs notice?
    out["reversed"] = {}
    for share in (0.05, 0.10):
        flip = np.random.RandomState(9).random(len(X)) < share
        Xn, Yn = np.where(flip[:, None], Y, X), np.where(flip[:, None], X, Y)
        model = timed(TwoClustersMIP(time_limit=60), Xn, Yn)
        out["reversed"][share] = {"explained": EXPLAINED.from_model(model, Xn, Yn),
                                  "rand": INTERSECTION.from_model(model, X, Y, Z), "error": model.total_error}

    # the same MIP on dataset_10, with more and more pairs
    X10, Y10, Z10 = load("dataset_10")
    out["scaling"] = {}
    for n in (250, 500, 1000, 2000, 4000):
        model = timed(TwoClustersMIP(n_clusters=3, time_limit=120), X10[:n], Y10[:n])
        test = np.arange(32000, len(X10))
        out["scaling"][n] = scores(model, X10, Y10, Z10, np.arange(n), test) | {"error": model.total_error}

    breakpoints, values = full.marginal_functions()
    figure, axes = plt.subplots(1, 4, figsize=(7, 1.9), sharey=True)
    for i, axis in enumerate(axes):
        for k, color in enumerate((BLUE, ORANGE)):
            axis.plot(breakpoints[i], values[k, i], color=color, lw=2, marker="o", ms=4, label=f"Cluster {k + 1}")
        axis.set_xlabel(f"Criterion {i + 1}")
    axes[0].set_ylabel("Marginal value")
    figure.legend(*axes[0].get_legend_handles_labels(), loc="upper center", ncol=2, bbox_to_anchor=(0.5, 1.13))
    save(figure, "mip_functions")

    gain = full.predict_utility(X) - full.predict_utility(Y)
    figure, axis = plt.subplots(figsize=(3.6, 3.2))
    for z, color in enumerate((BLUE, ORANGE)):
        axis.scatter(*gain[Z == z].T, s=5, color=color, alpha=0.6, lw=0, label=f"Real cluster {z + 1}")
    axis.axhline(0, color=INK, lw=0.8)
    axis.axvline(0, color=INK, lw=0.8)
    axis.set_xlabel("$u_1(x)-u_1(y)$")
    axis.set_ylabel("$u_2(x)-u_2(y)$")
    axis.legend(markerscale=3, loc="lower left")
    save(figure, "mip_pairs")
    return out


class KMeansUTA(HeuristicModel):
    """A simpler idea, kept to compare: k-means on x - y, then one UTA model per cluster."""

    def fit(self, X, Y):
        self._set_scale(X, Y)
        label = KMeans(self.n_clusters, n_init=10, random_state=0).fit_predict(X - Y)
        weights = []
        for k in range(self.n_clusters):
            one = HeuristicModel(1, self.n_pieces, n_starts=1)
            one._set_scale = lambda *_: None  # keep the scale of all the data
            one.low, one.span = self.low, self.span
            weights.append(one.fit(X[label == k], Y[label == k]).weights[0])
        self.weights = np.array(weights)
        return self


def heuristic():
    X, Y, Z = load("dataset_10")
    train, test = split(len(X), 123)
    run = lambda model: scores(timed(model, X[train], Y[train]), X, Y, Z, train, test)
    out = {"seeds": {s: run(HeuristicModel(3, seed=s)) for s in range(5)},
           "sharpness": {t: run(HeuristicModel(3, sharpness=t)) for t in (1, 2, 3, 5, 10, 30)},
           "clusters": {K: run(HeuristicModel(K)) for K in range(1, 7)},
           "pieces": {L: run(HeuristicModel(3, n_pieces=L)) for L in (1, 2, 3, 5, 8, 10)},
           "k-means": run(KMeansUTA(3))}
    model = timed(HeuristicModel(3), X[train], Y[train])
    out["weights"] = model.criterion_weights().round(3).tolist()
    out["start_losses"] = np.sort(model.start_losses).round(4).tolist()

    figure, axis = plt.subplots(figsize=(4.2, 2.5))
    ks = list(out["clusters"])
    for key, color, label in (("test_explained", BLUE, "Explained pairs"), ("test_rand", ORANGE, "Clustering intersection")):
        axis.plot(ks, [out["clusters"][K][key] for K in ks], color=color, lw=2, marker="o", ms=5, label=label)
    axis.set_xlabel("Number of clusters K")
    axis.set_ylabel("Share on the test pairs")
    axis.set_ylim(0, 1.03)
    axis.legend(loc="lower right")
    save(figure, "heuristic_clusters")
    return out


def choice_log_probability(model, cars):
    """Logit probability of each of the six cars for each cluster, as (n, 6, K)."""
    u = model.predict_utility(cars.reshape(-1, cars.shape[2])).reshape(len(cars), 6, -1) * model.scale
    return u - logsumexp(u, axis=1, keepdims=True)


def car_scores(model, cars, chosen):
    log_p = choice_log_probability(model, cars)
    own = log_p[np.arange(len(cars)), chosen]
    X, Y = to_pairs(cars, chosen)
    return {"log_likelihood": logsumexp(own, axis=1) - np.log(own.shape[1]),
            "first": np.exp(log_p).mean(axis=2).argmax(axis=1) == chosen,
            "best_of_a_cluster": (log_p.argmax(axis=1) == chosen[:, None]).any(axis=1),
            "explained": EXPLAINED.from_model(model, X, Y)}


def fit_cars(K, cars, chosen, seed=123):
    return timed(HeuristicModel(K, n_pieces=3, sharpness=1, penalty=1e-4, n_starts=8, seed=seed),
                 *to_pairs(cars, chosen), 5)


def cars():
    data, chosen, customer = load_cars("data")
    fold = np.random.RandomState(0).permutation(len(data)) % 5
    shuffled = np.random.RandomState(1).randint(0, 6, len(data))  # choices with no preference behind them
    out, reference = {"clusters": {}}, None
    for K in range(1, 7):
        parts = [car_scores(fit_cars(K, data[fold != f], chosen[fold != f]), data[fold == f], chosen[fold == f]) for f in range(5)]
        ll = np.concatenate([p["log_likelihood"] for p in parts])
        reference = ll if reference is None else reference
        gain = ll - reference
        row = {name: float(np.concatenate([p[name] for p in parts]).mean()) for name in ("log_likelihood", "first", "best_of_a_cluster")}
        row |= {"explained": float(np.mean([p["explained"] for p in parts])),
                "gain_over_one": float(gain.mean()), "gain_error": float(gain.std() / np.sqrt(len(gain)))}
        if K <= 4:
            null = [car_scores(fit_cars(K, data[fold != f], shuffled[fold != f]), data[fold == f], shuffled[fold == f]) for f in range(2)]
            row["explained_random_choices"] = float(np.mean([p["explained"] for p in null]))
        out["clusters"][K] = row
        print(K, row, flush=True)
    # Is the direction that we gave to each numeric criterion right? Offer the model both directions.
    n_numeric = len(DIRECTION)
    both = np.concatenate([data, -data[:, :, :n_numeric]], axis=2)
    parts = [car_scores(fit_cars(1, both[fold != f], chosen[fold != f]), both[fold == f], chosen[fold == f]) for f in range(5)]
    model = fit_cars(1, both, chosen)
    weight = model.criterion_weights()[0] * model.scale[0]
    out["directions"] = {"log_likelihood": float(np.concatenate([p["log_likelihood"] for p in parts]).mean()),
                         "weights": {c: [weight[i], weight[len(CRITERIA) + i]] for i, c in enumerate(DIRECTION)}}

    out["always_most_chosen"] = float(np.bincount(chosen).max() / len(chosen))

    out["models"] = {}
    for K in (2, 3, 4):
        models = [fit_cars(K, data, chosen, seed) for seed in range(4)]
        labels = [choice_log_probability(m, data)[np.arange(len(data)), chosen].argmax(axis=1) for m in models]
        model, label = models[0], labels[0]
        out["models"][K] = {
            "loss_by_seed": [m.loss for m in models],
            "agreement_between_seeds": [INTERSECTION(labels[0], other) for other in labels[1:]],
            "scale": model.scale.tolist(), "customers": np.bincount(label, minlength=K).tolist(),
            "weights": {c: (model.criterion_weights()[:, i] * model.scale).round(3).tolist() for i, c in enumerate(CRITERIA)},
            "profile": {c: [float(customer[c][label == k].mean()) for k in range(K)] for c in customer},
            "bought": {c: [float(data[np.arange(len(data)), chosen][label == k, i].mean()) for k in range(K)] for i, c in enumerate(CRITERIA)}}

    figure, axis = plt.subplots(figsize=(4.2, 2.3))
    ks = list(out["clusters"])[1:]
    axis.errorbar(ks, [out["clusters"][K]["gain_over_one"] for K in ks], [out["clusters"][K]["gain_error"] for K in ks],
                  color=BLUE, marker="o", ms=6, lw=0, elinewidth=2)
    axis.axhline(0, color=INK, lw=0.8)
    axis.set_xticks(ks)
    axis.set_xlabel("Number of clusters K")
    axis.set_ylabel("Gain per new customer")
    save(figure, "cars_clusters")

    names = {"price": "Low price", "range": "Range", "acc": "Fast acceleration", "speed": "Top speed", "pollution": "Low pollution",
             "space": "Luggage space", "cost": "Low cost per mile", "station": "Many stations", "fuel=gasoline": "Gasoline",
             "fuel=methanol": "Methanol", "fuel=cng": "Natural gas", "fuel=electric": "Electric"}
    weights = out["models"][2]["weights"]
    figure, axis = plt.subplots(figsize=(5.2, 3.6))
    rows = np.arange(len(names))
    for k, (color, marker) in enumerate(((BLUE, "o"), (ORANGE, "s"))):
        axis.scatter([weights[c][k] for c in names], rows, color=color, marker=marker, s=38, zorder=3, label=f"Cluster {k + 1}")
    axis.hlines(rows, [min(weights[c]) for c in names], [max(weights[c]) for c in names], color=GRID, lw=3, zorder=2)
    axis.set_yticks(rows, names.values())
    axis.invert_yaxis()
    axis.set_xlabel("Value from the worst level to the best one")
    figure.legend(*axis.get_legend_handles_labels(), loc="upper center", ncol=2, bbox_to_anchor=(0.55, 0.98))
    save(figure, "cars_weights")
    return out


if __name__ == "__main__":
    os.makedirs("results", exist_ok=True)
    path = "results/results.json"
    results = json.load(open(path)) if os.path.exists(path) else {}
    parts = {"mip": mip, "heuristic": heuristic, "cars": cars}
    for name in sys.argv[1:] or parts:
        results[name] = json.loads(json.dumps(parts[name](), default=float))
        json.dump(results, open(path, "w"), indent=1)
        print(name, "done", flush=True)
