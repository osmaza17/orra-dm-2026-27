"""The numbers of every table and figure of the report. Run it from this folder: python experiments.py

It writes results/results.json and results/*.pdf. A part can run alone: python experiments.py cars
"""
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor

sys.path.append("python/")

os.environ.setdefault("OMP_NUM_THREADS", "1")  # the cars run in several processes

import matplotlib.pyplot as plt
import numpy as np
from cars import CRITERIA, DIRECTION, load_cars, to_pairs
from data import Dataloader
from metrics import ClusterIntersection, PairsExplained
from models import HeuristicModel, TwoClustersMIP, UTAModel
from scipy.optimize import minimize
from scipy.special import log_softmax, logsumexp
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


def invented(seed, n=2000):
    """New pairs like the ones of dataset_4, where both clusters explain only 1 % of the pairs."""
    rng = np.random.default_rng(seed)
    truth = UTAModel(5, 2)
    truth.low, truth.span = np.zeros(4), np.ones(4)
    truth.weights = rng.dirichlet(np.full(20, 0.5), size=2).reshape(2, 4, 5)
    A, B = rng.random((60000, 4)), rng.random((60000, 4))
    gain = truth.predict_utility(A) - truth.predict_utility(B)
    agree = gain[:, 0] * gain[:, 1] > 0
    kept = np.r_[np.flatnonzero(~agree)[: int(0.99 * n)], np.flatnonzero(agree)[: int(0.01 * n)]]
    Z = rng.integers(0, 2, len(kept))
    right = (gain[kept, Z] > 0)[:, None]
    return np.where(right, A[kept], B[kept]), np.where(right, B[kept], A[kept]), Z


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
            "sharpness": {t: scores(timed(HeuristicModel(2, sharpness=t), X[train], Y[train]), X, Y, Z, train, test)
                          for t in (1, 2, 5, 10)}}

    out["invented"] = {}
    for seed in range(100, 120):
        Xi, Yi, Zi = invented(seed)
        out["invented"][seed] = {}
        for name, model in (("MIP", TwoClustersMIP(time_limit=60)), ("heuristic", HeuristicModel(2))):
            out["invented"][seed][name] = scores(timed(model, Xi, Yi), Xi, Yi, Zi, everything, everything)
        print(seed, out["invented"][seed], flush=True)

    # the same products, paired at random: do the clusters really disagree?
    products = np.random.RandomState(0).permutation(np.concatenate([X, Y]))
    gain = full.predict_utility(products[: len(X)]) - full.predict_utility(products[len(X):])
    out["random_pairs"] = {"explained": float((gain.max(axis=1) > 0).mean()), "agree": float((gain.prod(axis=1) > 0).mean())}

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
                                  "rand": INTERSECTION.from_model(model, Xn, Yn, Z),
                                  "rand_original_pairs": INTERSECTION.from_model(model, X, Y, Z), "error": model.total_error}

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


def scaling():
    """The MIP on dataset_10 with more and more pairs, with and without the start of the heuristic."""
    X, Y, Z = load("dataset_10")
    test, out = np.arange(32001, len(X)), {}
    for warm in (False, True):
        out["with start" if warm else "without start"] = rows = {}
        for n in (250, 500, 1000, 2000, 4000) + ((8000, 16000) if warm else ()):
            model = timed(TwoClustersMIP(n_clusters=3, time_limit=120, warm_start=warm), X[:n], Y[:n])
            rows[n] = scores(model, X, Y, Z, np.arange(n), test) | {"error": model.total_error, "bound": model.bound}
            print(warm, n, rows[n], flush=True)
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


def published_logit(data, chosen, customer, electric, methanol):
    """Log-likelihood of the simple logit in Table 3 of McFadden and Train (2000), which is -7391.83."""
    column = {c: data[:, :, i] for i, c in enumerate(CRITERIA)}
    size = sum(level * column[f"size={level}"] for level in range(4))
    college, big, short = (customer[c].to_numpy()[:, None] for c in ("college", "hsg2", "coml5"))
    ev, met = column[f"fuel={electric}"], column[f"fuel={methanol}"]
    terms = [column[c] for c in DIRECTION] + [size, column["size=3"] * big]
    terms += [column[f"type={t}"] for t in ("sportuv", "sportcar", "stwagon", "truck", "van")]
    terms += [ev, ev * short, ev * college, column["fuel=cng"], met, met * college]
    A = np.stack(terms, axis=2)
    A = A / A.std(axis=(0, 1))

    def loss(w):
        log_p = log_softmax(A @ w, axis=1)
        own = np.arange(len(A)), chosen
        return -log_p[own].sum(), np.einsum("ij,ijk->k", np.exp(log_p), A) - A[own].sum(axis=0)
    return -float(minimize(loss, np.zeros(A.shape[2]), jac=True, method="BFGS").fun)


def held_out(task):
    """Scores of K clusters on one fold, trained on the others."""
    K, cars, chosen, fold, f = task
    return car_scores(fit_cars(K, cars[fold != f], chosen[fold != f]), cars[fold == f], chosen[fold == f])


def cars():
    data, chosen, customer = load_cars("data")
    n = len(data)
    folds = [np.random.RandomState(seed).permutation(n) % 5 for seed in range(3)]  # three ways to split the customers
    shuffled = np.random.RandomState(1).randint(0, 6, n)  # choices with no preference behind them
    n_numeric = len(DIRECTION)
    # the same cars with one more 0/1 criterion for each position in the list of six
    placed = np.concatenate([data, np.broadcast_to(np.eye(6), (n, 6, 6))], axis=2)
    # the same cars with each numeric criterion in both directions
    both = np.concatenate([data, -data[:, :, :n_numeric]], axis=2)

    runs = {("real", K, s): (K, data, chosen, folds[s]) for K in range(1, 7) for s in range(3)}
    runs |= {("random", K, 0): (K, data, shuffled, folds[0]) for K in range(1, 5)}
    runs |= {("position", K, s): (K, placed, chosen, folds[s]) for K in (1, 2, 4) for s in range(3)}
    runs |= {("directions", 1, 0): (1, both, chosen, folds[0])}
    with ProcessPoolExecutor(8) as pool:
        parts = list(pool.map(held_out, [(*run, f) for run in runs.values() for f in range(5)]))
    results = {}
    for index, (key, (_, _, _, fold)) in enumerate(runs.items()):
        five = parts[5 * index: 5 * index + 5]
        ll = np.empty(n)
        for f in range(5):
            ll[fold == f] = five[f]["log_likelihood"]
        results[key] = {"ll": ll, "explained": float(np.mean([p["explained"] for p in five])),
                        "first": float(np.concatenate([p["first"] for p in five]).mean())}

    def summary(name, K):
        """Mean over the three splits. The error is the one of a mean over customers."""
        splits = range(3) if (name, K, 1) in results else range(1)
        gains = np.array([results[name, K, s]["ll"] - results[name, 1, s]["ll"] for s in splits])
        mean = {m: float(np.mean([results[name, K, s][m] for s in splits])) for m in ("first", "explained")}
        return mean | {"log_likelihood": float(np.mean([results[name, K, s]["ll"].mean() for s in splits])),
                       "gain_over_one": float(gains.mean()), "gain_error": float(gains.mean(axis=0).std() / np.sqrt(n)),
                       "gain_by_split": gains.mean(axis=1).tolist()}

    out = {"published_logit": {"names corrected": published_logit(data, chosen, customer, "electric", "methanol"),
                               "names of the file": published_logit(data, chosen, customer, "methanol", "electric")}}
    out |= {"clusters": {K: summary("real", K) for K in range(1, 7)}}
    for K in range(1, 5):
        out["clusters"][K]["explained_random_choices"] = summary("random", K)["explained"]
    out["score_error"] = float(np.mean([results["real", 1, s]["ll"].std() for s in range(3)]) / np.sqrt(n))
    out["position"] = {K: summary("position", K) for K in (1, 2, 4)}
    alone = np.concatenate([np.log(np.bincount(chosen[f0 != f], minlength=6) / (f0 != f).sum())[chosen[f0 == f]]
                            for f0 in folds for f in range(5)])
    out["position"]["alone"] = float(alone.mean())
    out["position"]["fuel_by_position"] = {c: data[:, :, CRITERIA.index(c)].mean(axis=0).tolist() for c in CRITERIA if "fuel" in c}
    model = fit_cars(2, placed, chosen)
    out["position"]["weights"] = {c: (model.criterion_weights()[:, i] * model.scale).round(3).tolist() for i, c in enumerate(CRITERIA)}

    # Is the direction that we gave to each numeric criterion right? Offer the model both directions.
    model = fit_cars(1, both, chosen)
    weight = model.criterion_weights()[0] * model.scale[0]
    out["directions"] = {"log_likelihood": summary("directions", 1)["log_likelihood"],
                         "same_split": float(results["real", 1, 0]["ll"].mean()),
                         "weights": {c: [weight[i], weight[len(CRITERIA) + i]] for i, c in enumerate(DIRECTION)}}
    out["always_most_chosen"] = float(np.bincount(chosen).max() / n)

    # Do two halves of the customers give the same two clusters?
    def label_of(model):
        return choice_log_probability(model, data)[np.arange(n), chosen].argmax(axis=1)
    whole, half = label_of(fit_cars(2, data, chosen)), np.random.RandomState(0).permutation(n) % 2
    out["halves"] = []
    for h in range(2):
        model = fit_cars(2, data[half == h], chosen[half == h])
        same = float((label_of(model) == whole).mean())
        order = [0, 1] if same >= 0.5 else [1, 0]
        out["halves"].append({"same_cluster": max(same, 1 - same), "weights": {
            c: (model.criterion_weights()[order, i] * model.scale[order]).round(3).tolist() for i, c in enumerate(CRITERIA)}})

    out["models"] = {}
    for K in (2, 3, 4):
        models = [fit_cars(K, data, chosen, seed) for seed in range(4)]
        labels = [label_of(m) for m in models]
        model, label = models[0], labels[0]
        out["models"][K] = {
            "loss_by_seed": [m.loss for m in models],
            "agreement_between_seeds": [INTERSECTION(labels[0], other) for other in labels[1:]],
            "scale": model.scale.tolist(), "customers": np.bincount(label, minlength=K).tolist(),
            "weights": {c: (model.criterion_weights()[:, i] * model.scale).round(3).tolist() for i, c in enumerate(CRITERIA)},
            "profile": {c: [float(customer[c][label == k].mean()) for k in range(K)] for c in customer},
            "bought": {c: [float(data[np.arange(len(data)), chosen][label == k, i].mean()) for k in range(K)] for i, c in enumerate(CRITERIA)}}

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
    parts = {"mip": mip, "scaling": scaling, "heuristic": heuristic, "cars": cars}
    for name in sys.argv[1:] or parts:
        results[name] = json.loads(json.dumps(parts[name](), default=float))
        json.dump(results, open(path, "w"), indent=1)
        print(name, "done", flush=True)
