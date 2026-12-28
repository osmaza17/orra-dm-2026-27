import pickle
from functools import lru_cache
from abc import abstractmethod

import gurobipy as gp
import numpy as np
from gurobipy import GRB
from scipy.optimize import minimize
from scipy.special import logsumexp, softmax


class BaseModel(object):
    """
    Base class for models, to be used as coding pattern skeleton.
    Can be used for a model on a single cluster or on multiple clusters"""

    def __init__(self):
        """Initialization of your model and its hyper-parameters"""
        pass

    @abstractmethod
    def fit(self, X, Y):
        """Fit function to find the parameters according to (X, Y) data.
        (X, Y) formatting must be so that X[i] is preferred to Y[i] for all i.

        Parameters
        ----------
        X: np.ndarray
            (n_samples, n_features) features of elements preferred to Y elements
        Y: np.ndarray
            (n_samples, n_features) features of unchosen elements
        """
        # Customize what happens in the fit function
        return

    @abstractmethod
    def predict_utility(self, X):
        """Method to call the decision function of your model

        Parameters:
        -----------
        X: np.ndarray
            (n_samples, n_features) list of features of elements

        Returns
        -------
        np.ndarray:
            (n_samples, n_clusters) array of decision function value for each cluster.
        """
        # Customize what happens in the predict utility function
        return

    def predict_preference(self, X, Y):
        """Method to predict which pair is preferred between X[i] and Y[i] for all i.
        Returns a preference for each cluster.

        Parameters
        -----------
        X: np.ndarray
            (n_samples, n_features) list of features of elements to compare with Y elements of same index
        Y: np.ndarray
            (n_samples, n_features) list of features of elements to compare with X elements of same index

        Returns
        -------
        np.ndarray:
            (n_samples, n_clusters) array of preferences for each cluster. 1 if X is preferred to Y, 0 otherwise
        """
        X_u = self.predict_utility(X)
        Y_u = self.predict_utility(Y)

        return (X_u - Y_u > 0).astype(int)

    def predict_cluster(self, X, Y):
        """Predict which cluster prefers X over Y THE MOST, meaning that if several cluster prefer X over Y, it will
        be assigned to the cluster showing the highest utility difference). The reversal is True if none of the clusters
        prefer X over Y.
        Compared to predict_preference, it indicates a cluster index.

        Parameters
        -----------
        X: np.ndarray
            (n_samples, n_features) list of features of elements to compare with Y elements of same index
        Y: np.ndarray
            (n_samples, n_features) list of features of elements to compare with X elements of same index

        Returns
        -------
        np.ndarray:
            (n_samples, ) index of cluster with highest preference difference between X and Y.
        """
        X_u = self.predict_utility(X)
        Y_u = self.predict_utility(Y)

        return np.argmax(X_u - Y_u, axis=1)

    def save_model(self, path):
        """Save the model in a pickle file. Don't hesitate to change it in the child class if needed

        Parameters
        ----------
        path: str
            path indicating the file in which the model will be saved
        """
        with open(path, "wb") as f:
            pickle.dump(self, f)

    @classmethod
    def load_model(clf, path):
        """Load a model saved in a pickle file. Don't hesitate to change it in the child class if needed

        Parameters
        ----------
        path: str
            path indicating the path to the file to load
        """
        with open(path, "rb") as f:
            model = pickle.load(f)
        return model


class RandomExampleModel(BaseModel):
    """Example of a model on two clusters, drawing random coefficients.
    You can use it to understand how to write your own model and the data format that we are waiting for.
    This model does not work well but you should have the same data formatting with TwoClustersMIP.
    """

    def __init__(self):
        self.seed = 444
        self.weights = self.instantiate()

    def instantiate(self):
        """No particular instantiation"""
        return []

    def fit(self, X, Y):
        """fit function, sets random weights for each cluster. Totally independant from X & Y.

        Parameters
        ----------
        X: np.ndarray
            (n_samples, n_features) features of elements preferred to Y elements
        Y: np.ndarray
            (n_samples, n_features) features of unchosen elements
        """
        np.random.seed(self.seed)
        num_features = X.shape[1]
        weights_1 = np.random.rand(num_features) # Weights cluster 1
        weights_2 = np.random.rand(num_features) # Weights cluster 2

        weights_1 = weights_1 / np.sum(weights_1)
        weights_2 = weights_2 / np.sum(weights_2)
        self.weights = [weights_1, weights_2]
        return self

    def predict_utility(self, X):
        """Simple utility function from random weights.

        Parameters:
        -----------
        X: np.ndarray
            (n_samples, n_features) list of features of elements

        Returns
        -------
        np.ndarray:
            (n_samples, n_clusters) array of decision function value for each cluster.
        """
        u_1 = np.dot(X, self.weights[0]) # Utility for cluster 1 = X^T.w_1
        u_2 = np.dot(X, self.weights[1]) # Utility for cluster 2 = X^T.w_2
        return np.stack([u_1, u_2], axis=1) # Stacking utilities over cluster on axis 1


class UTAModel(BaseModel):
    """Shared part of our two models: K additive UTA value functions.

    The scale of criterion i goes from x_i^0 to x_i^L, its lowest and highest value in the
    training data, and is cut into L equal pieces. A value function is stored through its
    increments w[k, i, l] = u_i^k(x_i^{l+1}) - u_i^k(x_i^l) >= 0, whose sum over i and l is 1.
    So u_k is linear in w, and it goes from 0 (worst product) to 1 (best product).
    """

    def __init__(self, n_pieces, n_clusters):
        self.n_pieces = n_pieces
        self.n_clusters = n_clusters
        self.weights = None  # (n_clusters, n_criteria, n_pieces), set by fit

    def _set_scale(self, X, Y):
        both = np.concatenate([X, Y])
        self.low = both.min(axis=0)
        span = both.max(axis=0) - self.low
        self.span = np.where(span > 0, span, 1.0)  # a constant criterion adds nothing

    def _pieces(self, X):
        """Share of each piece that lies below x_i, as (n_samples, n_criteria * n_pieces)."""
        position = np.clip((np.asarray(X, float) - self.low) / self.span, 0, 1) * self.n_pieces
        filled = np.clip(position[:, :, None] - np.arange(self.n_pieces), 0, 1)
        return filled.reshape(len(filled), -1)

    def predict_utility(self, X):
        """Value of each product for each cluster, as (n_samples, n_clusters)."""
        return self._pieces(X) @ self.weights.reshape(self.n_clusters, -1).T

    def marginal_functions(self):
        """Breakpoints (n_criteria, L+1) and values u_i^k (n_clusters, n_criteria, L+1)."""
        grid = np.linspace(0, 1, self.n_pieces + 1)
        breakpoints = self.low[:, None] + self.span[:, None] * grid
        values = np.concatenate([np.zeros(self.weights.shape[:2] + (1,)), self.weights.cumsum(axis=2)], axis=2)
        return breakpoints, values

    def criterion_weights(self):
        """Weight u_i^k(x_i^L) of each criterion in each cluster, as (n_clusters, n_criteria)."""
        return self.weights.sum(axis=2)


@lru_cache
def gurobi_env():
    """One environment for all the models: an academic web licence allows few open sessions."""
    return gp.Env(params={"OutputFlag": 0})


class TwoClustersMIP(UTAModel):
    """Mixed-integer program that finds the clusters and their UTA functions at once.

    min  sum_j sigma_j
    s.t. u_i^k(x_i^0) = 0, u_i^k(x_i^{l+1}) >= u_i^k(x_i^l), sum_i u_i^k(x_i^L) = 1
         u_k(x^(j)) - u_k(y^(j)) + sigma_j >= epsilon - M (1 - z_jk)     for all j, k
         sum_k z_jk = 1                                                  for all j
         sigma_j >= 0, z_jk binary
    with M = 1 + epsilon, enough because every value is between 0 and 1.
    """

    def __init__(self, n_pieces=5, n_clusters=2, epsilon=1e-3, time_limit=600, verbose=False, warm_start=True):
        """
        Parameters
        ----------
        n_pieces: int
            Number L of linear pieces per criterion.
        n_clusters: int
            Number K of clusters.
        epsilon: float
            Smallest advantage of the preferred product that counts as a preference.
        time_limit: float
            Seconds that Gurobi may use. The best solution found so far is kept.
        warm_start: bool
            Give Gurobi the solution of HeuristicModel as its first solution.
        """
        super().__init__(n_pieces, n_clusters)
        self.epsilon = epsilon
        self.time_limit = time_limit
        self.verbose = verbose
        self.warm_start = warm_start
        self.seed = 123

    def fit(self, X, Y):
        self._set_scale(X, Y)
        D = self._pieces(X) - self._pieces(Y)
        P, Q = D.shape
        K, eps = self.n_clusters, self.epsilon

        with gp.Model(env=gurobi_env()) as model:
            model.Params.OutputFlag = int(self.verbose)
            model.Params.TimeLimit = self.time_limit
            model.Params.Seed = self.seed
            w = model.addMVar((K, Q), lb=0, ub=1, name="w")
            z = model.addMVar((P, K), vtype=GRB.BINARY, name="z")
            sigma = model.addMVar(P, lb=0, name="sigma")
            model.addConstr(w.sum(axis=1) == 1)
            model.addConstr(z.sum(axis=1) == 1)
            for k in range(K):
                model.addConstr(D @ w[k] + sigma - (1 + eps) * z[:, k] >= -1)
            for k in range(K - 1):  # the clusters are interchangeable: order them by their first criterion
                model.addConstr(w[k, : self.n_pieces].sum() >= w[k + 1, : self.n_pieces].sum())
            model.setObjective(sigma.sum(), GRB.MINIMIZE)

            if self.warm_start:  # with the clusters in the order that the model asks for
                start = HeuristicModel(K, self.n_pieces, seed=self.seed).fit(X, Y)
                increments = start.weights[np.argsort(-start.criterion_weights()[:, 0])].reshape(K, Q)
                w.Start = increments / increments.sum(axis=1, keepdims=True)
                z.Start = np.eye(K)[(D @ increments.T).argmax(axis=1)]

            model.optimize()
            if model.SolCount == 0:
                raise RuntimeError(f"Gurobi found no solution (status {model.Status})")

            self.weights = np.maximum(w.X, 0).reshape(K, X.shape[1], self.n_pieces)
            self.total_error = model.ObjVal
            self.bound = model.ObjBound
            self.status = model.Status
            self.runtime = model.Runtime
        return self


class HeuristicModel(UTAModel):
    """K UTA models fitted together by continuous optimisation. No integer variable, so it scales.

    A decision is one customer who takes x and leaves y_1, ..., y_m. Cluster k takes x with the
    logit probability p_k = 1 / (1 + sum_r exp(u_k(y_r) - u_k(x))), where the scale of u_k is free.
    With one pair per decision (m = 1), p_k is the logistic function of u_k(x) - u_k(y).
    We minimise over w >= 0, with L-BFGS-B,

        - mean over the decisions of (1/t) log( mean over k of p_k^t )  +  penalty * ||w||^2.

    With t = 1 this is the likelihood of a mixture with equal shares. With a larger t, called
    sharpness, only the cluster that explains the decision best counts, as in the MIP, where one
    cluster per pair is enough. Several random starts run on a sample, and the best one goes on
    with all the data. At the end each u_k is divided by its total, which changes no preference
    of the cluster.

    Several pairs can come from one decision of one customer, such as the chosen car against each
    of the five others. The argument pairs_per_decision of fit keeps them in the same cluster.
    """

    def __init__(self, n_clusters=3, n_pieces=5, sharpness=3.0, penalty=1e-6, n_starts=40, sample_size=4000, seed=123):
        """
        Parameters
        ----------
        sharpness: float
            The exponent t. Use 1 for noisy data, such as real choices.
        penalty: float
            Weight of the squared increments. It keeps the scale finite when the data has no noise.
            Noisy data needs a larger value.
        n_starts: int
            Number of random starts.
        sample_size: int
            Decisions that each start uses.
        """
        super().__init__(n_pieces, n_clusters)
        self.sharpness = sharpness
        self.penalty = penalty
        self.n_starts = n_starts
        self.sample_size = sample_size
        self.seed = seed

    def _loss(self, flat_w, D, size, penalty):
        """The objective above and its gradient. D holds the pairs, `size` rows per decision."""
        K, t, w = self.n_clusters, self.sharpness, flat_w.reshape(self.n_clusters, -1)
        gain = D @ w.T
        # one more row of zeros is the chosen product against itself
        terms = np.concatenate([np.zeros((len(D) // size, 1, K)), -gain.reshape(-1, size, K)], axis=1)
        log_p = -logsumexp(terms, axis=1)
        rejected = softmax(terms, axis=1)[:, 1:].reshape(-1, K)  # logit probability of each y
        share = softmax(t * log_p, axis=1)  # how much each cluster counts for each decision
        value = -(logsumexp(t * log_p, axis=1) - np.log(K)).mean() / t + penalty * (w**2).sum()
        gradient = -(share.repeat(size, axis=0) * rejected).T @ D / len(log_p) + 2 * penalty * w
        return value, gradient.ravel()

    def _descend(self, w, D, size, penalty, iterations):
        return minimize(self._loss, w.ravel(), args=(D, size, penalty), jac=True, method="L-BFGS-B",
                        bounds=[(0, None)] * w.size, options={"maxiter": iterations})

    def fit(self, X, Y, pairs_per_decision=1):
        """X[j] is preferred to Y[j]. The pairs of one decision are consecutive rows."""
        self._set_scale(X, Y)
        D = self._pieces(X) - self._pieces(Y)
        K, (P, Q), size = self.n_clusters, D.shape, pairs_per_decision
        rng = np.random.default_rng(self.seed)
        drawn = rng.permutation(P // size)[: self.sample_size]
        sample = D.reshape(-1, size, Q)[drawn].reshape(-1, Q)

        self.start_losses = []
        best = None
        for _ in range(self.n_starts):
            # random value functions, with a large scale: a small one ends more often in a poor local minimum
            start = 150 * rng.dirichlet(np.full(Q, 0.5), size=K)
            # the starts use a larger penalty, which makes them faster
            result = self._descend(start, sample, size, max(self.penalty, 1e-5), 300)
            self.start_losses.append(result.fun)
            if best is None or result.fun < best.fun:
                best = result
        final = self._descend(best.x, D, size, self.penalty, 1000)

        w = final.x.reshape(K, Q)
        self.scale = w.sum(axis=1)
        self.loss = final.fun
        self.weights = (w / np.maximum(self.scale, 1e-12)[:, None]).reshape(K, X.shape[1], self.n_pieces)
        return self
