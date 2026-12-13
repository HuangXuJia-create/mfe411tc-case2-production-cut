"""Binary classifiers implemented with NumPy for Case 2 (Production Cut).

Includes L2LogisticRegression, CARTDecisionTreeClassifier, RandomForestClassifier,
and HistGBDTClassifier.
"""

from __future__ import annotations

from typing import Optional, List
import numpy as np


def _sigmoid(z: np.ndarray) -> np.ndarray:
    z_clipped = np.clip(z, -35.0, 35.0)
    return 1.0 / (1.0 + np.exp(-z_clipped))


class L2LogisticRegression:
    """Class-balanced L2-regularized logistic regression via IRLS/Newton steps."""

    def __init__(self, l2_reg: float = 5.0, max_iter: int = 40, tol: float = 1e-6) -> None:
        self.l2_reg = l2_reg
        self.max_iter = max_iter
        self.tol = tol
        self.coef_: Optional[np.ndarray] = None
        self.intercept_: float = 0.0

    def fit(self, X: np.ndarray, y: np.ndarray) -> "L2LogisticRegression":
        X = np.ascontiguousarray(X, dtype=np.float64)
        y = np.ascontiguousarray(y, dtype=np.float64)
        n, p = X.shape
        n_pos = max(1.0, float(np.sum(y == 1.0)))
        n_neg = max(1.0, float(np.sum(y == 0.0)))
        sample_w = np.where(y == 1.0, n / (2.0 * n_pos), n / (2.0 * n_neg))

        X_aug = np.column_stack([np.ones(n, dtype=np.float64), X])
        w = np.zeros(p + 1, dtype=np.float64)
        reg = np.eye(p + 1, dtype=np.float64) * self.l2_reg
        reg[0, 0] = 0.0

        for _ in range(self.max_iter):
            logits = np.einsum("ij,j->i", X_aug, w)
            prob = _sigmoid(logits)
            r = sample_w * (prob - y)
            grad = np.einsum("ij,i->j", X_aug, r) + reg @ w
            diag_h = np.maximum(1e-6, sample_w * prob * (1.0 - prob))
            Xw = X_aug * diag_h[:, None]
            hess = Xw.T @ X_aug + reg + np.eye(p + 1) * 1e-6
            step = np.linalg.solve(hess, grad)
            w -= step
            if float(np.linalg.norm(step)) < self.tol:
                break

        self.intercept_ = float(w[0])
        self.coef_ = w[1:].copy()
        return self

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        X = np.ascontiguousarray(X, dtype=np.float64)
        logits = self.intercept_ + np.einsum("ij,j->i", X, self.coef_)
        return _sigmoid(logits)


class _ClfNode:
    __slots__ = ("feature", "threshold", "left", "right", "value")

    def __init__(
        self,
        feature: int = -1,
        threshold: float = 0.0,
        left: Optional["_ClfNode"] = None,
        right: Optional["_ClfNode"] = None,
        value: float = 0.0,
    ) -> None:
        self.feature = feature
        self.threshold = threshold
        self.left = left
        self.right = right
        self.value = value


class CARTDecisionTreeClassifier:
    """Quantile-binned Gini impurity classification tree with optional sample weights."""

    def __init__(
        self,
        max_depth: int = 6,
        min_samples_leaf: int = 15,
        n_bins: int = 24,
        max_features: Optional[int] = None,
        seed: int = 42,
    ) -> None:
        self.max_depth = max_depth
        self.min_samples_leaf = min_samples_leaf
        self.n_bins = n_bins
        self.max_features = max_features
        self.seed = seed
        self.root_: Optional[_ClfNode] = None

    def _build(
        self,
        X: np.ndarray,
        y: np.ndarray,
        w: np.ndarray,
        depth: int,
        rng: np.random.Generator,
        cand_thresholds: List[np.ndarray],
    ) -> _ClfNode:
        w_sum = float(np.sum(w))
        p_pos = float(np.sum(w * y) / max(1e-12, w_sum))
        if depth >= self.max_depth or len(y) < 2 * self.min_samples_leaf or p_pos <= 1e-6 or p_pos >= 1.0 - 1e-6:
            return _ClfNode(value=p_pos)

        parent_gini = 1.0 - p_pos * p_pos - (1.0 - p_pos) ** 2
        best_gain = 1e-7
        best_feat = -1
        best_thr = 0.0

        p = X.shape[1]
        feats = rng.choice(p, size=self.max_features, replace=False) if (self.max_features and self.max_features < p) else np.arange(p)
        wy_sum = float(np.sum(w * y))

        for f in feats:
            thrs = cand_thresholds[f]
            if len(thrs) == 0:
                continue
            xf = X[:, f]
            for thr in thrs:
                left = xf <= thr
                n_l = int(np.sum(left))
                n_r = len(y) - n_l
                if n_l < self.min_samples_leaf or n_r < self.min_samples_leaf:
                    continue
                wl = float(np.sum(w[left]))
                wr = w_sum - wl
                if wl <= 1e-9 or wr <= 1e-9:
                    continue
                wyl = float(np.sum(w[left] * y[left]))
                wyr = wy_sum - wyl
                pl = wyl / wl
                pr = wyr / wr
                gl = 1.0 - pl * pl - (1.0 - pl) ** 2
                gr = 1.0 - pr * pr - (1.0 - pr) ** 2
                gain = parent_gini - (wl / w_sum) * gl - (wr / w_sum) * gr
                if gain > best_gain:
                    best_gain = gain
                    best_feat = int(f)
                    best_thr = float(thr)

        if best_feat == -1:
            return _ClfNode(value=p_pos)

        left_mask = X[:, best_feat] <= best_thr
        left_node = self._build(X[left_mask], y[left_mask], w[left_mask], depth + 1, rng, cand_thresholds)
        right_node = self._build(X[~left_mask], y[~left_mask], w[~left_mask], depth + 1, rng, cand_thresholds)
        return _ClfNode(feature=best_feat, threshold=best_thr, left=left_node, right=right_node, value=p_pos)

    def fit(self, X: np.ndarray, y: np.ndarray) -> "CARTDecisionTreeClassifier":
        X = np.ascontiguousarray(X, dtype=np.float64)
        y = np.ascontiguousarray(y, dtype=np.float64)
        n = len(y)
        n_pos = max(1.0, float(np.sum(y == 1.0)))
        n_neg = max(1.0, float(np.sum(y == 0.0)))
        w = np.where(y == 1.0, n / (2.0 * n_pos), n / (2.0 * n_neg))
        rng = np.random.default_rng(self.seed)
        quantiles = np.linspace(0.05, 0.95, self.n_bins)
        cand_thresholds = [np.unique(np.quantile(X[:, j], quantiles)) for j in range(X.shape[1])]
        self.root_ = self._build(X, y, w, 0, rng, cand_thresholds)
        return self

    def _pred_batch(self, node: _ClfNode, X: np.ndarray, idx: np.ndarray, out: np.ndarray) -> None:
        if node.feature == -1 or len(idx) == 0:
            out[idx] = node.value
            return
        mask = X[idx, node.feature] <= node.threshold
        self._pred_batch(node.left, X, idx[mask], out)
        self._pred_batch(node.right, X, idx[~mask], out)

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        out = np.empty(len(X), dtype=np.float64)
        self._pred_batch(self.root_, X, np.arange(len(X)), out)
        return out


class RandomForestClassifier:
    """Bagged ensemble of class-weighted quantile-binned CART classifiers."""

    def __init__(
        self,
        n_estimators: int = 40,
        max_depth: int = 8,
        min_samples_leaf: int = 8,
        feature_fraction: float = 0.70,
        seed: int = 42,
    ) -> None:
        self.n_estimators = n_estimators
        self.max_depth = max_depth
        self.min_samples_leaf = min_samples_leaf
        self.feature_fraction = feature_fraction
        self.seed = seed
        self.trees_: List[CARTDecisionTreeClassifier] = []

    def fit(self, X: np.ndarray, y: np.ndarray) -> "RandomForestClassifier":
        rng = np.random.default_rng(self.seed)
        n, p = X.shape
        max_f = max(1, int(round(p * self.feature_fraction)))
        self.trees_ = []
        for i in range(self.n_estimators):
            boot = rng.integers(0, n, size=n)
            tree = CARTDecisionTreeClassifier(
                max_depth=self.max_depth,
                min_samples_leaf=self.min_samples_leaf,
                n_bins=20,
                max_features=max_f,
                seed=self.seed + i * 19,
            )
            tree.fit(X[boot], y[boot])
            self.trees_.append(tree)
        return self

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        return np.mean([t.predict_proba(X) for t in self.trees_], axis=0)


class _GBDTNode:
    __slots__ = ("feature", "threshold", "left", "right", "value")

    def __init__(
        self,
        feature: int = -1,
        threshold: float = 0.0,
        left: Optional["_GBDTNode"] = None,
        right: Optional["_GBDTNode"] = None,
        value: float = 0.0,
    ) -> None:
        self.feature = feature
        self.threshold = threshold
        self.left = left
        self.right = right
        self.value = value


class _NewtonGradTree:
    """Second-order Newton gradient-boosted regression tree for weighted log-loss."""

    def __init__(self, max_depth: int = 4, min_samples_leaf: int = 12, l2_reg: float = 1.5, n_bins: int = 24) -> None:
        self.max_depth = max_depth
        self.min_samples_leaf = min_samples_leaf
        self.l2_reg = l2_reg
        self.n_bins = n_bins
        self.root_: Optional[_GBDTNode] = None

    def _build(
        self,
        X: np.ndarray,
        g: np.ndarray,
        h: np.ndarray,
        depth: int,
        cand_thresholds: List[np.ndarray],
    ) -> _GBDTNode:
        G = float(np.sum(g))
        H = float(np.sum(h))
        leaf_val = -G / (H + self.l2_reg)
        if depth >= self.max_depth or len(g) < 2 * self.min_samples_leaf:
            return _GBDTNode(value=leaf_val)

        parent_score = (G * G) / (H + self.l2_reg)
        best_gain = 1e-7
        best_feat = -1
        best_thr = 0.0

        for f in range(X.shape[1]):
            thrs = cand_thresholds[f]
            if len(thrs) == 0:
                continue
            xf = X[:, f]
            for thr in thrs:
                left = xf <= thr
                n_l = int(np.sum(left))
                n_r = len(g) - n_l
                if n_l < self.min_samples_leaf or n_r < self.min_samples_leaf:
                    continue
                gl = float(np.sum(g[left]))
                hl = float(np.sum(h[left]))
                gr = G - gl
                hr = H - hl
                gain = (gl * gl) / (hl + self.l2_reg) + (gr * gr) / (hr + self.l2_reg) - parent_score
                if gain > best_gain:
                    best_gain = gain
                    best_feat = f
                    best_thr = float(thr)

        if best_feat == -1:
            return _GBDTNode(value=leaf_val)

        left_mask = X[:, best_feat] <= best_thr
        left_node = self._build(X[left_mask], g[left_mask], h[left_mask], depth + 1, cand_thresholds)
        right_node = self._build(X[~left_mask], g[~left_mask], h[~left_mask], depth + 1, cand_thresholds)
        return _GBDTNode(feature=best_feat, threshold=best_thr, left=left_node, right=right_node, value=leaf_val)

    def fit(self, X: np.ndarray, g: np.ndarray, h: np.ndarray, cand_thresholds: List[np.ndarray]) -> "_NewtonGradTree":
        self.root_ = self._build(X, g, h, 0, cand_thresholds)
        return self

    def _pred_batch(self, node: _GBDTNode, X: np.ndarray, idx: np.ndarray, out: np.ndarray) -> None:
        if node.feature == -1 or len(idx) == 0:
            out[idx] = node.value
            return
        mask = X[idx, node.feature] <= node.threshold
        self._pred_batch(node.left, X, idx[mask], out)
        self._pred_batch(node.right, X, idx[~mask], out)

    def predict(self, X: np.ndarray) -> np.ndarray:
        out = np.empty(len(X), dtype=np.float64)
        self._pred_batch(self.root_, X, np.arange(len(X)), out)
        return out


class HistGBDTClassifier:
    """Histogram-binned Gradient Boosted Decision Trees with Newton updates and L2 regularization."""

    def __init__(
        self,
        n_estimators: int = 80,
        learning_rate: float = 0.08,
        max_depth: int = 4,
        min_samples_leaf: int = 12,
        l2_reg: float = 1.5,
        pos_weight: float = 1.0,
        subsample: float = 0.85,
        seed: int = 42,
    ) -> None:
        self.n_estimators = n_estimators
        self.learning_rate = learning_rate
        self.max_depth = max_depth
        self.min_samples_leaf = min_samples_leaf
        self.l2_reg = l2_reg
        self.pos_weight = pos_weight
        self.subsample = subsample
        self.seed = seed
        self.init_logit_: float = 0.0
        self.trees_: List[_NewtonGradTree] = []

    def fit(self, X: np.ndarray, y: np.ndarray) -> "HistGBDTClassifier":
        X = np.ascontiguousarray(X, dtype=np.float64)
        y = np.ascontiguousarray(y, dtype=np.float64)
        rng = np.random.default_rng(self.seed)
        n = len(y)
        w = np.where(y == 1.0, self.pos_weight, 1.0)
        p0 = float(np.sum(w * y) / np.sum(w))
        p0 = float(np.clip(p0, 1e-4, 1.0 - 1e-4))
        self.init_logit_ = float(np.log(p0 / (1.0 - p0)))
        logits = np.full(n, self.init_logit_, dtype=np.float64)

        quantiles = np.linspace(0.05, 0.95, 24)
        cand_thresholds = [np.unique(np.quantile(X[:, j], quantiles)) for j in range(X.shape[1])]
        sub_n = max(40, int(round(n * self.subsample)))
        self.trees_ = []

        for _ in range(self.n_estimators):
            prob = _sigmoid(logits)
            g = w * (prob - y)
            h = np.maximum(1e-6, w * prob * (1.0 - prob))
            idx = rng.choice(n, size=sub_n, replace=False) if sub_n < n else np.arange(n)
            tree = _NewtonGradTree(
                max_depth=self.max_depth,
                min_samples_leaf=self.min_samples_leaf,
                l2_reg=self.l2_reg,
            )
            tree.fit(X[idx], g[idx], h[idx], cand_thresholds)
            logits += self.learning_rate * tree.predict(X)
            self.trees_.append(tree)
        return self

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        logits = np.full(len(X), self.init_logit_, dtype=np.float64)
        for tree in self.trees_:
            logits += self.learning_rate * tree.predict(X)
        return _sigmoid(logits)
