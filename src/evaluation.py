"""Cross-validation, classification metrics, permutation importance, and operating-window checks."""

from __future__ import annotations

from typing import Dict, Any, List, Tuple
import numpy as np
import pandas as pd


def compute_roc_auc(y_true: np.ndarray, y_score: np.ndarray) -> float:
    """Compute exact trapezoidal ROC-AUC via rank sorting."""
    y_true = np.asarray(y_true, dtype=int)
    y_score = np.asarray(y_score, dtype=float)
    n_pos = int(np.sum(y_true == 1))
    n_neg = int(np.sum(y_true == 0))
    if n_pos == 0 or n_neg == 0:
        return 0.5
    order = np.argsort(-y_score, kind="mergesort")
    y_sorted = y_true[order]
    tp = np.cumsum(y_sorted == 1)
    fp = np.cumsum(y_sorted == 0)
    tpr = np.concatenate([[0.0], tp / n_pos])
    fpr = np.concatenate([[0.0], fp / n_neg])
    return float(np.trapezoid(tpr, fpr))


def compute_pr_auc(y_true: np.ndarray, y_score: np.ndarray) -> float:
    """Compute Average Precision (step-wise PR-AUC)."""
    y_true = np.asarray(y_true, dtype=int)
    y_score = np.asarray(y_score, dtype=float)
    n_pos = int(np.sum(y_true == 1))
    if n_pos == 0:
        return 0.0
    order = np.argsort(-y_score, kind="mergesort")
    y_sorted = y_true[order]
    tp = np.cumsum(y_sorted == 1)
    prec = tp / np.arange(1, len(y_sorted) + 1)
    return float(np.sum(prec * (y_sorted == 1)) / n_pos)


def compute_roc_pr_curves(y_true: np.ndarray, y_score: np.ndarray) -> Dict[str, List[float]]:
    """Return downsampled ROC and PR curve coordinates for clean plotting."""
    y_true = np.asarray(y_true, dtype=int)
    y_score = np.asarray(y_score, dtype=float)
    order = np.argsort(-y_score, kind="mergesort")
    y_sorted = y_true[order]
    n_pos = max(1, int(np.sum(y_true == 1)))
    n_neg = max(1, int(np.sum(y_true == 0)))
    tp = np.cumsum(y_sorted == 1)
    fp = np.cumsum(y_sorted == 0)
    tpr = np.concatenate([[0.0], tp / n_pos])
    fpr = np.concatenate([[0.0], fp / n_neg])
    prec = np.concatenate([[1.0], tp / np.arange(1, len(y_sorted) + 1)])
    rec = np.concatenate([[0.0], tp / n_pos])

    idx = np.unique(np.linspace(0, len(tpr) - 1, 80, dtype=int))
    return {
        "fpr": [round(float(v), 4) for v in fpr[idx]],
        "tpr": [round(float(v), 4) for v in tpr[idx]],
        "recall": [round(float(v), 4) for v in rec[idx]],
        "precision": [round(float(v), 4) for v in prec[idx]],
    }


def compute_classification_metrics(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    threshold: float = 0.50,
) -> Dict[str, Any]:
    """Compute ROC-AUC, PR-AUC, F1, Recall, Precision, Balanced Accuracy, and Brier Score."""
    y_true = np.asarray(y_true, dtype=int)
    y_prob = np.asarray(y_prob, dtype=float)
    y_pred = (y_prob >= threshold).astype(int)

    tp = int(np.sum((y_true == 1) & (y_pred == 1)))
    fp = int(np.sum((y_true == 0) & (y_pred == 1)))
    fn = int(np.sum((y_true == 1) & (y_pred == 0)))
    tn = int(np.sum((y_true == 0) & (y_pred == 0)))

    recall = tp / max(1, tp + fn)
    precision = tp / max(1, tp + fp)
    specificity = tn / max(1, tn + fp)
    f1 = 2.0 * precision * recall / max(1e-12, precision + recall)
    bal_acc = 0.5 * (recall + specificity)
    acc = (tp + tn) / max(1, len(y_true))
    brier = float(np.mean((y_prob - y_true) ** 2))

    return {
        "roc_auc": round(compute_roc_auc(y_true, y_prob), 4),
        "pr_auc": round(compute_pr_auc(y_true, y_prob), 4),
        "f1": round(float(f1), 4),
        "recall": round(float(recall), 4),
        "precision": round(float(precision), 4),
        "balanced_accuracy": round(float(bal_acc), 4),
        "accuracy": round(float(acc), 4),
        "brier_score": round(brier, 4),
        "confusion_matrix": {"tp": tp, "fp": fp, "fn": fn, "tn": tn},
    }


def stratified_train_test_split(
    y: np.ndarray,
    test_size: float = 0.20,
    seed: int = 42,
) -> Tuple[np.ndarray, np.ndarray]:
    """Deterministic stratified 80/20 split preserving class prevalence."""
    rng = np.random.default_rng(seed)
    pos_idx = np.where(y == 1)[0]
    neg_idx = np.where(y == 0)[0]
    rng.shuffle(pos_idx)
    rng.shuffle(neg_idx)
    n_pos_test = int(round(len(pos_idx) * test_size))
    n_neg_test = int(round(len(neg_idx) * test_size))
    test_idx = np.sort(np.concatenate([pos_idx[:n_pos_test], neg_idx[:n_neg_test]]))
    train_idx = np.sort(np.concatenate([pos_idx[n_pos_test:], neg_idx[n_neg_test:]]))
    return train_idx, test_idx


def stratified_kfold_indices(
    y: np.ndarray,
    n_splits: int = 10,
    seed: int = 42,
) -> List[Tuple[np.ndarray, np.ndarray]]:
    """Deterministic 10-Fold Stratified Cross-Validation index generator."""
    rng = np.random.default_rng(seed)
    pos_idx = np.where(y == 1)[0]
    neg_idx = np.where(y == 0)[0]
    rng.shuffle(pos_idx)
    rng.shuffle(neg_idx)
    pos_folds = np.array_split(pos_idx, n_splits)
    neg_folds = np.array_split(neg_idx, n_splits)

    folds: List[Tuple[np.ndarray, np.ndarray]] = []
    all_idx = np.arange(len(y))
    for k in range(n_splits):
        val_idx = np.sort(np.concatenate([pos_folds[k], neg_folds[k]]))
        tr_mask = np.ones(len(y), dtype=bool)
        tr_mask[val_idx] = False
        folds.append((all_idx[tr_mask], val_idx))
    return folds


def calibrate_optimal_f1_threshold(y_true: np.ndarray, oof_prob: np.ndarray) -> float:
    """Select F1-maximizing decision threshold strictly on development OOF probabilities."""
    best_t = 0.50
    best_f1 = -1.0
    for t in np.linspace(0.15, 0.85, 71):
        f1 = compute_classification_metrics(y_true, oof_prob, threshold=float(t))["f1"]
        if f1 > best_f1:
            best_f1 = f1
            best_t = float(t)
    return round(best_t, 2)


def compute_single_permutation_importance(
    model: Any,
    X_test: np.ndarray,
    y_test: np.ndarray,
    feature_names: List[str],
    n_repeats: int = 10,
    seed: int = 42,
) -> List[Dict[str, Any]]:
    """Measure Holdout ROC-AUC & PR-AUC drop when permuting each non-redundant raw parameter."""
    rng = np.random.default_rng(seed)
    base_prob = model.predict_proba(X_test)
    base_roc = compute_roc_auc(y_test, base_prob)
    base_pr = compute_pr_auc(y_test, base_prob)

    rows = []
    for j, name in enumerate(feature_names):
        roc_drops, pr_drops = [], []
        for _ in range(n_repeats):
            Xp = X_test.copy()
            Xp[:, j] = rng.permutation(Xp[:, j])
            p = model.predict_proba(Xp)
            roc_drops.append(base_roc - compute_roc_auc(y_test, p))
            pr_drops.append(base_pr - compute_pr_auc(y_test, p))
        rows.append(
            {
                "feature": name,
                "roc_auc_drop": round(float(np.mean(roc_drops)), 4),
                "roc_auc_drop_std": round(float(np.std(roc_drops)), 4),
                "pr_auc_drop": round(float(np.mean(pr_drops)), 4),
                "pr_auc_drop_std": round(float(np.std(pr_drops)), 4),
            }
        )
    rows.sort(key=lambda r: r["roc_auc_drop"], reverse=True)
    return rows


def compute_grouped_permutation_importance(
    model: Any,
    X_test: np.ndarray,
    y_test: np.ndarray,
    feature_names: List[str],
    subsystems: Dict[str, List[str]],
    n_repeats: int = 10,
    seed: int = 42,
) -> List[Dict[str, Any]]:
    """Jointly permute collinear physical subsystems to avoid importance splitting."""
    rng = np.random.default_rng(seed)
    base_prob = model.predict_proba(X_test)
    base_roc = compute_roc_auc(y_test, base_prob)
    base_pr = compute_pr_auc(y_test, base_prob)
    name_to_idx = {n: i for i, n in enumerate(feature_names)}

    rows = []
    for group_name, cols in subsystems.items():
        idxs = [name_to_idx[c] for c in cols if c in name_to_idx]
        roc_drops, pr_drops = [], []
        for _ in range(n_repeats):
            Xp = X_test.copy()
            perm = rng.permutation(len(Xp))
            for col_i in idxs:
                Xp[:, col_i] = Xp[perm, col_i]
            p = model.predict_proba(Xp)
            roc_drops.append(base_roc - compute_roc_auc(y_test, p))
            pr_drops.append(base_pr - compute_pr_auc(y_test, p))
        rows.append(
            {
                "subsystem": group_name,
                "n_features": len(idxs),
                "roc_auc_drop": round(float(np.mean(roc_drops)), 4),
                "roc_auc_drop_std": round(float(np.std(roc_drops)), 4),
                "pr_auc_drop": round(float(np.mean(pr_drops)), 4),
            }
        )
    rows.sort(key=lambda r: r["roc_auc_drop"], reverse=True)
    return rows


def analyze_disk_operating_windows(dedup_df: pd.DataFrame) -> Dict[str, List[Dict[str, Any]]]:
    """Compute empirical defect rate P(Y=1) across 20k-cycle grinding disk usage bands."""
    bins = [0, 20000, 40000, 60000, 80000, 100001]
    labels = ["0-20k", "20-40k", "40-60k", "60-80k", "80-100k"]
    out: Dict[str, List[Dict[str, Any]]] = {}
    for key, col in [
        ("CF2-B", "Use times of CF2-B grinding disc"),
        ("TFT-B", "Times of using TFT-B grinding disk"),
        ("CF2-A", "Use times of CF2-A grinding disc"),
        ("TFT-A", "Times of using TFT-A grinding disk"),
    ]:
        binned = pd.cut(dedup_df[col], bins=bins, labels=labels, include_lowest=True, right=False)
        band_list = []
        for lbl in labels:
            sub = dedup_df[binned == lbl]
            n = int(len(sub))
            defects = int(sub["Y"].sum()) if n > 0 else 0
            rate = round(float(defects / n * 100.0), 2) if n > 0 else 0.0
            band_list.append({"band": lbl, "n_cycles": n, "defect_count": defects, "defect_rate_pct": rate})
        out[key] = band_list
    return out
