"""Data audit checks for Cut.csv: duplicates, missing values, collinearity, and basic stats."""

from __future__ import annotations

from typing import Dict, Any, List
import numpy as np
import pandas as pd


CONSTANT_COLUMNS = ["TFT grinding times"]

EXACT_DUPLICATE_PAIR_MAP = {
    "CF2 Grinding speed": "TFT grinding speed",
    "Up Feeding knife pressure": "Downwind knife 1 pressure",
    "Down water knife 2 Pressure": "Downwind knife 4 pressure",
}


def run_cut_audit(raw_df: pd.DataFrame) -> Dict[str, Any]:
    """Audit raw Case 2 production cut dataset prior to modelling.

    Computes exact duplicate count, checks conflicting labels (identical X with
    different Y), and evaluates post-deduplication class balance, missingness,
    IQR outliers, point-biserial correlations, Cohen's d, and collinearity pairs.
    """
    raw_rows = int(len(raw_df))
    exact_duplicates = int(raw_df.duplicated().sum())
    dedup_df = raw_df.drop_duplicates().reset_index(drop=True)
    dedup_rows = int(len(dedup_df))

    missing_total = int(dedup_df.isna().sum().sum())
    feature_cols = [c for c in dedup_df.columns if c != "Y"]

    grp_y = dedup_df.groupby(feature_cols)["Y"].nunique()
    conflicting_label_groups = int((grp_y > 1).sum())

    y_vals = dedup_df["Y"].to_numpy(dtype=int)
    pos_count = int(np.sum(y_vals == 1))
    neg_count = int(np.sum(y_vals == 0))
    pos_rate_pct = round(float(pos_count / dedup_rows * 100.0), 2)

    constant_cols: List[str] = []
    feature_stats: List[Dict[str, Any]] = []
    y_float = y_vals.astype(float)
    y_pos_mask = y_vals == 1
    y_neg_mask = y_vals == 0

    for col in feature_cols:
        s = dedup_df[col].to_numpy(dtype=float)
        nuniq = int(dedup_df[col].nunique())
        if nuniq <= 1:
            constant_cols.append(col)
        q1, med, q3 = np.percentile(s, [25, 50, 75])
        iqr = q3 - q1
        iqr_outliers = int(np.sum((s < q1 - 1.5 * iqr) | (s > q3 + 1.5 * iqr))) if iqr > 0 else 0

        if np.std(s) > 1e-12:
            r_y = float(np.corrcoef(s, y_float)[0, 1])
            s_pos = s[y_pos_mask]
            s_neg = s[y_neg_mask]
            pooled_var = (
                ((len(s_pos) - 1) * np.var(s_pos, ddof=1) + (len(s_neg) - 1) * np.var(s_neg, ddof=1))
                / max(1, len(s_pos) + len(s_neg) - 2)
            )
            cohen_d = float((np.mean(s_pos) - np.mean(s_neg)) / np.sqrt(max(1e-12, pooled_var)))
        else:
            r_y = 0.0
            cohen_d = 0.0

        feature_stats.append(
            {
                "feature": col,
                "n_unique": nuniq,
                "min": round(float(np.min(s)), 4),
                "median": round(float(med), 4),
                "max": round(float(np.max(s)), 4),
                "mean": round(float(np.mean(s)), 4),
                "std": round(float(np.std(s)), 4),
                "iqr_outliers": iqr_outliers,
                "r_Y": round(r_y, 4),
                "abs_r_Y": round(abs(r_y), 4),
                "cohen_d": round(cohen_d, 4),
            }
        )

    # Identify exact duplicate (|r| >= 0.9999) and high collinearity (|r| > 0.85) pairs
    non_const = [c for c in feature_cols if c not in constant_cols]
    corr_mat = dedup_df[non_const].corr()
    exact_collinear_pairs: List[Dict[str, Any]] = []
    high_collinear_pairs: List[Dict[str, Any]] = []
    for i in range(len(non_const)):
        for j in range(i + 1, len(non_const)):
            val = float(corr_mat.iloc[i, j])
            if abs(val) >= 0.9999:
                exact_collinear_pairs.append(
                    {"feature_a": non_const[i], "feature_b": non_const[j], "r": round(val, 4)}
                )
            elif abs(val) > 0.85:
                high_collinear_pairs.append(
                    {"feature_a": non_const[i], "feature_b": non_const[j], "r": round(val, 4)}
                )

    return {
        "raw_rows": raw_rows,
        "raw_cols": int(raw_df.shape[1]),
        "exact_duplicates_removed": exact_duplicates,
        "duplicate_rate_pct": round(float(exact_duplicates / raw_rows * 100.0), 2),
        "deduplicated_rows": dedup_rows,
        "missing_total": missing_total,
        "conflicting_label_groups": conflicting_label_groups,
        "class_balance": {
            "normal_0": neg_count,
            "defect_1": pos_count,
            "normal_pct": round(float(neg_count / dedup_rows * 100.0), 2),
            "defect_pct": pos_rate_pct,
            "imbalance_ratio": round(float(neg_count / max(1, pos_count)), 2),
        },
        "constant_columns": constant_cols,
        "exact_collinear_pairs": exact_collinear_pairs,
        "high_collinear_pairs": high_collinear_pairs,
        "feature_stats": sorted(feature_stats, key=lambda x: x["abs_r_Y"], reverse=True),
    }
