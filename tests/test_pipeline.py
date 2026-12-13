"""Basic unit tests for the Case 2 pipeline (audit, scaling, splitting, and models)."""

from __future__ import annotations

import os
import unittest
import numpy as np
import pandas as pd

from src.data_audit import run_cut_audit
from src.preprocessing import LeakFreeScaler, build_feature_frame, PROCESS_SUBSYSTEMS, NON_REDUNDANT_RAW_FEATURES
from src.models import L2LogisticRegression, HistGBDTClassifier
from src.evaluation import (
    compute_roc_auc,
    compute_pr_auc,
    stratified_train_test_split,
    stratified_kfold_indices,
)


class TestCase2CutPipeline(unittest.TestCase):
    def test_cut_csv_audit_and_deduplication(self) -> None:
        csv_path = os.path.join(os.path.dirname(__file__), "..", "data", "Cut.csv")
        if not os.path.exists(csv_path):
            self.skipTest("Local Cut.csv not present")
        raw_df = pd.read_csv(csv_path)
        audit = run_cut_audit(raw_df)
        self.assertEqual(audit["raw_rows"], 2798)
        self.assertEqual(audit["exact_duplicates_removed"], 242)
        self.assertEqual(audit["deduplicated_rows"], 2556)
        self.assertEqual(audit["class_balance"]["normal_0"] + audit["class_balance"]["defect_1"], 2556)
        self.assertIn("TFT grinding times", audit["constant_columns"])
        self.assertEqual(len(audit["exact_collinear_pairs"]), 3)

    def test_collinearity_pruning_and_subsystem_partition(self) -> None:
        csv_path = os.path.join(os.path.dirname(__file__), "..", "data", "Cut.csv")
        if not os.path.exists(csv_path):
            self.skipTest("Local Cut.csv not present")
        dedup_df = pd.read_csv(csv_path).drop_duplicates().reset_index(drop=True)
        raw19 = build_feature_frame(dedup_df, include_domain_features=False)
        dom24 = build_feature_frame(dedup_df, include_domain_features=True)
        self.assertEqual(raw19.shape[1], 19)
        self.assertEqual(dom24.shape[1], 24)
        covered = [c for cols in PROCESS_SUBSYSTEMS.values() for c in cols]
        self.assertEqual(set(covered), set(raw19.columns))

    def test_leak_free_scaler_train_only_fit(self) -> None:
        tr = pd.DataFrame(np.ones((20, len(NON_REDUNDANT_RAW_FEATURES))), columns=NON_REDUNDANT_RAW_FEATURES)
        va = pd.DataFrame(np.full((10, len(NON_REDUNDANT_RAW_FEATURES)), 500.0), columns=NON_REDUNDANT_RAW_FEATURES)
        scaler = LeakFreeScaler(include_domain_features=False)
        scaler.fit_transform(tr)
        self.assertTrue(np.allclose(scaler.means_, 1.0))
        X_va = scaler.transform(va)
        self.assertTrue(np.all(X_va > 100.0))

    def test_stratified_split_and_kfold_coverage(self) -> None:
        y = np.array([0] * 1857 + [1] * 699)
        tr_idx, te_idx = stratified_train_test_split(y, test_size=0.20, seed=42)
        self.assertEqual(len(set(tr_idx) & set(te_idx)), 0)
        self.assertEqual(len(tr_idx) + len(te_idx), len(y))
        folds = stratified_kfold_indices(y[tr_idx], n_splits=10, seed=42)
        val_union = np.concatenate([va for _, va in folds])
        self.assertEqual(len(val_union), len(tr_idx))
        self.assertEqual(len(np.unique(val_union)), len(tr_idx))

    def test_models_and_auc_metrics_determinism(self) -> None:
        rng = np.random.default_rng(42)
        X = rng.normal(size=(300, 6))
        y = ((X[:, 0] ** 2 + X[:, 1] > 1.2) & (X[:, 2] > -0.5)).astype(int)
        m1 = L2LogisticRegression().fit(X[:220], y[:220])
        m2 = HistGBDTClassifier(n_estimators=40, max_depth=4, seed=42).fit(X[:220], y[:220])
        roc1 = compute_roc_auc(y[220:], m1.predict_proba(X[220:]))
        roc2 = compute_roc_auc(y[220:], m2.predict_proba(X[220:]))
        self.assertGreater(roc2, roc1)
        self.assertGreater(compute_pr_auc(y[220:], m2.predict_proba(X[220:])), 0.70)


if __name__ == "__main__":
    unittest.main()
