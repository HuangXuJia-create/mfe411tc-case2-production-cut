"""Main script to run the MFE411TC Case 2 (Production Cut) analysis pipeline."""

from __future__ import annotations

import argparse
import json
import os
import numpy as np
import pandas as pd

from src.data_audit import run_cut_audit
from src.preprocessing import LeakFreeScaler, PROCESS_SUBSYSTEMS
from src.models import (
    L2LogisticRegression,
    CARTDecisionTreeClassifier,
    RandomForestClassifier,
    HistGBDTClassifier,
)
from src.evaluation import (
    compute_classification_metrics,
    compute_roc_pr_curves,
    stratified_train_test_split,
    stratified_kfold_indices,
    calibrate_optimal_f1_threshold,
    compute_single_permutation_importance,
    compute_grouped_permutation_importance,
    analyze_disk_operating_windows,
)
from src.charts import (
    generate_fig1_audit_and_correlations,
    generate_fig2_model_cv_and_curves,
    generate_fig3_key_factor_attribution,
    generate_fig4_window_and_robustness,
)


def _eval_suite(
    df_sub: pd.DataFrame,
    include_domain_features: bool,
    seed: int = 42,
) -> dict:
    y_all = df_sub["Y"].to_numpy(dtype=int)
    dev_idx, ho_idx = stratified_train_test_split(y_all, test_size=0.20, seed=seed)
    dev_df = df_sub.iloc[dev_idx].reset_index(drop=True)
    ho_df = df_sub.iloc[ho_idx].reset_index(drop=True)
    y_dev = dev_df["Y"].to_numpy(dtype=int)
    y_ho = ho_df["Y"].to_numpy(dtype=int)
    folds = stratified_kfold_indices(y_dev, n_splits=10, seed=seed)

    pos_w = float(np.sum(y_dev == 0) / max(1, np.sum(y_dev == 1)))
    factories = {
        "L2_Logistic": lambda: L2LogisticRegression(l2_reg=5.0, max_iter=40),
        "Decision_Tree": lambda: CARTDecisionTreeClassifier(max_depth=6, min_samples_leaf=15, seed=seed),
        "Random_Forest": lambda: RandomForestClassifier(n_estimators=40, max_depth=8, min_samples_leaf=8, seed=seed),
        "HistGBDT": lambda: HistGBDTClassifier(
            n_estimators=80, learning_rate=0.08, max_depth=4, min_samples_leaf=12, l2_reg=1.5, pos_weight=pos_w, seed=seed
        ),
    }

    out_models = {}
    curves = {}
    best_model = None
    best_scaler = None
    best_X_ho = None

    for name, factory in factories.items():
        oof_prob = np.zeros(len(dev_df), dtype=float)
        fold_rocs, fold_prs, fold_f1s = [], [], []
        for tr_i, va_i in folds:
            scaler = LeakFreeScaler(include_domain_features=include_domain_features)
            X_tr = scaler.fit_transform(dev_df.iloc[tr_i])
            X_va = scaler.transform(dev_df.iloc[va_i])
            mdl = factory().fit(X_tr, y_dev[tr_i])
            p_va = mdl.predict_proba(X_va)
            oof_prob[va_i] = p_va
            m = compute_classification_metrics(y_dev[va_i], p_va, threshold=0.50)
            fold_rocs.append(m["roc_auc"])
            fold_prs.append(m["pr_auc"])
            fold_f1s.append(m["f1"])

        opt_t = calibrate_optimal_f1_threshold(y_dev, oof_prob)
        full_scaler = LeakFreeScaler(include_domain_features=include_domain_features)
        X_dev = full_scaler.fit_transform(dev_df)
        X_ho = full_scaler.transform(ho_df)
        full_mdl = factory().fit(X_dev, y_dev)
        p_ho = full_mdl.predict_proba(X_ho)

        ho_default = compute_classification_metrics(y_ho, p_ho, threshold=0.50)
        ho_opt = compute_classification_metrics(y_ho, p_ho, threshold=opt_t)
        curves[name] = compute_roc_pr_curves(y_ho, p_ho)

        entry = {
            "cv_roc_auc_mean": round(float(np.mean(fold_rocs)), 4),
            "cv_roc_auc_std": round(float(np.std(fold_rocs)), 4),
            "cv_pr_auc_mean": round(float(np.mean(fold_prs)), 4),
            "cv_pr_auc_std": round(float(np.std(fold_prs)), 4),
            "cv_f1_mean": round(float(np.mean(fold_f1s)), 4),
            "oof_optimal_threshold": opt_t,
            "holdout": ho_default,
            "holdout_calibrated": ho_opt,
        }
        if name == "L2_Logistic":
            odds = np.exp(np.clip(full_mdl.coef_, -10.0, 10.0))
            entry["standardized_odds_ratios"] = {
                fn: round(float(od), 4) for fn, od in zip(full_scaler.feature_names_, odds)
            }
        out_models[name] = entry

        if name == "HistGBDT":
            best_model = full_mdl
            best_scaler = full_scaler
            best_X_ho = X_ho

    return {
        "dev_rows": int(len(dev_df)),
        "holdout_rows": int(len(ho_df)),
        "models": out_models,
        "curves": curves,
        "hist_model": best_model,
        "hist_scaler": best_scaler,
        "X_ho": best_X_ho,
        "y_ho": y_ho,
        "ho_df": ho_df,
    }


def run_all(data_csv: str | None = None, seed: int = 42) -> dict:
    root_dir = os.path.dirname(os.path.abspath(__file__))
    if data_csv is None:
        data_csv = os.path.join(root_dir, "data", "Cut.csv")

    raw_df = pd.read_csv(data_csv)
    audit = run_cut_audit(raw_df)
    dedup_df = raw_df.drop_duplicates().reset_index(drop=True)

    # 1. Baseline comparison on the 19 non-redundant raw features
    raw19_res = _eval_suite(dedup_df, include_domain_features=False, seed=seed)

    # 2. Check if adding 5 engineered process features improves CV/holdout
    dom24_res = _eval_suite(dedup_df, include_domain_features=True, seed=seed)

    # 3. Leakage check: run the same CV on raw rows before deduplication (2,798 rows)
    raw_leak_res = _eval_suite(raw_df, include_domain_features=False, seed=seed)
    leakage_audit = {
        "raw_with_dups_rows": int(len(raw_df)),
        "raw_with_dups_cv_roc_auc": raw_leak_res["models"]["HistGBDT"]["cv_roc_auc_mean"],
        "raw_with_dups_ho_roc_auc": raw_leak_res["models"]["HistGBDT"]["holdout"]["roc_auc"],
        "clean_dedup_rows": int(len(dedup_df)),
        "clean_dedup_cv_roc_auc": raw19_res["models"]["HistGBDT"]["cv_roc_auc_mean"],
        "clean_dedup_ho_roc_auc": raw19_res["models"]["HistGBDT"]["holdout"]["roc_auc"],
    }

    # 4. Feature importance on the 19 non-redundant process features
    single_imp = compute_single_permutation_importance(
        raw19_res["hist_model"],
        raw19_res["X_ho"],
        raw19_res["y_ho"],
        raw19_res["hist_scaler"].feature_names_,
        n_repeats=10,
        seed=seed,
    )
    group_imp = compute_grouped_permutation_importance(
        raw19_res["hist_model"],
        raw19_res["X_ho"],
        raw19_res["y_ho"],
        raw19_res["hist_scaler"].feature_names_,
        PROCESS_SUBSYSTEMS,
        n_repeats=10,
        seed=seed,
    )

    # Cross-method consensus table
    stat_lookup = {s["feature"]: s for s in audit["feature_stats"]}
    lr_odds = raw19_res["models"]["L2_Logistic"]["standardized_odds_ratios"]
    consensus_table = []
    for item in single_imp[:10]:
        f = item["feature"]
        st = stat_lookup[f]
        consensus_table.append(
            {
                "feature": f,
                "histgbdt_roc_drop": item["roc_auc_drop"],
                "histgbdt_pr_drop": item["pr_auc_drop"],
                "univariate_r_Y": st["r_Y"],
                "cohen_d": st["cohen_d"],
                "lr_std_odds_ratio": lr_odds.get(f, 1.0),
            }
        )

    # 5. Operating window defect rates across grinding disk usage bands
    operating_windows = analyze_disk_operating_windows(dedup_df)

    # 6. Sensor noise stress tests on Holdout (0%, 2%, 5%, 10% Gaussian drift)
    rng = np.random.default_rng(seed)
    X_ho = raw19_res["X_ho"]
    y_ho = raw19_res["y_ho"]
    hist_mdl = raw19_res["hist_model"]
    robustness = []
    for noise_sd, lbl in [(0.0, "Clean (0%)"), (0.02, "2% Drift"), (0.05, "5% Drift"), (0.10, "10% Drift")]:
        X_pert = X_ho.copy() if noise_sd == 0.0 else X_ho + rng.normal(0.0, noise_sd, size=X_ho.shape)
        m = compute_classification_metrics(y_ho, hist_mdl.predict_proba(X_pert), threshold=0.50)
        robustness.append({"noise_label": lbl, "roc_auc": m["roc_auc"], "pr_auc": m["pr_auc"], "f1": m["f1"]})

    # 7. Save summary charts for the report
    fig_dir = os.path.join(root_dir, "outputs", "figures")
    os.makedirs(fig_dir, exist_ok=True)
    f1 = os.path.join(fig_dir, "fig1_audit_and_collinearity.png")
    f2 = os.path.join(fig_dir, "fig2_model_cv_and_curves.png")
    f3 = os.path.join(fig_dir, "fig3_key_factor_attribution.png")
    f4 = os.path.join(fig_dir, "fig4_process_window_and_robustness.png")
    generate_fig1_audit_and_correlations(audit, f1)
    generate_fig2_model_cv_and_curves(raw19_res["models"], raw19_res["curves"], f2)
    generate_fig3_key_factor_attribution(single_imp, group_imp, f3)
    generate_fig4_window_and_robustness(operating_windows, leakage_audit, robustness, f4)

    summary = {
        "audit": audit,
        "split_info": {
            "dev_rows": raw19_res["dev_rows"],
            "holdout_rows": raw19_res["holdout_rows"],
            "n_non_redundant_raw_features": len(raw19_res["hist_scaler"].feature_names_),
            "n_domain_augmented_features": len(dom24_res["hist_scaler"].feature_names_),
            "cv_folds": 10,
        },
        "models_raw19": raw19_res["models"],
        "models_domain24": dom24_res["models"],
        "leakage_audit": leakage_audit,
        "single_permutation_importance": single_imp,
        "grouped_subsystem_importance": group_imp,
        "key_factor_consensus_top10": consensus_table,
        "operating_windows": operating_windows,
        "robustness": robustness,
        "artifacts": {
            "figures": [os.path.relpath(p, root_dir) for p in [f1, f2, f3, f4]],
        },
    }

    summary_path = os.path.join(root_dir, "outputs", "metrics_summary.json")
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run MFE411TC Case 2 Production Cut Pipeline")
    parser.add_argument("--data", type=str, default=None, help="Path to Cut.csv")
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    args = parser.parse_args()
    res = run_all(data_csv=args.data, seed=args.seed)
    print("Models (19 Non-Redundant Raw):", json.dumps(res["models_raw19"], indent=2))
    print("Top-5 Key Factors:", json.dumps(res["key_factor_consensus_top10"][:5], indent=2))
    print("Grouped Subsystems:", json.dumps(res["grouped_subsystem_importance"], indent=2))
