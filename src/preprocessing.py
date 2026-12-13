"""Feature selection, optional engineered features, and fold-safe standardization."""

from __future__ import annotations

from typing import List, Dict
import numpy as np
import pandas as pd


DROPPED_CONSTANT_AND_EXACT_DUP_COLS = [
    "TFT grinding times",
    "CF2 Grinding speed",
    "Up Feeding knife pressure",
    "Down water knife 2 Pressure",
]

NON_REDUNDANT_RAW_FEATURES = [
    "TFT grinding pressure",
    "TFT grinding speed",
    "TFT grinding length compensation value",
    "CF2 grinding pressure",
    "CF2 grinding press-in volume",
    "CF2 grinding length compensation value",
    "Wind blade 3 pressure",
    "Wind blade 4 pressure",
    "Downwind knife 1 pressure",
    "Downwind knife 4 pressure",
    "Inlet wind blade pressure",
    "Inlet downwind knife pressure",
    "Times of using TFT-A grinding disk",
    "Times of using TFT-B grinding disk",
    "Use times of CF2-A grinding disc",
    "Use times of CF2-B grinding disc",
    "Vacuum the arm after grinding",
    "Upper water knife 2 Pressure",
    "Down Feeding knife pressure",
]

DOMAIN_ENGINEERED_FEATURES = [
    "Max_Disk_Usage",
    "B_Side_Total_Usage",
    "A_B_Disk_Imbalance",
    "Total_Knife_Cleaning_Pressure",
    "Wear_Pressure_Stress",
]

PROCESS_SUBSYSTEMS: Dict[str, List[str]] = {
    "B-Side Grinding Disk Wear (TFT-B, CF2-B)": [
        "Times of using TFT-B grinding disk",
        "Use times of CF2-B grinding disc",
    ],
    "A-Side Grinding Disk Wear (TFT-A, CF2-A)": [
        "Times of using TFT-A grinding disk",
        "Use times of CF2-A grinding disc",
    ],
    "Air/Water/Feeding Knife Cleaning Pressures (8 vars)": [
        "Wind blade 3 pressure",
        "Wind blade 4 pressure",
        "Downwind knife 1 pressure",
        "Downwind knife 4 pressure",
        "Inlet wind blade pressure",
        "Inlet downwind knife pressure",
        "Upper water knife 2 Pressure",
        "Down Feeding knife pressure",
    ],
    "Grinding Pressure & Length Comp (5 vars)": [
        "TFT grinding pressure",
        "TFT grinding length compensation value",
        "CF2 grinding pressure",
        "CF2 grinding press-in volume",
        "CF2 grinding length compensation value",
    ],
    "Post-Grinding Arm Vacuum (1 var)": [
        "Vacuum the arm after grinding",
    ],
    "Grinding Wheel Speed (1 var)": [
        "TFT grinding speed",
    ],
}


def build_feature_frame(dedup_df: pd.DataFrame, include_domain_features: bool = False) -> pd.DataFrame:
    """Return 19 non-redundant raw features, optionally augmented with 5 physics-domain features."""
    df = dedup_df[NON_REDUNDANT_RAW_FEATURES].copy()
    if include_domain_features:
        disk_cols = [
            "Times of using TFT-A grinding disk",
            "Times of using TFT-B grinding disk",
            "Use times of CF2-A grinding disc",
            "Use times of CF2-B grinding disc",
        ]
        df["Max_Disk_Usage"] = df[disk_cols].max(axis=1)
        df["B_Side_Total_Usage"] = (
            df["Times of using TFT-B grinding disk"] + df["Use times of CF2-B grinding disc"]
        )
        df["A_B_Disk_Imbalance"] = (
            (df["Times of using TFT-B grinding disk"] - df["Times of using TFT-A grinding disk"]).abs()
            + (df["Use times of CF2-B grinding disc"] - df["Use times of CF2-A grinding disc"]).abs()
        )
        knife_cols = [
            "Wind blade 3 pressure",
            "Wind blade 4 pressure",
            "Downwind knife 1 pressure",
            "Downwind knife 4 pressure",
            "Inlet wind blade pressure",
            "Inlet downwind knife pressure",
            "Upper water knife 2 Pressure",
            "Down Feeding knife pressure",
        ]
        df["Total_Knife_Cleaning_Pressure"] = df[knife_cols].sum(axis=1)
        df["Wear_Pressure_Stress"] = (
            df["TFT grinding pressure"] + df["CF2 grinding pressure"]
        ) * df["B_Side_Total_Usage"]
    return df


class LeakFreeScaler:
    """Fits per-feature medians and Z-score statistics strictly on the training fold."""

    def __init__(self, include_domain_features: bool = False) -> None:
        self.include_domain_features = include_domain_features
        self.feature_names_: List[str] = []
        self.medians_: np.ndarray = np.array([])
        self.means_: np.ndarray = np.array([])
        self.stds_: np.ndarray = np.array([])

    def fit_transform(self, train_df: pd.DataFrame) -> np.ndarray:
        feat_df = build_feature_frame(train_df, include_domain_features=self.include_domain_features)
        self.feature_names_ = feat_df.columns.tolist()
        X = feat_df.to_numpy(dtype=np.float64)
        self.medians_ = np.nanmedian(X, axis=0)
        nan_mask = np.isnan(X)
        if np.any(nan_mask):
            X[nan_mask] = np.take(self.medians_, np.where(nan_mask)[1])
        self.means_ = np.mean(X, axis=0)
        self.stds_ = np.std(X, axis=0)
        self.stds_ = np.where(self.stds_ < 1e-8, 1.0, self.stds_)
        return (X - self.means_) / self.stds_

    def transform(self, df: pd.DataFrame) -> np.ndarray:
        feat_df = build_feature_frame(df, include_domain_features=self.include_domain_features)
        X = feat_df.to_numpy(dtype=np.float64)
        nan_mask = np.isnan(X)
        if np.any(nan_mask):
            X[nan_mask] = np.take(self.medians_, np.where(nan_mask)[1])
        return (X - self.means_) / self.stds_
