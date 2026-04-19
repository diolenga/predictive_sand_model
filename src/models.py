"""
Layer 1 (sand onset classification) and Layer 2 (sand rate regression) models.

Layer 1: XGBoost classifier — outputs sand onset probability.
Layer 2: LightGBM regressor — outputs sand rate in kg/day.
"""

import joblib
import numpy as np
import pandas as pd
from pathlib import Path
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    classification_report, roc_auc_score,
    mean_absolute_error, root_mean_squared_error, r2_score,
)
from sklearn.preprocessing import RobustScaler
from xgboost import XGBClassifier
from lightgbm import LGBMRegressor

from .features import FEATURE_COLS

MODELS_DIR = Path(__file__).parent.parent / "models"
MODELS_DIR.mkdir(exist_ok=True)


class SandOnsetClassifier:
    """XGBoost binary classifier for sand production onset (Layer 1)."""

    def __init__(self):
        self.model = XGBClassifier(
            n_estimators=400,
            max_depth=6,
            learning_rate=0.05,
            subsample=0.8,
            colsample_bytree=0.8,
            scale_pos_weight=2,   # handle slight class imbalance
            eval_metric='auc',
            random_state=42,
            n_jobs=-1,
        )
        self.scaler = RobustScaler()
        self.feature_cols = FEATURE_COLS
        self.threshold = 0.5

    def fit(self, df: pd.DataFrame, y: pd.Series, verbose: bool = True):
        X = df[self.feature_cols].values
        X_scaled = self.scaler.fit_transform(X)
        X_tr, X_val, y_tr, y_val = train_test_split(
            X_scaled, y, test_size=0.2, stratify=y, random_state=42
        )
        self.model.fit(
            X_tr, y_tr,
            eval_set=[(X_val, y_val)],
            verbose=50 if verbose else False,
        )
        # Optimise threshold on validation set
        probs = self.model.predict_proba(X_val)[:, 1]
        best_f1, best_t = 0.0, 0.5
        for t in np.arange(0.2, 0.8, 0.05):
            from sklearn.metrics import f1_score
            f1 = f1_score(y_val, probs >= t)
            if f1 > best_f1:
                best_f1, best_t = f1, t
        self.threshold = best_t
        if verbose:
            print(f"\n[Layer 1] Optimal threshold: {best_t:.2f}  Val AUC: {roc_auc_score(y_val, probs):.4f}")
            print(classification_report(y_val, probs >= best_t, target_names=['No Sand', 'Sand']))

    def predict_proba(self, df: pd.DataFrame) -> np.ndarray:
        X = df[self.feature_cols].values
        X_scaled = self.scaler.transform(X)
        return self.model.predict_proba(X_scaled)[:, 1]

    def predict(self, df: pd.DataFrame) -> np.ndarray:
        return (self.predict_proba(df) >= self.threshold).astype(int)

    def feature_importances(self) -> pd.Series:
        return pd.Series(
            self.model.feature_importances_,
            index=self.feature_cols,
        ).sort_values(ascending=False)

    def save(self, path: Path = None):
        path = path or MODELS_DIR / "layer1_onset.joblib"
        joblib.dump(self, path)

    @classmethod
    def load(cls, path: Path = None):
        path = path or MODELS_DIR / "layer1_onset.joblib"
        return joblib.load(path)


class SandRateRegressor:
    """LightGBM regressor for sand rate prediction in kg/day (Layer 2)."""

    def __init__(self):
        self.model = LGBMRegressor(
            n_estimators=500,
            max_depth=7,
            learning_rate=0.04,
            num_leaves=63,
            subsample=0.8,
            colsample_bytree=0.8,
            reg_alpha=0.1,
            reg_lambda=0.1,
            random_state=42,
            n_jobs=-1,
            verbose=-1,
        )
        self.scaler = RobustScaler()
        self.feature_cols = FEATURE_COLS
        self._log_target = True  # train on log(1 + sand_rate) for stability

    def fit(self, df: pd.DataFrame, y: pd.Series, verbose: bool = True):
        # Only train on rows where sand is actually produced
        mask = y > 0.01
        X_all = df[self.feature_cols].values
        X_scaled = self.scaler.fit_transform(X_all)

        X_tr_full = X_scaled[mask]
        y_tr = np.log1p(y[mask]) if self._log_target else y[mask]

        X_tr, X_val, y_tr_s, y_val_s = train_test_split(
            X_tr_full, y_tr, test_size=0.2, random_state=42
        )
        self.model.fit(
            X_tr, y_tr_s,
            eval_set=[(X_val, y_val_s)],
            callbacks=[],
        )
        if verbose:
            preds = self.predict(df[mask])
            mae = mean_absolute_error(y[mask], preds)
            rmse = root_mean_squared_error(y[mask], preds)
            r2 = r2_score(y[mask], preds)
            print(f"\n[Layer 2] Sand rate — MAE: {mae:.3f} kg/day  RMSE: {rmse:.3f}  R²: {r2:.4f}")

    def predict(self, df: pd.DataFrame) -> np.ndarray:
        X = df[self.feature_cols].values
        X_scaled = self.scaler.transform(X)
        raw = self.model.predict(X_scaled)
        return np.expm1(raw).clip(min=0.0) if self._log_target else raw.clip(min=0.0)

    def feature_importances(self) -> pd.Series:
        return pd.Series(
            self.model.feature_importances_,
            index=self.feature_cols,
        ).sort_values(ascending=False)

    def save(self, path: Path = None):
        path = path or MODELS_DIR / "layer2_rate.joblib"
        joblib.dump(self, path)

    @classmethod
    def load(cls, path: Path = None):
        path = path or MODELS_DIR / "layer2_rate.joblib"
        return joblib.load(path)
