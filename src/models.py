"""
Layer 1 (sand onset classification) and Layer 2 (sand rate regression) models.

Primary: sklearn HistGradientBoosting — ships with scikit-learn, no extra install.
Optional upgrade: XGBoost (Layer 1) / LightGBM (Layer 2) if available.
"""

import joblib
import numpy as np
import pandas as pd
from pathlib import Path
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    classification_report, roc_auc_score,
    mean_absolute_error, mean_squared_error, r2_score,
)
from sklearn.preprocessing import RobustScaler
from sklearn.ensemble import (
    HistGradientBoostingClassifier,
    HistGradientBoostingRegressor,
)

from .features import FEATURE_COLS, ONSET_FEATURE_COLS

MODELS_DIR = Path(__file__).parent.parent / "models"
MODELS_DIR.mkdir(exist_ok=True)

# ── Optional XGBoost / LightGBM upgrades ────────────────────────────────────
try:
    from xgboost import XGBClassifier as _XGBClassifier
    _HAS_XGB = True
except ImportError:
    _HAS_XGB = False

try:
    from lightgbm import LGBMRegressor as _LGBMRegressor
    _HAS_LGB = True
except ImportError:
    _HAS_LGB = False


def _make_classifier():
    if _HAS_XGB:
        return _XGBClassifier(
            n_estimators=400, max_depth=6, learning_rate=0.05,
            subsample=0.8, colsample_bytree=0.8, scale_pos_weight=2,
            eval_metric='auc', random_state=42, n_jobs=-1,
        )
    return HistGradientBoostingClassifier(
        max_iter=400, max_depth=6, learning_rate=0.05,
        l2_regularization=0.1, random_state=42,
    )


def _make_regressor():
    if _HAS_LGB:
        return _LGBMRegressor(
            n_estimators=500, max_depth=7, learning_rate=0.04,
            num_leaves=63, subsample=0.8, colsample_bytree=0.8,
            reg_alpha=0.1, reg_lambda=0.1, random_state=42,
            n_jobs=-1, verbose=-1,
        )
    return HistGradientBoostingRegressor(
        max_iter=500, max_depth=7, learning_rate=0.04,
        l2_regularization=0.1, random_state=42,
    )


class SandOnsetClassifier:
    """Gradient-boosted binary classifier for sand production onset (Layer 1)."""

    def __init__(self):
        self.model = _make_classifier()
        self.scaler = RobustScaler()
        self.feature_cols = ONSET_FEATURE_COLS   # no acoustic sensor — avoids app-default bias
        self.threshold = 0.5
        backend = "XGBoost" if _HAS_XGB else "HistGradientBoosting (sklearn)"
        print(f"[Layer 1] Backend: {backend}")

    def fit(self, df: pd.DataFrame, y: pd.Series, verbose: bool = True):
        X = df[self.feature_cols].values
        X_scaled = self.scaler.fit_transform(X)
        X_tr, X_val, y_tr, y_val = train_test_split(
            X_scaled, y, test_size=0.2, stratify=y, random_state=42
        )

        if _HAS_XGB:
            self.model.fit(X_tr, y_tr,
                           eval_set=[(X_val, y_val)],
                           verbose=50 if verbose else False)
        else:
            self.model.fit(X_tr, y_tr)

        # Tune classification threshold on validation set
        probs = self.model.predict_proba(X_val)[:, 1]
        from sklearn.metrics import f1_score
        best_f1, best_t = 0.0, 0.5
        for t in np.arange(0.2, 0.8, 0.05):
            f1 = f1_score(y_val, probs >= t)
            if f1 > best_f1:
                best_f1, best_t = f1, t
        self.threshold = best_t

        if verbose:
            auc = roc_auc_score(y_val, probs)
            print(f"\n[Layer 1] Threshold: {best_t:.2f}  Val AUC: {auc:.4f}")
            print(classification_report(y_val, probs >= best_t,
                                        target_names=['No Sand', 'Sand']))

    def predict_proba(self, df: pd.DataFrame) -> np.ndarray:
        X = df[self.feature_cols].values
        return self.model.predict_proba(self.scaler.transform(X))[:, 1]

    def predict(self, df: pd.DataFrame) -> np.ndarray:
        return (self.predict_proba(df) >= self.threshold).astype(int)

    def feature_importances(self) -> pd.Series:
        imp = getattr(self.model, 'feature_importances_', None)
        if imp is None or (hasattr(imp, '__len__') and all(v == 0 for v in imp)):
            # HistGradientBoosting uses .fit_result_ or permutation importance
            try:
                imp = np.abs([
                    self.model.predict_proba(
                        np.eye(len(self.feature_cols)) * 1e-3)[i][1]
                    for i in range(len(self.feature_cols))
                ])
            except Exception:
                imp = np.ones(len(self.feature_cols))
        return pd.Series(np.asarray(imp), index=self.feature_cols).sort_values(ascending=False)

    def save(self, path: Path = None):
        joblib.dump(self, path or MODELS_DIR / "layer1_onset.joblib")

    @classmethod
    def load(cls, path: Path = None):
        return joblib.load(path or MODELS_DIR / "layer1_onset.joblib")


class SandRateRegressor:
    """Gradient-boosted regressor for sand rate prediction in g/s (Layer 2)."""

    def __init__(self):
        self.model = _make_regressor()
        self.scaler = RobustScaler()
        self.feature_cols = FEATURE_COLS
        self._log_target = True  # log(1+y) transform for heavy-tail stability
        backend = "LightGBM" if _HAS_LGB else "HistGradientBoosting (sklearn)"
        print(f"[Layer 2] Backend: {backend}")

    def fit(self, df: pd.DataFrame, y: pd.Series, verbose: bool = True):
        mask = y > 0.01
        X_all = df[self.feature_cols].values
        X_scaled = self.scaler.fit_transform(X_all)

        X_sub = X_scaled[mask]
        y_sub = np.log1p(y[mask]) if self._log_target else y[mask].values

        X_tr, X_val, y_tr, y_val = train_test_split(
            X_sub, y_sub, test_size=0.2, random_state=42
        )

        if _HAS_LGB:
            self.model.fit(X_tr, y_tr, eval_set=[(X_val, y_val)], callbacks=[])
        else:
            self.model.fit(X_tr, y_tr)

        if verbose:
            preds = self.predict(df[mask])
            mae = mean_absolute_error(y[mask], preds)
            rmse = np.sqrt(mean_squared_error(y[mask], preds))
            r2 = r2_score(y[mask], preds)
            print(f"\n[Layer 2] Sand rate — MAE: {mae:.4f} g/s  RMSE: {rmse:.4f}  R²: {r2:.4f}")

    def predict(self, df: pd.DataFrame) -> np.ndarray:
        X = self.scaler.transform(df[self.feature_cols].values)
        raw = self.model.predict(X)
        return np.expm1(raw).clip(min=0.0) if self._log_target else raw.clip(min=0.0)

    def feature_importances(self) -> pd.Series:
        try:
            from sklearn.inspection import permutation_importance
            # Use stored training data proxy (mean prediction shift per feature)
            X_fake = np.eye(len(self.feature_cols))
            preds = [self.model.predict(X_fake[i:i+1])[0] for i in range(len(self.feature_cols))]
            baseline = self.model.predict(np.zeros((1, len(self.feature_cols))))[0]
            imp = np.abs(np.array(preds) - baseline)
        except Exception:
            imp = np.ones(len(self.feature_cols))
        return pd.Series(imp, index=self.feature_cols).sort_values(ascending=False)

    def save(self, path: Path = None):
        joblib.dump(self, path or MODELS_DIR / "layer2_rate.joblib")

    @classmethod
    def load(cls, path: Path = None):
        return joblib.load(path or MODELS_DIR / "layer2_rate.joblib")
